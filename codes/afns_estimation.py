"""AFNS estimation toolkit.

This module implements a three-factor affine arbitrage-free Nelson-Siegel (AFNS)
estimation pipeline using maximum likelihood and the Kalman filter.

The implementation is documented in:
    docs/afns_estimation_code_guide.md

Main capabilities:
1. Build AFNS measurement objects (Nelson-Siegel loadings + AFNS intercept).
2. Map continuous-time dynamics to exact discrete-time transitions.
3. Evaluate Gaussian likelihood with a numerically stable Kalman filter.
4. Recover filtered and smoothed latent factors (RTS smoother).
5. Estimate multiple AFNS specifications and compare them (AIC/BIC/LR).
6. Produce decomposition into fitted yields, expected-rate components from
   the average expected short-rate path, and term premia.
7. Save paper-ready output tables/panels (model selection, LR tests, OOS errors).

Notes:
- Maturity units must be consistent across `taus`, `delta`, and model parameters.
- Yields are expected in decimal form (e.g., 0.035 for 3.5%), not percent points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import json
import math
import re
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, cho_factor, cho_solve, expm, solve_discrete_lyapunov
from scipy.optimize import minimize
from scipy.stats import chi2


PENALTY_NLL = 1.0e12
SHORT_RATE_LOADING = np.array([1.0, 1.0, 0.0], dtype=float)
DEFAULT_DECOMPOSITION_MATURITIES = (60.0, 120.0, 180.0, 240.0)


def _progress_print(message: str, enabled: bool) -> None:
    """Print workflow progress with immediate flush when enabled."""
    if enabled:
        print(message, flush=True)


@dataclass
class AFNSSpecification:
    """AFNS model restrictions used in one estimation run."""

    name: str
    sigma_type: str  # 'diag' or 'lower'
    kp_mask: np.ndarray
    kp_fixed: np.ndarray = field(default_factory=lambda: np.zeros((3, 3), dtype=float))
    level_unit_root: bool = False
    theta_mask: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=bool))
    description: str = ""

    def __post_init__(self) -> None:
        self.kp_mask = np.array(self.kp_mask, dtype=bool, copy=True)
        if self.kp_mask.shape != (3, 3):
            raise ValueError("kp_mask must be 3x3.")
        self.kp_fixed = np.array(self.kp_fixed, dtype=float, copy=True)
        if self.kp_fixed.shape != (3, 3):
            raise ValueError("kp_fixed must be 3x3.")
        self.theta_mask = np.array(self.theta_mask, dtype=bool, copy=True)
        if self.theta_mask.shape != (3,):
            raise ValueError("theta_mask must have length 3.")
        if self.sigma_type not in {"diag", "lower"}:
            raise ValueError("sigma_type must be either 'diag' or 'lower'.")
        if self.level_unit_root:
            self.kp_mask[0, 0] = False
            self.theta_mask[0] = False

    def copy_with(self, **overrides: Any) -> "AFNSSpecification":
        """Clone the specification while replacing selected fields."""
        data = {
            "name": self.name,
            "sigma_type": self.sigma_type,
            "kp_mask": self.kp_mask.copy(),
            "kp_fixed": self.kp_fixed.copy(),
            "level_unit_root": self.level_unit_root,
            "theta_mask": self.theta_mask.copy(),
            "description": self.description,
        }
        data.update(overrides)
        return AFNSSpecification(**data)

    @property
    def n_sigma_params(self) -> int:
        return 3 if self.sigma_type == "diag" else 6

    @property
    def zero_restrictions_text(self) -> str:
        """Human-readable fixed K^P restrictions implied by kp_mask."""
        fixed_entries = []
        for i in range(3):
            for j in range(3):
                if not self.kp_mask[i, j]:
                    fixed_entries.append(
                        f"K[{i+1},{j+1}]={self.kp_fixed[i, j]:.12g}"
                    )
        return ", ".join(fixed_entries) if fixed_entries else "None"


@dataclass
class AFNSStructuralParams:
    """Transformed structural AFNS parameters."""

    lambda_: float
    KP: np.ndarray
    thetaP: np.ndarray
    Sigma: np.ndarray
    H: np.ndarray
    log_meas_std: np.ndarray


@dataclass
class KalmanFilterResult:
    """Kalman filtering outputs and diagnostics."""

    success: bool
    message: str
    loglik: float
    neg_loglik: float
    predicted_states: np.ndarray
    predicted_covs: np.ndarray
    filtered_states: np.ndarray
    filtered_covs: np.ndarray
    innovations: np.ndarray
    innovation_covs: np.ndarray


@dataclass
class AFNSFitResult:
    """Container for one fitted AFNS specification."""

    spec: AFNSSpecification
    success: bool
    message: str
    optimizer_status: int
    optimizer_nit: int
    optimizer_nfev: int
    loglik: float
    neg_loglik: float
    n_params: int
    aic: float
    bic: float
    params: AFNSStructuralParams
    taus: np.ndarray
    delta: float
    B: np.ndarray
    a: np.ndarray
    Phi: np.ndarray
    c: np.ndarray
    Q: np.ndarray
    kalman: KalmanFilterResult
    smoothed_states: np.ndarray
    smoothed_covs: np.ndarray
    optimizer_x: np.ndarray
    optimizer_fun: float
    param_standard_errors: Optional[np.ndarray]
    kp_tstats: Dict[str, float]
    n_starts: int


@dataclass
class AFNSWorkflowOutput:
    """End-to-end workflow outputs across multiple model specifications."""

    fit_results: Dict[str, AFNSFitResult]
    model_selection_results: pd.DataFrame
    preferred_search_results: pd.DataFrame
    lr_test_results: pd.DataFrame
    forecast_error_results: pd.DataFrame
    forecast_error_summary: pd.DataFrame
    decomposition_results: pd.DataFrame
    all_specification_fits: List[AFNSFitResult]
    preferred_search_candidate_fits: List[AFNSFitResult] = field(default_factory=list)


def default_unconstrained_spec() -> AFNSSpecification:
    """Full KP + lower-triangular Sigma benchmark."""
    return AFNSSpecification(
        name="Unconstrained AFNS",
        sigma_type="lower",
        kp_mask=np.ones((3, 3), dtype=bool),
        level_unit_root=False,
        theta_mask=np.ones(3, dtype=bool),
        description="Full K^P and lower-triangular Sigma.",
    )


def default_independent_factor_spec() -> AFNSSpecification:
    """Diagonal KP + diagonal Sigma benchmark."""
    mask = np.zeros((3, 3), dtype=bool)
    np.fill_diagonal(mask, True)
    return AFNSSpecification(
        name="Independent-Factor AFNS",
        sigma_type="diag",
        kp_mask=mask,
        level_unit_root=False,
        theta_mask=np.ones(3, dtype=bool),
        description="Diagonal K^P and diagonal Sigma.",
    )


def default_preferred_us_pattern_spec() -> AFNSSpecification:
    """Preferred pattern often used in AFNS applications (unit-root level)."""
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, 0] = True
    mask[1, 1] = True
    mask[1, 2] = True
    mask[2, 2] = True
    return AFNSSpecification(
        name="Preferred AFNS",
        sigma_type="diag",
        kp_mask=mask,
        level_unit_root=True,
        theta_mask=np.array([False, True, True], dtype=bool),
        description="Sparse K^P with unit-root level and diagonal Sigma.",
    )


def _safe_one_minus_exp_over_x(x: np.ndarray) -> np.ndarray:
    """Compute (1-exp(-x))/x stably near x=0."""
    out = np.empty_like(x, dtype=float)
    small = np.abs(x) < 1.0e-8
    large = ~small
    out[large] = (1.0 - np.exp(-x[large])) / x[large]
    # Series: (1 - e^{-x})/x = 1 - x/2 + x^2/6 - x^3/24 + ...
    xs = x[small]
    out[small] = 1.0 - 0.5 * xs + (xs**2) / 6.0 - (xs**3) / 24.0
    return out


def ns_loadings(lambda_: float, taus: np.ndarray) -> np.ndarray:
    """Nelson-Siegel loading matrix B(lambda, tau)."""
    taus = np.asarray(taus, dtype=float)
    if np.any(taus < 0.0):
        raise ValueError("Maturities must be nonnegative.")
    x = lambda_ * taus
    slope = _safe_one_minus_exp_over_x(x)
    curvature = slope - np.exp(-x)
    return np.column_stack([np.ones_like(taus), slope, curvature])


def afns_yield_adjustment(lambda_: float, taus: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """AFNS intercept vector a(tau) = -A(tau)/tau from the closed-form memo expression."""
    taus = np.asarray(taus, dtype=float)
    if np.any(taus < 0.0):
        raise ValueError("Maturities must be nonnegative.")
    lmb = float(lambda_)
    S = np.asarray(Sigma, dtype=float)
    if S.shape != (3, 3):
        raise ValueError("Sigma must be 3x3.")

    A1 = float(np.dot(S[0, :], S[0, :]))
    A2 = float(np.dot(S[1, :], S[1, :]))
    A3 = float(np.dot(S[2, :], S[2, :]))
    A4 = float(np.dot(S[0, :], S[1, :]))
    A5 = float(np.dot(S[0, :], S[2, :]))
    A6 = float(np.dot(S[1, :], S[2, :]))

    m = taus
    em = np.exp(-lmb * m)
    e2m = np.exp(-2.0 * lmb * m)
    nonzero = m > 1.0e-12
    one_minus_em_over_m = np.empty_like(m, dtype=float)
    one_minus_e2m_over_m = np.empty_like(m, dtype=float)
    one_minus_em_over_m[nonzero] = (1.0 - em[nonzero]) / m[nonzero]
    one_minus_e2m_over_m[nonzero] = (1.0 - e2m[nonzero]) / m[nonzero]
    # Limits as m -> 0: (1-exp(-lambda*m))/m -> lambda
    one_minus_em_over_m[~nonzero] = lmb
    one_minus_e2m_over_m[~nonzero] = 2.0 * lmb

    term1 = A1 * (m**2) / 6.0
    term2 = A2 * (
        1.0 / (2.0 * lmb**2)
        - (1.0 / lmb**3) * one_minus_em_over_m
        + (1.0 / (4.0 * lmb**3)) * one_minus_e2m_over_m
    )
    term3 = A3 * (
        1.0 / (2.0 * lmb**2)
        + (1.0 / lmb**2) * em
        - (m / (4.0 * lmb)) * e2m
        - (3.0 / (4.0 * lmb**2)) * e2m
        - (2.0 / lmb**3) * one_minus_em_over_m
        + (5.0 / (8.0 * lmb**3)) * one_minus_e2m_over_m
    )
    term4 = A4 * (
        (m / (2.0 * lmb))
        + (1.0 / lmb**2) * em
        - (1.0 / lmb**3) * one_minus_em_over_m
    )
    term5 = A5 * (
        (3.0 / lmb**2) * em
        + (m / (2.0 * lmb))
        + (m / lmb) * em
        - (3.0 / lmb**3) * one_minus_em_over_m
    )
    term6 = A6 * (
        1.0 / lmb**2
        + (1.0 / lmb**2) * em
        - (1.0 / (2.0 * lmb**2)) * e2m
        - (3.0 / lmb**3) * one_minus_em_over_m
        + (3.0 / (4.0 * lmb**3)) * one_minus_e2m_over_m
    )

    A_over_m = term1 + term2 + term3 + term4 + term5 + term6
    out = -A_over_m
    # At m = 0, y(0) = short rate and AFNS intercept limit is zero.
    out[~nonzero] = 0.0
    return out


def van_loan_discretization(KP: np.ndarray, Sigma: np.ndarray, delta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact mapping from continuous-time AFNS to discrete-time (Phi, Q)."""
    KP = np.asarray(KP, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    if KP.shape != (3, 3):
        raise ValueError("KP must be 3x3.")
    if Sigma.shape != (3, 3):
        raise ValueError("Sigma must be 3x3.")
    if delta <= 0.0:
        raise ValueError("delta must be positive.")

    F = -KP
    GGt = Sigma @ Sigma.T
    dim = KP.shape[0]
    block = np.zeros((2 * dim, 2 * dim), dtype=float)
    block[:dim, :dim] = F
    block[:dim, dim:] = GGt
    block[dim:, dim:] = -F.T

    exp_block = expm(block * delta)
    Phi = exp_block[:dim, :dim]
    q_tilde = exp_block[:dim, dim:]
    Q = q_tilde @ Phi.T
    Q = 0.5 * (Q + Q.T)
    return Phi, Q


def _build_sigma(params: np.ndarray, sigma_type: str) -> Tuple[np.ndarray, int]:
    """Build Sigma matrix from unconstrained parameters."""
    if sigma_type == "diag":
        if params.shape[0] < 3:
            raise ValueError("Need at least 3 parameters for diagonal Sigma.")
        std = np.exp(params[:3]) + 1.0e-8
        Sigma = np.diag(std)
        return Sigma, 3
    if sigma_type == "lower":
        if params.shape[0] < 6:
            raise ValueError("Need at least 6 parameters for lower-triangular Sigma.")
        l11 = np.exp(params[0]) + 1.0e-8
        l21 = params[1]
        l22 = np.exp(params[2]) + 1.0e-8
        l31 = params[3]
        l32 = params[4]
        l33 = np.exp(params[5]) + 1.0e-8
        Sigma = np.array(
            [
                [l11, 0.0, 0.0],
                [l21, l22, 0.0],
                [l31, l32, l33],
            ],
            dtype=float,
        )
        return Sigma, 6
    raise ValueError("Unknown sigma_type.")


def unpack_params(
    x: np.ndarray,
    spec: AFNSSpecification,
    n_maturities: int,
) -> AFNSStructuralParams:
    """Map unconstrained optimizer vector into structural AFNS parameters."""
    x = np.asarray(x, dtype=float)
    pos = 0

    log_lambda = x[pos]
    pos += 1
    lambda_ = np.exp(log_lambda) + 1.0e-8

    KP = spec.kp_fixed.copy()
    for i in range(3):
        for j in range(3):
            if spec.kp_mask[i, j]:
                KP[i, j] = x[pos]
                pos += 1

    thetaP = np.zeros(3, dtype=float)
    for i in range(3):
        if spec.theta_mask[i]:
            thetaP[i] = x[pos]
            pos += 1

    Sigma, consumed = _build_sigma(x[pos:], spec.sigma_type)
    pos += consumed

    log_meas_std = x[pos : pos + n_maturities]
    pos += n_maturities
    if log_meas_std.shape[0] != n_maturities:
        raise ValueError("Parameter vector ended before all measurement-error terms.")
    meas_var = np.exp(2.0 * log_meas_std) + 1.0e-12
    H = np.diag(meas_var)

    if pos != x.shape[0]:
        raise ValueError("Parameter vector has unused elements or size mismatch.")

    return AFNSStructuralParams(
        lambda_=lambda_,
        KP=KP,
        thetaP=thetaP,
        Sigma=Sigma,
        H=H,
        log_meas_std=log_meas_std.copy(),
    )


def n_free_params(spec: AFNSSpecification, n_maturities: int) -> int:
    """Count total free parameters under model restrictions."""
    n_kp = int(spec.kp_mask.sum())
    n_theta = int(spec.theta_mask.sum())
    return 1 + n_kp + n_theta + spec.n_sigma_params + n_maturities


def _kp_param_indices(spec: AFNSSpecification) -> Dict[Tuple[int, int], int]:
    """Map free K^P entries to positions in the unconstrained optimizer vector."""
    pos = 1  # 0 is log(lambda)
    index_map: Dict[Tuple[int, int], int] = {}
    for i in range(3):
        for j in range(3):
            if spec.kp_mask[i, j]:
                index_map[(i, j)] = pos
                pos += 1
    return index_map


def _extract_inverse_hessian(opt_result: Any, n_params: int) -> Optional[np.ndarray]:
    """Extract dense inverse-Hessian approximation from optimizer output if available."""
    hess_inv = getattr(opt_result, "hess_inv", None)
    if hess_inv is None:
        return None
    try:
        if hasattr(hess_inv, "todense"):
            Hinv = np.asarray(hess_inv.todense(), dtype=float)
        else:
            Hinv = np.asarray(hess_inv, dtype=float)
    except Exception:
        return None
    if Hinv.shape != (n_params, n_params):
        return None
    return 0.5 * (Hinv + Hinv.T)


def _param_standard_errors_from_inverse_hessian(Hinv: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Compute parameter standard errors from inverse Hessian approximation."""
    if Hinv is None:
        return None
    diag = np.diag(Hinv)
    se = np.full(diag.shape, np.nan, dtype=float)
    ok = diag > 0.0
    se[ok] = np.sqrt(diag[ok])
    return se


def _kp_tstats_from_solution(
    x_hat: np.ndarray,
    spec: AFNSSpecification,
    param_se: Optional[np.ndarray],
) -> Dict[str, float]:
    """Build t-stat dictionary for free K^P parameters."""
    stats: Dict[str, float] = {}
    if param_se is None:
        return stats
    kp_idx = _kp_param_indices(spec)
    for (i, j), pos in kp_idx.items():
        se = param_se[pos]
        key = f"K[{i+1},{j+1}]"
        if not np.isfinite(se) or se <= 0.0:
            stats[key] = np.nan
        else:
            stats[key] = float(x_hat[pos] / se)
    return stats


def _least_significant_kp_entry(kp_tstats: Dict[str, float]) -> Optional[Tuple[str, float]]:
    """Return K^P entry with smallest absolute finite t-stat."""
    finite = [(k, v) for k, v in kp_tstats.items() if np.isfinite(v)]
    if not finite:
        return None
    finite.sort(key=lambda kv: abs(kv[1]))
    return finite[0]


def _kp_key_to_indices(kp_key: str) -> Tuple[int, int]:
    """Convert key like 'K[2,3]' to zero-based indices."""
    if not (kp_key.startswith("K[") and kp_key.endswith("]")):
        raise ValueError(f"Invalid K^P key: {kp_key}")
    payload = kp_key[2:-1]
    i_txt, j_txt = payload.split(",")
    return int(i_txt) - 1, int(j_txt) - 1


def _least_significant_non_diagonal_kp_entry(
    fit: AFNSFitResult,
) -> Optional[Tuple[str, float, str]]:
    """Pick the least-significant non-diagonal K^P element.

    Priority:
    1. smallest absolute finite t-stat among non-diagonal free entries
    2. if t-stats unavailable, smallest absolute coefficient value
    """
    non_diag_tstats: List[Tuple[str, float]] = []
    for key, tval in fit.kp_tstats.items():
        i, j = _kp_key_to_indices(key)
        if i != j and np.isfinite(tval):
            non_diag_tstats.append((key, float(tval)))
    if non_diag_tstats:
        non_diag_tstats.sort(key=lambda kv: abs(kv[1]))
        key, score = non_diag_tstats[0]
        return key, score, "t_stat"

    fallback: List[Tuple[str, float]] = []
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            if fit.spec.kp_mask[i, j]:
                key = f"K[{i+1},{j+1}]"
                fallback.append((key, float(fit.params.KP[i, j])))
    if not fallback:
        return None
    fallback.sort(key=lambda kv: abs(kv[1]))
    key, score = fallback[0]
    return key, score, "coef_abs_proxy"


def _kp_search_score_for_entry(
    fit: AFNSFitResult,
    kp_key: str,
) -> Tuple[float, str]:
    """Return the parent-fit diagnostic attached to one candidate drop."""
    tval = fit.kp_tstats.get(kp_key)
    if tval is not None and np.isfinite(tval):
        return float(tval), "t_stat"

    i, j = _kp_key_to_indices(kp_key)
    return float(fit.params.KP[i, j]), "coef_abs_proxy"


def build_initial_guess(
    yields: np.ndarray,
    taus: np.ndarray,
    spec: AFNSSpecification,
) -> np.ndarray:
    """Construct a stable default initial guess for optimization."""
    T, N = yields.shape
    if N != taus.shape[0]:
        raise ValueError("yields columns must match length of taus.")

    lambda0 = 0.6
    B0 = ns_loadings(lambda0, taus)
    y_bar = np.nanmean(yields, axis=0)
    if np.any(~np.isfinite(y_bar)):
        y_bar = np.where(np.isfinite(y_bar), y_bar, np.nanmean(yields))
    x_ols = np.linalg.pinv(B0.T @ B0) @ B0.T @ y_bar
    resid = y_bar - B0 @ x_ols
    resid_scale = np.nanstd(resid, ddof=1)
    if not np.isfinite(resid_scale):
        resid_scale = 1.0e-3
    resid_scale = max(float(resid_scale), 1.0e-4)

    kp0 = np.array(
        [
            [0.15, 0.0, 0.0],
            [0.0, 0.40, 0.0],
            [0.0, 0.0, 0.70],
        ],
        dtype=float,
    )
    theta0 = x_ols.copy()
    sigma_diag0 = np.array([0.01, 0.01, 0.01], dtype=float)
    meas_std0 = np.full(N, max(0.10 * resid_scale, 5.0e-5), dtype=float)

    guess: List[float] = [math.log(lambda0)]

    for i in range(3):
        for j in range(3):
            if spec.kp_mask[i, j]:
                guess.append(float(kp0[i, j]))

    for i in range(3):
        if spec.theta_mask[i]:
            guess.append(float(theta0[i]))

    if spec.sigma_type == "diag":
        guess.extend(np.log(sigma_diag0).tolist())
    else:
        guess.extend(
            [
                float(np.log(sigma_diag0[0])),
                0.0,
                float(np.log(sigma_diag0[1])),
                0.0,
                0.0,
                float(np.log(sigma_diag0[2])),
            ]
        )

    guess.extend(np.log(meas_std0).tolist())

    x0 = np.array(guess, dtype=float)
    expected_n = n_free_params(spec, N)
    if x0.shape[0] != expected_n:
        raise RuntimeError(
            f"Initial guess length mismatch: got {x0.shape[0]}, expected {expected_n}."
        )
    return x0


def _stationary_initial_covariance(Phi: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Solve unconditional covariance P = Phi P Phi' + Q."""
    try:
        P0 = solve_discrete_lyapunov(Phi, Q)
        return 0.5 * (P0 + P0.T)
    except LinAlgError:
        I = np.eye(9, dtype=float)
        kron = np.kron(Phi, Phi)
        vecQ = Q.reshape(-1, order="F")
        vecP = np.linalg.pinv(I - kron) @ vecQ
        P0 = vecP.reshape((3, 3), order="F")
        return 0.5 * (P0 + P0.T)


def initialize_state(
    yields: np.ndarray,
    B: np.ndarray,
    a: np.ndarray,
    H: np.ndarray,
    Phi: np.ndarray,
    Q: np.ndarray,
    thetaP: np.ndarray,
    level_unit_root: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize Kalman state moments for stationary or unit-root AFNS."""
    if level_unit_root:
        y0 = yields[0, :]
        obs = np.isfinite(y0)
        if obs.sum() < 3:
            raise ValueError("Unit-root initialization needs at least 3 observed maturities at t=0.")
        B_obs = B[obs, :]
        a_obs = a[obs]
        H_obs = H[np.ix_(obs, obs)]
        y0_obs = y0[obs]
        BtB_inv = np.linalg.pinv(B_obs.T @ B_obs)
        mu0 = BtB_inv @ B_obs.T @ (y0_obs - a_obs)
        P0 = BtB_inv @ B_obs.T @ H_obs @ B_obs @ BtB_inv
        P0 = 0.5 * (P0 + P0.T)
        return mu0, P0

    mu0 = thetaP.copy()
    P0 = _stationary_initial_covariance(Phi, Q)
    return mu0, P0


def _joseph_update(P_pred: np.ndarray, K: np.ndarray, B: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Joseph covariance update for numerical stability."""
    I = np.eye(P_pred.shape[0], dtype=float)
    IKH = I - K @ B
    P_filt = IKH @ P_pred @ IKH.T + K @ H @ K.T
    return 0.5 * (P_filt + P_filt.T)


def kalman_filter_loglik(
    yields: np.ndarray,
    B: np.ndarray,
    a: np.ndarray,
    Phi: np.ndarray,
    c: np.ndarray,
    Q: np.ndarray,
    H: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    store_outputs: bool = True,
) -> KalmanFilterResult:
    """Run Kalman filter and return Gaussian prediction-error log likelihood."""
    T, N = yields.shape
    k = x0.shape[0]

    if store_outputs:
        x_pred_store = np.zeros((T, k), dtype=float)
        P_pred_store = np.zeros((T, k, k), dtype=float)
        x_filt_store = np.zeros((T, k), dtype=float)
        P_filt_store = np.zeros((T, k, k), dtype=float)
        innovations = np.full((T, N), np.nan, dtype=float)
        F_store = np.full((T, N, N), np.nan, dtype=float)
    else:
        x_pred_store = np.zeros((0, k), dtype=float)
        P_pred_store = np.zeros((0, k, k), dtype=float)
        x_filt_store = np.zeros((0, k), dtype=float)
        P_filt_store = np.zeros((0, k, k), dtype=float)
        innovations = np.zeros((0, N), dtype=float)
        F_store = np.zeros((0, N, N), dtype=float)

    loglik = 0.0
    x_prev = x0.copy()
    P_prev = 0.5 * (P0 + P0.T)

    for t in range(T):
        if t == 0:
            x_pred = x_prev
            P_pred = P_prev
        else:
            x_pred = c + Phi @ x_prev
            P_pred = Phi @ P_prev @ Phi.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)
        if (not np.all(np.isfinite(x_pred))) or (not np.all(np.isfinite(P_pred))):
            return KalmanFilterResult(
                success=False,
                message=f"Non-finite predicted state moments at t={t}.",
                loglik=-np.inf,
                neg_loglik=PENALTY_NLL,
                predicted_states=x_pred_store,
                predicted_covs=P_pred_store,
                filtered_states=x_filt_store,
                filtered_covs=P_filt_store,
                innovations=innovations,
                innovation_covs=F_store,
            )

        obs = np.isfinite(yields[t, :])
        n_obs = int(obs.sum())
        if n_obs == 0:
            x_filt = x_pred
            P_filt = P_pred
            if store_outputs:
                x_pred_store[t, :] = x_pred
                P_pred_store[t, :, :] = P_pred
                x_filt_store[t, :] = x_filt
                P_filt_store[t, :, :] = P_filt
            x_prev = x_filt
            P_prev = P_filt
            continue

        y_t = yields[t, obs]
        a_t = a[obs]
        B_t = B[obs, :]
        H_t = H[np.ix_(obs, obs)]

        v = y_t - a_t - B_t @ x_pred
        F = B_t @ P_pred @ B_t.T + H_t
        F = 0.5 * (F + F.T)
        if (not np.all(np.isfinite(v))) or (not np.all(np.isfinite(F))):
            return KalmanFilterResult(
                success=False,
                message=f"Non-finite innovation objects at t={t}.",
                loglik=-np.inf,
                neg_loglik=PENALTY_NLL,
                predicted_states=x_pred_store,
                predicted_covs=P_pred_store,
                filtered_states=x_filt_store,
                filtered_covs=P_filt_store,
                innovations=innovations,
                innovation_covs=F_store,
            )

        try:
            cho_F = cho_factor(F, lower=True, check_finite=False)
        except LinAlgError:
            return KalmanFilterResult(
                success=False,
                message=f"Innovation covariance not SPD at t={t}.",
                loglik=-np.inf,
                neg_loglik=PENALTY_NLL,
                predicted_states=x_pred_store,
                predicted_covs=P_pred_store,
                filtered_states=x_filt_store,
                filtered_covs=P_filt_store,
                innovations=innovations,
                innovation_covs=F_store,
            )

        F_inv_v = cho_solve(cho_F, v, check_finite=False)
        logdetF = 2.0 * np.sum(np.log(np.diag(cho_F[0])))
        quad = float(v.T @ F_inv_v)
        if not np.isfinite(logdetF) or not np.isfinite(quad):
            return KalmanFilterResult(
                success=False,
                message=f"Non-finite likelihood terms at t={t}.",
                loglik=-np.inf,
                neg_loglik=PENALTY_NLL,
                predicted_states=x_pred_store,
                predicted_covs=P_pred_store,
                filtered_states=x_filt_store,
                filtered_covs=P_filt_store,
                innovations=innovations,
                innovation_covs=F_store,
            )
        loglik += -0.5 * (n_obs * np.log(2.0 * np.pi) + logdetF + quad)

        K = P_pred @ B_t.T
        K = cho_solve(cho_F, K.T, check_finite=False).T

        x_filt = x_pred + K @ v
        P_filt = _joseph_update(P_pred, K, B_t, H_t)

        if store_outputs:
            x_pred_store[t, :] = x_pred
            P_pred_store[t, :, :] = P_pred
            x_filt_store[t, :] = x_filt
            P_filt_store[t, :, :] = P_filt
            innovations[t, obs] = v
            F_store[t][np.ix_(obs, obs)] = F

        x_prev = x_filt
        P_prev = P_filt

    return KalmanFilterResult(
        success=True,
        message="Kalman filter converged.",
        loglik=loglik,
        neg_loglik=-loglik,
        predicted_states=x_pred_store,
        predicted_covs=P_pred_store,
        filtered_states=x_filt_store,
        filtered_covs=P_filt_store,
        innovations=innovations,
        innovation_covs=F_store,
    )


def rts_smoother(
    filtered_states: np.ndarray,
    filtered_covs: np.ndarray,
    predicted_states: np.ndarray,
    predicted_covs: np.ndarray,
    Phi: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother."""
    T, k = filtered_states.shape
    x_smooth = np.zeros((T, k), dtype=float)
    P_smooth = np.zeros((T, k, k), dtype=float)

    x_smooth[-1, :] = filtered_states[-1, :]
    P_smooth[-1, :, :] = filtered_covs[-1, :, :]

    for t in range(T - 2, -1, -1):
        P_pred_next = predicted_covs[t + 1, :, :]
        try:
            inv_term = np.linalg.inv(P_pred_next)
        except LinAlgError:
            inv_term = np.linalg.pinv(P_pred_next)
        J = filtered_covs[t, :, :] @ Phi.T @ inv_term
        x_pred_next = c + Phi @ filtered_states[t, :]
        x_smooth[t, :] = filtered_states[t, :] + J @ (x_smooth[t + 1, :] - x_pred_next)
        P_smooth[t, :, :] = (
            filtered_covs[t, :, :]
            + J @ (P_smooth[t + 1, :, :] - P_pred_next) @ J.T
        )
        P_smooth[t, :, :] = 0.5 * (P_smooth[t, :, :] + P_smooth[t, :, :].T)

    return x_smooth, P_smooth


def _check_inputs(
    yields: np.ndarray,
    taus: np.ndarray,
    delta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and cast key estimator inputs."""
    y = np.asarray(yields, dtype=float)
    tau = np.asarray(taus, dtype=float)
    if y.ndim != 2:
        raise ValueError("yields must be a 2D array with shape (T, N).")
    if tau.ndim != 1:
        raise ValueError("taus must be a 1D array.")
    if y.shape[1] != tau.shape[0]:
        raise ValueError("yields second dimension must match len(taus).")
    if np.any(np.isinf(y)):
        raise ValueError("yields contains infinite values.")
    if np.any(np.isnan(y).all(axis=1)):
        raise ValueError("At least one date has all maturities missing.")
    if np.any(tau < 0.0):
        raise ValueError("taus must be nonnegative.")
    if np.all(tau == 0.0):
        raise ValueError("At least one maturity must be strictly positive.")
    if delta <= 0.0:
        raise ValueError("delta must be positive.")
    finite_y = y[np.isfinite(y)]
    if finite_y.size:
        median_abs_y = float(np.median(np.abs(finite_y)))
        if median_abs_y > 1.0:
            warnings.warn(
                (
                    "AFNS estimation expects yields in decimal units "
                    "(for example 0.035 for 3.5%), but the input median absolute "
                    f"yield is {median_abs_y:.4f}. The data look like percent points "
                    "instead. This does not flip the sign convention inside the Kalman "
                    "likelihood, but it does shift the absolute log-likelihood level. "
                    "If this is raw China_Yield data, convert by dividing by 100 or "
                    "preprocess with `--to-decimal`."
                ),
                RuntimeWarning,
                stacklevel=2,
            )
    return y, tau


def estimate_afns_model(
    yields: np.ndarray,
    taus: np.ndarray,
    delta: float,
    spec: AFNSSpecification,
    x0: Optional[np.ndarray] = None,
    optimizer_options: Optional[Dict[str, Any]] = None,
    progress: bool = False,
    progress_label: Optional[str] = None,
    progress_every_nfev: int = 200,
) -> AFNSFitResult:
    """Estimate one AFNS specification by Kalman-filter maximum likelihood."""
    y, tau = _check_inputs(yields, taus, delta)
    T, N = y.shape

    if x0 is None:
        x0 = build_initial_guess(y, tau, spec)
    x0 = np.asarray(x0, dtype=float)
    expected_n = n_free_params(spec, N)
    if x0.shape[0] != expected_n:
        raise ValueError(f"x0 has length {x0.shape[0]}, expected {expected_n}.")

    progress_every_nfev = max(1, int(progress_every_nfev))
    label = progress_label if progress_label else spec.name
    objective_calls = 0
    best_objective_value = np.inf

    def objective(raw: np.ndarray) -> float:
        nonlocal objective_calls, best_objective_value
        objective_calls += 1
        try:
            p = unpack_params(raw, spec, N)
            B = ns_loadings(p.lambda_, tau)
            a = afns_yield_adjustment(p.lambda_, tau, p.Sigma)
            Phi, Q = van_loan_discretization(p.KP, p.Sigma, delta)
            c = (np.eye(3, dtype=float) - Phi) @ p.thetaP
            x_init, P_init = initialize_state(
                yields=y,
                B=B,
                a=a,
                H=p.H,
                Phi=Phi,
                Q=Q,
                thetaP=p.thetaP,
                level_unit_root=spec.level_unit_root,
            )
            kf = kalman_filter_loglik(
                yields=y,
                B=B,
                a=a,
                Phi=Phi,
                c=c,
                Q=Q,
                H=p.H,
                x0=x_init,
                P0=P_init,
                store_outputs=False,
            )
            if (not kf.success) or (not np.isfinite(kf.neg_loglik)):
                value = PENALTY_NLL
            else:
                value = float(kf.neg_loglik)
        except (ValueError, FloatingPointError, OverflowError, LinAlgError):
            value = PENALTY_NLL

        if np.isfinite(value) and value < best_objective_value:
            best_objective_value = value
        if progress and objective_calls % progress_every_nfev == 0:
            best_txt = (
                f"{best_objective_value:.6f}" if np.isfinite(best_objective_value) else "inf"
            )
            _progress_print(
                f"[AFNS][{label}] objective_calls={objective_calls}, best_negloglik={best_txt}",
                True,
            )
        return value

    options = {
        "maxiter": 1200,
        "maxfun": 150000,
        "maxls": 50,
        "ftol": 1.0e-14,
        "gtol": 1.0e-8,
    }
    if optimizer_options:
        options.update(optimizer_options)
    if "maxfun" not in options:
        options["maxfun"] = max(20000, 50 * int(options.get("maxiter", 1)))

    n_starts = int(options.pop("n_starts", 3))
    start_scale = float(options.pop("start_scale", 0.05))
    start_seed = int(options.pop("start_seed", 12345))
    n_starts = max(1, n_starts)

    _progress_print(
        (
            f"[AFNS][{label}] Starting estimation: T={T}, N={N}, n_params={expected_n}, "
            f"n_starts={n_starts}, maxiter={options.get('maxiter')}"
        ),
        progress,
    )

    rng = np.random.default_rng(start_seed)
    starts = [x0.copy()]
    for _ in range(1, n_starts):
        jitter = rng.normal(loc=0.0, scale=start_scale, size=x0.shape[0])
        starts.append(x0 + jitter)

    best_opt = None
    best_fun = np.inf
    best_x_candidate = x0.copy()
    best_fun_candidate = objective(best_x_candidate)
    for start_idx, start in enumerate(starts, start=1):
        _progress_print(
            f"[AFNS][{label}] Optimizer start {start_idx}/{n_starts}.",
            progress,
        )
        start_fun = objective(start)
        if np.isfinite(start_fun) and start_fun < best_fun_candidate:
            best_fun_candidate = start_fun
            best_x_candidate = start.copy()
        opt = minimize(
            objective,
            np.asarray(start, dtype=float),
            method="L-BFGS-B",
            options=options,
        )
        opt_fun = float(opt.fun) if np.isfinite(opt.fun) else PENALTY_NLL
        _progress_print(
            (
                f"[AFNS][{label}] Completed start {start_idx}/{n_starts}: "
                f"success={bool(opt.success)}, nit={int(getattr(opt, 'nit', 0))}, "
                f"nfev={int(getattr(opt, 'nfev', 0))}, fun={opt_fun:.6f}"
            ),
            progress,
        )
        if opt_fun < best_fun:
            best_fun = opt_fun
            best_opt = opt

    if (best_opt is None) or (best_fun >= 0.999 * PENALTY_NLL):
        best_x = np.asarray(best_x_candidate, dtype=float)
        best_fun = float(best_fun_candidate)
        best_opt_success = False
        best_opt_message = "Optimizer failed to improve over finite start; using best finite candidate."
        best_opt_status = -1
        best_opt_nit = 0
        best_opt_nfev = 0
        Hinv = None
    else:
        best_x = np.asarray(best_opt.x, dtype=float)
        best_opt_success = bool(best_opt.success)
        best_opt_message = str(best_opt.message)
        best_opt_status = int(best_opt.status)
        best_opt_nit = int(best_opt.nit)
        best_opt_nfev = int(best_opt.nfev)
        Hinv = _extract_inverse_hessian(best_opt, best_x.shape[0])

    p_hat = unpack_params(best_x, spec, N)
    B_hat = ns_loadings(p_hat.lambda_, tau)
    a_hat = afns_yield_adjustment(p_hat.lambda_, tau, p_hat.Sigma)
    Phi_hat, Q_hat = van_loan_discretization(p_hat.KP, p_hat.Sigma, delta)
    c_hat = (np.eye(3, dtype=float) - Phi_hat) @ p_hat.thetaP
    x_init_hat, P_init_hat = initialize_state(
        yields=y,
        B=B_hat,
        a=a_hat,
        H=p_hat.H,
        Phi=Phi_hat,
        Q=Q_hat,
        thetaP=p_hat.thetaP,
        level_unit_root=spec.level_unit_root,
    )
    kf_hat = kalman_filter_loglik(
        yields=y,
        B=B_hat,
        a=a_hat,
        Phi=Phi_hat,
        c=c_hat,
        Q=Q_hat,
        H=p_hat.H,
        x0=x_init_hat,
        P0=P_init_hat,
    )
    x_smooth, P_smooth = rts_smoother(
        filtered_states=kf_hat.filtered_states,
        filtered_covs=kf_hat.filtered_covs,
        predicted_states=kf_hat.predicted_states,
        predicted_covs=kf_hat.predicted_covs,
        Phi=Phi_hat,
        c=c_hat,
    )

    ll = kf_hat.loglik if np.isfinite(kf_hat.loglik) else -np.inf
    npar = best_x.shape[0]
    aic = 2.0 * npar - 2.0 * ll
    bic = np.log(T) * npar - 2.0 * ll

    _progress_print(
        (
            f"[AFNS][{label}] Finished estimation: converged={bool(best_opt_success and kf_hat.success)}, "
            f"loglik={ll:.6f}, AIC={aic:.6f}, BIC={bic:.6f}"
        ),
        progress,
    )

    param_se = _param_standard_errors_from_inverse_hessian(Hinv)
    kp_tstats = _kp_tstats_from_solution(best_x, spec, param_se)

    return AFNSFitResult(
        spec=spec,
        success=bool(best_opt_success and kf_hat.success),
        message=f"{best_opt_message}; {kf_hat.message}",
        optimizer_status=best_opt_status,
        optimizer_nit=best_opt_nit,
        optimizer_nfev=best_opt_nfev,
        loglik=ll,
        neg_loglik=-ll,
        n_params=npar,
        aic=aic,
        bic=bic,
        params=p_hat,
        taus=tau.copy(),
        delta=delta,
        B=B_hat,
        a=a_hat,
        Phi=Phi_hat,
        c=c_hat,
        Q=Q_hat,
        kalman=kf_hat,
        smoothed_states=x_smooth,
        smoothed_covs=P_smooth,
        optimizer_x=best_x.copy(),
        optimizer_fun=float(best_fun),
        param_standard_errors=None if param_se is None else param_se.copy(),
        kp_tstats=kp_tstats,
        n_starts=n_starts,
    )


def _maturity_index(taus: np.ndarray, target: float) -> Tuple[int, float]:
    """Find nearest maturity index and actual matched maturity."""
    idx = int(np.argmin(np.abs(taus - target)))
    return idx, float(taus[idx])


def expected_short_rate_component(
    x_t: np.ndarray,
    KP: np.ndarray,
    thetaP: np.ndarray,
    maturity: float,
    n_quad: int = 32,
) -> float:
    """Compute average expected short rate over [0, maturity] by Gauss-Legendre quadrature."""
    return float(
        expected_short_rate_components(
            states=np.asarray(x_t, dtype=float).reshape(1, -1),
            KP=KP,
            thetaP=thetaP,
            maturity=maturity,
            n_quad=n_quad,
        )[0]
    )


def expected_short_rate_components(
    states: np.ndarray,
    KP: np.ndarray,
    thetaP: np.ndarray,
    maturity: float,
    n_quad: int = 32,
) -> np.ndarray:
    """Compute average expected short-rate paths for one or more states.

    Parameters
    ----------
    states:
        Array of shape `(T, 3)` or `(3,)` containing states at time `t`.
    maturity:
        Bond maturity in the model's time units. The returned quantity is
        `(1 / maturity) * integral_0^maturity E_t^P[r_{t+u}] du`.
    """
    states_arr = np.asarray(states, dtype=float)
    if states_arr.ndim == 1:
        states_arr = states_arr.reshape(1, -1)
    if states_arr.shape[1] != 3:
        raise ValueError("states must have shape (T, 3) or (3,).")
    if maturity <= 0.0:
        raise ValueError("maturity must be positive.")
    if n_quad <= 0:
        raise ValueError("n_quad must be positive.")

    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    # Map nodes from [-1,1] to [0,maturity]
    u = 0.5 * maturity * (nodes + 1.0)
    w = 0.5 * maturity * weights
    I = np.eye(3, dtype=float)
    total = np.zeros(states_arr.shape[0], dtype=float)
    for uu, ww in zip(u, w):
        Phi_u = expm(-KP * uu)
        c_u = (I - Phi_u) @ thetaP
        x_mean_u = c_u + states_arr @ Phi_u.T
        short_rate_mean = x_mean_u @ SHORT_RATE_LOADING
        total += ww * short_rate_mean
    return total / maturity


def decomposition_from_states(
    fit: AFNSFitResult,
    yields_df: pd.DataFrame,
    state_type: str,
    maturities: Sequence[float] = (5.0, 10.0),
    n_quad: int = 32,
) -> pd.DataFrame:
    """Build decomposition panel from filtered or smoothed states.

    Expected-rate component convention:
    - Propagate the state under `P` to obtain `E_t[X_{t+u}]`.
    - Map the expected state into the expected instantaneous short rate
      `E_t^P[r_{t+u}] = [1, 1, 0] E_t[X_{t+u}]`.
    - Average the expected short rate over the full maturity horizon.
    - Define term premium as fitted yield minus that average expected short-rate path.
    """
    if state_type not in {"filtered", "smoothed"}:
        raise ValueError("state_type must be 'filtered' or 'smoothed'.")
    states = fit.kalman.filtered_states if state_type == "filtered" else fit.smoothed_states
    y = yields_df.to_numpy(dtype=float)
    rows: List[Dict[str, Any]] = []

    if n_quad <= 0:
        raise ValueError("n_quad must be positive.")

    seen_used_maturities: set[float] = set()
    matched_maturities: List[Tuple[int, float]] = []
    for target_maturity in maturities:
        exact_matches = np.flatnonzero(np.isclose(fit.taus, float(target_maturity)))
        if exact_matches.size == 0:
            continue
        idx = int(exact_matches[0])
        used_maturity = float(fit.taus[idx])
        if used_maturity in seen_used_maturities:
            continue
        seen_used_maturities.add(used_maturity)
        matched_maturities.append((idx, used_maturity))

    for idx, used_maturity in matched_maturities:
        b = ns_loadings(fit.params.lambda_, np.array([used_maturity], dtype=float))[0, :]
        a = float(afns_yield_adjustment(fit.params.lambda_, np.array([used_maturity]), fit.params.Sigma)[0])
        observed = y[:, idx]
        fitted = a + states @ b
        expected = expected_short_rate_components(
            states=states,
            KP=fit.params.KP,
            thetaP=fit.params.thetaP,
            maturity=used_maturity,
            n_quad=n_quad,
        )
        tp = fitted - expected
        residual = observed - fitted

        for t, date in enumerate(yields_df.index):
            rows.append(
                {
                    "model_label": fit.spec.name,
                    "state_type": state_type,
                    "date": date,
                    "target_maturity": used_maturity,
                    "used_maturity": used_maturity,
                    "observed_yield": float(observed[t]),
                    "fitted_yield": float(fitted[t]),
                    "expected_rate_component": float(expected[t]),
                    "expected_short_rate_component": float(expected[t]),
                    "term_premium": float(tp[t]),
                    "residual_observed_minus_fitted": float(residual[t]),
                    "short_rate_quadrature_points": int(n_quad),
                }
            )

    return pd.DataFrame(rows)


def forecast_errors_target_maturity(
    fit: AFNSFitResult,
    yields_df: pd.DataFrame,
    horizons_months: Sequence[float] = (12.0, 24.0),
    target_maturity: float = 3.0,
    origin_start_index: Optional[int] = None,
    state_type: str = "filtered",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute observation-level out-of-sample forecast errors for a target maturity.

    Notes:
    - `target_maturity` is in the same unit as `fit.taus` (months in this project).
    - `horizons_months` is in the same time unit as `fit.delta` (months here).
    """
    if state_type not in {"filtered", "smoothed"}:
        raise ValueError("state_type must be 'filtered' or 'smoothed'.")
    states = fit.kalman.filtered_states if state_type == "filtered" else fit.smoothed_states
    y = yields_df.to_numpy(dtype=float)
    dates = yields_df.index

    idx_target, used_maturity = _maturity_index(fit.taus, float(target_maturity))
    b = ns_loadings(fit.params.lambda_, np.array([used_maturity], dtype=float))[0, :]
    a = float(afns_yield_adjustment(fit.params.lambda_, np.array([used_maturity]), fit.params.Sigma)[0])

    T = y.shape[0]
    max_steps = max(int(round(float(h) / fit.delta)) for h in horizons_months)
    if origin_start_index is None:
        origin_start_index = max(0, T // 2)
    if origin_start_index >= T - max_steps:
        # Fallback for short samples so the function still returns usable OOS rows.
        origin_start_index = max(0, T - max_steps - 1)
    origin_start_index = int(origin_start_index)

    rows: List[Dict[str, Any]] = []
    I = np.eye(3, dtype=float)

    for h in horizons_months:
        steps = int(round(float(h) / fit.delta))
        if steps <= 0:
            raise ValueError(f"Forecast horizon {h} implies non-positive step count.")
        Phi_h = expm(-fit.params.KP * float(h))
        c_h = (I - Phi_h) @ fit.params.thetaP
        for t0 in range(origin_start_index, T - steps):
            x0 = states[t0, :]
            x_mean_h = c_h + Phi_h @ x0
            y_forecast = a + float(b @ x_mean_h)
            realized = float(y[t0 + steps, idx_target])
            err = realized - y_forecast
            rows.append(
                {
                    "model_label": fit.spec.name,
                    "forecast_origin_date": dates[t0],
                    "target_date": dates[t0 + steps],
                    "realization_date": dates[t0 + steps],
                    "forecast_horizon_months": float(h),
                    "forecast_horizon_steps": steps,
                    "target_maturity": float(target_maturity),
                    "used_maturity": used_maturity,
                    "realized_yield": realized,
                    "forecast_yield": float(y_forecast),
                    "forecast_error": float(err),
                    "state_type": state_type,
                }
            )

    detail = pd.DataFrame(rows)
    if detail.empty:
        summary = pd.DataFrame(
            columns=["model_label", "forecast_horizon_months", "mean_forecast_error", "rmse"]
        )
    else:
        summary = (
            detail.groupby(["model_label", "forecast_horizon_months"], as_index=False)["forecast_error"]
            .agg(
                mean_forecast_error="mean",
                rmse=lambda v: float(np.sqrt(np.mean(np.square(v)))),
            )
            .sort_values(["model_label", "forecast_horizon_months"])
        )
    return detail, summary


def model_selection_table(fits: Iterable[AFNSFitResult]) -> pd.DataFrame:
    """Build Table-1 style model selection DataFrame."""
    rows: List[Dict[str, Any]] = []
    for fit in fits:
        rows.append(
            {
                "specification_label": fit.spec.name,
                "log_likelihood": float(fit.loglik),
                "max_log_likelihood_value": float(fit.loglik),
                "n_free_parameters": int(fit.n_params),
                "AIC": float(fit.aic),
                "BIC": float(fit.bic),
                "n_starts": int(fit.n_starts),
                "level_unit_root": bool(fit.spec.level_unit_root),
                "kp_zero_restrictions": fit.spec.zero_restrictions_text,
                "sigma_diagonal": bool(fit.spec.sigma_type == "diag"),
                "sigma_type": fit.spec.sigma_type,
                "converged": bool(fit.success),
                "optimizer_message": fit.message,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["BIC", "AIC"]).reset_index(drop=True)
    return df


def lr_test_table(
    preferred: AFNSFitResult,
    comparators: Sequence[AFNSFitResult],
) -> pd.DataFrame:
    """Build LR comparison table between preferred AFNS and benchmarks."""
    rows: List[Dict[str, Any]] = []
    for comp in comparators:
        # Use parameter count ordering to define restricted/unrestricted
        if preferred.n_params >= comp.n_params:
            unrestricted = preferred
            restricted = comp
        else:
            unrestricted = comp
            restricted = preferred

        df = unrestricted.n_params - restricted.n_params
        lr = max(0.0, 2.0 * (unrestricted.loglik - restricted.loglik))
        pval = float(1.0 - chi2.cdf(lr, df)) if df > 0 else np.nan

        rows.append(
            {
                "comparison_label": f"{preferred.spec.name} vs {comp.spec.name}",
                "preferred_label": preferred.spec.name,
                "other_model_label": comp.spec.name,
                "restricted_model_label": restricted.spec.name,
                "unrestricted_model_label": unrestricted.spec.name,
                "loglik_restricted": float(restricted.loglik),
                "loglik_unrestricted": float(unrestricted.loglik),
                "lr_statistic": float(lr),
                "degrees_of_freedom": int(df),
                "p_value": pval,
                "reject_at_10pct": bool(pval < 0.10) if np.isfinite(pval) else False,
                "reject_at_05pct": bool(pval < 0.05) if np.isfinite(pval) else False,
                "reject_at_01pct": bool(pval < 0.01) if np.isfinite(pval) else False,
            }
        )
    return pd.DataFrame(rows)


def _candidate_name_from_mask(step: int, kp_mask: np.ndarray, unit_root: bool) -> str:
    free_pairs = [(i + 1, j + 1) for i in range(3) for j in range(3) if kp_mask[i, j]]
    pairs_txt = ",".join([f"{i}{j}" for i, j in free_pairs]) if free_pairs else "none"
    tag = "UR" if unit_root else "ST"
    return f"PreferredSearch_{tag}_step{step}_KPfree[{pairs_txt}]"


def _warm_start_from_fit(
    fit: AFNSFitResult,
    spec: AFNSSpecification,
    n_maturities: int,
) -> np.ndarray:
    """Build a restricted-model initial guess from an existing fitted model."""
    p = fit.params
    guess: List[float] = [math.log(max(float(p.lambda_), 1.0e-8))]

    for i in range(3):
        for j in range(3):
            if spec.kp_mask[i, j]:
                guess.append(float(p.KP[i, j]))

    for i in range(3):
        if spec.theta_mask[i]:
            guess.append(float(p.thetaP[i]))

    if spec.sigma_type == "diag":
        sigma_diag = np.maximum(np.diag(p.Sigma), 1.0e-8)
        guess.extend(np.log(sigma_diag).tolist())
    else:
        guess.extend(
            [
                float(np.log(max(float(p.Sigma[0, 0]), 1.0e-8))),
                float(p.Sigma[1, 0]),
                float(np.log(max(float(p.Sigma[1, 1]), 1.0e-8))),
                float(p.Sigma[2, 0]),
                float(p.Sigma[2, 1]),
                float(np.log(max(float(p.Sigma[2, 2]), 1.0e-8))),
            ]
        )

    log_meas_std = p.log_meas_std
    if log_meas_std.shape[0] != n_maturities:
        raise ValueError("Warm-start measurement-error length mismatch.")
    guess.extend(log_meas_std.tolist())

    x0 = np.array(guess, dtype=float)
    expected_n = n_free_params(spec, n_maturities)
    if x0.shape[0] != expected_n:
        raise RuntimeError(
            f"Warm-start length mismatch: got {x0.shape[0]}, expected {expected_n}."
        )
    return x0


def warm_start_from_serialized_params(
    payload: Dict[str, Any],
    spec: AFNSSpecification,
    n_maturities: int,
) -> np.ndarray:
    """Build a target-spec warm-start vector from saved JSON parameter payload."""
    try:
        lambda_ = float(payload["lambda"])
        KP = np.asarray(payload["KP"], dtype=float)
        thetaP = np.asarray(payload["thetaP"], dtype=float)
        Sigma = np.asarray(payload["Sigma"], dtype=float)
        H_diag = np.asarray(payload["H_diag"], dtype=float)
    except KeyError as exc:
        raise ValueError(f"Serialized parameter payload is missing key: {exc.args[0]}") from exc

    if KP.shape != (3, 3):
        raise ValueError("Serialized KP must be 3x3.")
    if thetaP.shape != (3,):
        raise ValueError("Serialized thetaP must have length 3.")
    if Sigma.shape != (3, 3):
        raise ValueError("Serialized Sigma must be 3x3.")
    if H_diag.shape != (n_maturities,):
        raise ValueError(
            f"Serialized H_diag length mismatch: got {H_diag.shape[0]}, expected {n_maturities}."
        )

    guess: List[float] = [math.log(max(lambda_, 1.0e-8))]

    for i in range(3):
        for j in range(3):
            if spec.kp_mask[i, j]:
                guess.append(float(KP[i, j]))

    for i in range(3):
        if spec.theta_mask[i]:
            guess.append(float(thetaP[i]))

    if spec.sigma_type == "diag":
        sigma_diag = np.maximum(np.diag(Sigma), 1.0e-8)
        guess.extend(np.log(sigma_diag).tolist())
    else:
        guess.extend(
            [
                float(np.log(max(float(Sigma[0, 0]), 1.0e-8))),
                float(Sigma[1, 0]),
                float(np.log(max(float(Sigma[1, 1]), 1.0e-8))),
                float(Sigma[2, 0]),
                float(Sigma[2, 1]),
                float(np.log(max(float(Sigma[2, 2]), 1.0e-8))),
            ]
        )

    meas_var = np.maximum(H_diag, 1.0e-12)
    guess.extend((0.5 * np.log(meas_var)).tolist())

    x0 = np.array(guess, dtype=float)
    expected_n = n_free_params(spec, n_maturities)
    if x0.shape[0] != expected_n:
        raise RuntimeError(
            f"Warm-start length mismatch: got {x0.shape[0]}, expected {expected_n}."
        )
    return x0


def _maybe_warm_start_from_fit(
    fit: Optional[AFNSFitResult],
    spec: AFNSSpecification,
    n_maturities: int,
) -> Optional[np.ndarray]:
    """Return mapped warm-start vector when available; otherwise None."""
    if fit is None:
        return None
    if not np.isfinite(fit.loglik):
        return None
    try:
        return _warm_start_from_fit(fit, spec, n_maturities)
    except Exception:
        return None


def preferred_model_stepwise_search(
    yields: np.ndarray,
    taus: np.ndarray,
    delta: float,
    tstat_threshold: float = 1.96,
    lr_alpha: float = 0.05,
    max_steps: int = 8,
    initial_fit: Optional[AFNSFitResult] = None,
    initial_x0: Optional[np.ndarray] = None,
    optimizer_options: Optional[Dict[str, Any]] = None,
    progress: bool = False,
    progress_every_nfev: int = 200,
) -> Tuple[List[AFNSFitResult], AFNSFitResult, pd.DataFrame]:
    """General-to-specific reduction on K^P within diagonal-Sigma AFNS.

    Rule implemented to match the memo and user choice:
    1. Start from diagonal-Sigma AFNS with unrestricted K^P.
    2. Enumerate all admissible one-drop NON-diagonal K^P restrictions.
    3. Re-estimate every child specification from the same parent-fit warm start.
    4. Advance the search along the child with the highest log likelihood.
    5. Continue until all off-diagonal elements are zero (diagonal K^P).

    Notes:
    - `tstat_threshold` is retained for backward compatibility but not used as a
      stopping criterion in this rule.
    - LR p-values are reported for each candidate child as diagnostics only.
    """
    if tstat_threshold < 0.0:
        raise ValueError("tstat_threshold must be nonnegative.")
    if not (0.0 < lr_alpha < 1.0):
        raise ValueError("lr_alpha must be in (0,1).")

    current_mask = np.ones((3, 3), dtype=bool)
    all_fits: List[AFNSFitResult] = []
    step_rows: List[Dict[str, Any]] = []

    current_spec = AFNSSpecification(
        name=_candidate_name_from_mask(0, current_mask, unit_root=False),
        sigma_type="diag",
        kp_mask=current_mask,
        level_unit_root=False,
    )
    _progress_print(
        "[AFNS][PreferredSearch] Fitting initial unrestricted diagonal-Sigma specification.",
        progress,
    )
    if initial_x0 is None:
        initial_x0 = _maybe_warm_start_from_fit(initial_fit, current_spec, int(taus.shape[0]))
    current_fit = estimate_afns_model(
        yields=yields,
        taus=taus,
        delta=delta,
        spec=current_spec,
        x0=initial_x0,
        optimizer_options=optimizer_options,
        progress=progress,
        progress_label=current_spec.name,
        progress_every_nfev=progress_every_nfev,
    )
    all_fits.append(current_fit)
    max_loglik_so_far = float(current_fit.loglik)

    for step in range(1, max_steps + 1):
        free_offdiag = [
            (i, j) for i in range(3) for j in range(3) if i != j and current_mask[i, j]
        ]
        if not free_offdiag:
            break

        ll_unrestricted = float(current_fit.loglik)
        candidate_rows: List[Dict[str, Any]] = []
        candidate_choices: List[Tuple[str, np.ndarray, AFNSFitResult]] = []

        _progress_print(
            (
                f"[AFNS][PreferredSearch] Step {step}: evaluating "
                f"{len(free_offdiag)} one-drop candidates from {current_fit.spec.name}."
            ),
            progress,
        )

        for i_drop, j_drop in free_offdiag:
            drop_key = f"K[{i_drop+1},{j_drop+1}]"
            drop_score, drop_score_type = _kp_search_score_for_entry(current_fit, drop_key)
            new_mask = current_mask.copy()
            new_mask[i_drop, j_drop] = False
            cand_spec = AFNSSpecification(
                name=_candidate_name_from_mask(step, new_mask, unit_root=False),
                sigma_type="diag",
                kp_mask=new_mask,
                level_unit_root=False,
            )
            cand_fit = estimate_afns_model(
                yields=yields,
                taus=taus,
                delta=delta,
                spec=cand_spec,
                x0=_warm_start_from_fit(current_fit, cand_spec, int(taus.shape[0])),
                optimizer_options=optimizer_options,
                progress=progress,
                progress_label=cand_spec.name,
                progress_every_nfev=progress_every_nfev,
            )
            all_fits.append(cand_fit)
            candidate_choices.append((drop_key, new_mask, cand_fit))

            ll_restricted = float(cand_fit.loglik)
            lr_stat = max(0.0, 2.0 * (ll_unrestricted - ll_restricted))
            p_value = float(1.0 - chi2.cdf(lr_stat, 1))
            restriction_kept = bool(p_value >= lr_alpha)
            max_loglik_so_far = max(max_loglik_so_far, ll_unrestricted, ll_restricted)
            candidate_rows.append(
                {
                    "step": step,
                    "dropped_kp_entry": drop_key,
                    "dropped_entry_score": float(drop_score),
                    "dropped_entry_score_type": drop_score_type,
                    "loglik_unrestricted_prev_spec": ll_unrestricted,
                    "loglik_restricted_new_spec": ll_restricted,
                    "max_loglik_pair": float(max(ll_unrestricted, ll_restricted)),
                    "max_loglik_so_far": float(max_loglik_so_far),
                    "lr_statistic_df1": float(lr_stat),
                    "lr_p_value": p_value,
                    "restriction_kept_not_rejected": restriction_kept,
                    "lr_alpha": float(lr_alpha),
                    "n_params_unrestricted": int(current_fit.n_params),
                    "n_params_restricted": int(cand_fit.n_params),
                    "restricted_spec_label": cand_fit.spec.name,
                    "unrestricted_spec_label": current_fit.spec.name,
                }
            )

        if not candidate_choices:
            break

        ordered_candidate_indices = sorted(
            range(len(candidate_choices)),
            key=lambda idx: (
                -float(candidate_choices[idx][2].loglik),
                float(candidate_choices[idx][2].bic),
                candidate_choices[idx][0],
            ),
        )
        rank_map = {idx: rank for rank, idx in enumerate(ordered_candidate_indices, start=1)}
        best_idx = ordered_candidate_indices[0]
        selected_drop_key, selected_mask, selected_fit = candidate_choices[best_idx]

        for idx, row in enumerate(candidate_rows):
            row["candidate_rank_by_loglik"] = int(rank_map[idx])
            row["selected_for_next_step"] = bool(idx == best_idx)

        step_rows.extend(candidate_rows)

        selected_row = candidate_rows[best_idx]
        _progress_print(
            (
                f"[AFNS][PreferredSearch] Step {step}: selected {selected_drop_key} "
                f"with child_loglik={selected_fit.loglik:.6f}, "
                f"LR p-value={selected_row['lr_p_value']:.6f}, "
                f"keep_restriction={selected_row['restriction_kept_not_rejected']}"
            ),
            progress,
        )

        current_fit = selected_fit
        current_mask = selected_mask

    # Select the stationary preferred-search winner by the same information-criterion
    # ordering used in the model-selection table before imposing the level unit root.
    searched_stationary_fits = list(all_fits)
    best_stationary_fit = min(
        searched_stationary_fits,
        key=lambda fit: (float(fit.bic), float(fit.aic)),
    )
    preferred_mask = best_stationary_fit.spec.kp_mask.copy()
    preferred_spec = AFNSSpecification(
        name="Preferred AFNS",
        sigma_type="diag",
        kp_mask=preferred_mask,
        level_unit_root=True,
        theta_mask=np.array([False, True, True], dtype=bool),
        description="Best stationary preferred-search mask by BIC/AIC with unit-root level imposed; user may override preferred choice.",
    )
    preferred_fit = estimate_afns_model(
        yields=yields,
        taus=taus,
        delta=delta,
        spec=preferred_spec,
        x0=_warm_start_from_fit(best_stationary_fit, preferred_spec, int(taus.shape[0])),
        optimizer_options=optimizer_options,
        progress=progress,
        progress_label=preferred_spec.name,
        progress_every_nfev=progress_every_nfev,
    )
    all_fits.append(preferred_fit)
    search_df = pd.DataFrame(step_rows)
    return all_fits, preferred_fit, search_df


def _ensure_dataframe(
    yields: pd.DataFrame | np.ndarray,
    taus: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Standardize yields input to DataFrame + maturity vector."""
    if isinstance(yields, pd.DataFrame):
        df = yields.copy()
        if taus is None:
            try:
                tau = np.array([float(c) for c in df.columns], dtype=float)
            except Exception as exc:
                raise ValueError(
                    "When yields is a DataFrame, columns must be convertible to float maturities, "
                    "or pass taus explicitly."
                ) from exc
        else:
            tau = np.asarray(taus, dtype=float)
            if df.shape[1] != tau.shape[0]:
                raise ValueError("DataFrame column count must match len(taus).")
            df = df.copy()
            df.columns = tau
        return df, tau

    if taus is None:
        raise ValueError("taus must be provided when yields is a NumPy array.")
    y = np.asarray(yields, dtype=float)
    tau = np.asarray(taus, dtype=float)
    if y.shape[1] != tau.shape[0]:
        raise ValueError("yields second dimension must match len(taus).")
    index = pd.RangeIndex(start=0, stop=y.shape[0], step=1)
    df = pd.DataFrame(y, index=index, columns=tau)
    return df, tau


def run_afns_workflow(
    yields: pd.DataFrame | np.ndarray,
    taus: Optional[np.ndarray],
    delta: float,
    output_dir: Optional[str | Path] = None,
    preferred_search: bool = True,
    search_criterion: str = "bic",
    preferred_tstat_threshold: float = 1.96,
    preferred_lr_alpha: float = 0.05,
    forecast_origin_start_index: Optional[int] = None,
    forecast_horizons_months: Sequence[float] = (12.0, 24.0),
    decomposition_maturities: Sequence[float] = DEFAULT_DECOMPOSITION_MATURITIES,
    target_forecast_maturity: float = 3.0,
    optimizer_options: Optional[Dict[str, Any]] = None,
    independent_initial_fit: Optional[AFNSFitResult] = None,
    progress: bool = False,
    progress_every_nfev: int = 200,
) -> AFNSWorkflowOutput:
    """Run complete AFNS estimation/comparison/decomposition workflow."""
    yields_df, tau = _ensure_dataframe(yields, taus)
    y = yields_df.to_numpy(dtype=float)

    _progress_print(
        (
            f"[AFNS] Workflow start: T={y.shape[0]}, N={y.shape[1]}, "
            f"preferred_search={preferred_search}"
        ),
        progress,
    )

    # Benchmarks
    independent_spec = default_independent_factor_spec()
    independent_x0 = _maybe_warm_start_from_fit(
        independent_initial_fit,
        independent_spec,
        int(tau.shape[0]),
    )
    independent_fit = estimate_afns_model(
        yields=y,
        taus=tau,
        delta=delta,
        spec=independent_spec,
        x0=independent_x0,
        optimizer_options=optimizer_options,
        progress=progress,
        progress_label="Independent-Factor AFNS",
        progress_every_nfev=progress_every_nfev,
    )
    unconstrained_spec = default_unconstrained_spec()
    unconstrained_x0 = _maybe_warm_start_from_fit(
        independent_fit,
        unconstrained_spec,
        int(tau.shape[0]),
    )
    unconstrained_fit = estimate_afns_model(
        yields=y,
        taus=tau,
        delta=delta,
        spec=unconstrained_spec,
        x0=unconstrained_x0,
        optimizer_options=optimizer_options,
        progress=progress,
        progress_label="Unconstrained AFNS",
        progress_every_nfev=progress_every_nfev,
    )

    candidate_fits: List[AFNSFitResult] = []
    preferred_search_candidate_fits: List[AFNSFitResult] = []
    preferred_search_df = pd.DataFrame()
    if preferred_search:
        # search_criterion is retained for backward compatibility but no longer used.
        _ = search_criterion
        search_fits, preferred_fit, preferred_search_df = preferred_model_stepwise_search(
            yields=y,
            taus=tau,
            delta=delta,
            tstat_threshold=preferred_tstat_threshold,
            lr_alpha=preferred_lr_alpha,
            initial_fit=unconstrained_fit,
            optimizer_options=optimizer_options,
            progress=progress,
            progress_every_nfev=progress_every_nfev,
        )
        candidate_fits.extend(search_fits)
        preferred_search_candidate_fits = list(search_fits)
    else:
        preferred_spec = default_preferred_us_pattern_spec()
        preferred_x0 = _maybe_warm_start_from_fit(
            unconstrained_fit,
            preferred_spec,
            int(tau.shape[0]),
        )
        preferred_fit = estimate_afns_model(
            yields=y,
            taus=tau,
            delta=delta,
            spec=preferred_spec,
            x0=preferred_x0,
            optimizer_options=optimizer_options,
            progress=progress,
            progress_label="Preferred AFNS",
            progress_every_nfev=progress_every_nfev,
        )
        candidate_fits.append(preferred_fit)

    fit_results: Dict[str, AFNSFitResult] = {
        preferred_fit.spec.name: preferred_fit,
        independent_fit.spec.name: independent_fit,
        unconstrained_fit.spec.name: unconstrained_fit,
    }

    all_selection_fits = candidate_fits + [independent_fit, unconstrained_fit]
    selection_df = model_selection_table(all_selection_fits)

    lr_df = lr_test_table(preferred=preferred_fit, comparators=[independent_fit, unconstrained_fit])

    forecast_details_list: List[pd.DataFrame] = []
    forecast_summary_list: List[pd.DataFrame] = []
    decomposition_list: List[pd.DataFrame] = []

    for model_fit in fit_results.values():
        _progress_print(
            f"[AFNS] Building diagnostics for {model_fit.spec.name}.",
            progress,
        )
        detail_df, summary_df, model_decomposition_df = build_single_fit_diagnostics(
            fit=model_fit,
            yields_df=yields_df,
            horizons_months=forecast_horizons_months,
            target_maturity=target_forecast_maturity,
            decomposition_maturities=decomposition_maturities,
            forecast_origin_start_index=forecast_origin_start_index,
        )
        forecast_details_list.append(detail_df)
        forecast_summary_list.append(summary_df)
        decomposition_list.append(model_decomposition_df)

    forecast_detail_df = (
        pd.concat(forecast_details_list, axis=0, ignore_index=True)
        if forecast_details_list
        else pd.DataFrame()
    )
    forecast_summary_df = (
        pd.concat(forecast_summary_list, axis=0, ignore_index=True)
        if forecast_summary_list
        else pd.DataFrame()
    )
    if not forecast_summary_df.empty:
        forecast_summary_df = (
            forecast_summary_df.groupby(["model_label", "forecast_horizon_months"], as_index=False)
            .agg(
                mean_forecast_error=("mean_forecast_error", "mean"),
                rmse=("rmse", "mean"),
            )
            .sort_values(["model_label", "forecast_horizon_months"])
        )

    decomposition_df = (
        pd.concat(decomposition_list, axis=0, ignore_index=True)
        if decomposition_list
        else pd.DataFrame()
    )

    output = AFNSWorkflowOutput(
        fit_results=fit_results,
        model_selection_results=selection_df,
        preferred_search_results=preferred_search_df,
        lr_test_results=lr_df,
        forecast_error_results=forecast_detail_df,
        forecast_error_summary=forecast_summary_df,
        decomposition_results=decomposition_df,
        all_specification_fits=all_selection_fits,
        preferred_search_candidate_fits=preferred_search_candidate_fits,
    )

    if output_dir is not None:
        _progress_print(f"[AFNS] Saving workflow outputs to {output_dir}", progress)
        save_workflow_outputs(output, output_dir)
        _progress_print("[AFNS] Output files saved.", progress)

    return output


def _serialize_params(fit: AFNSFitResult) -> Dict[str, Any]:
    """Serialize core model parameter outputs to JSON-safe dict."""
    return {
        "model_label": fit.spec.name,
        "specification_label": fit.spec.name,
        "converged": fit.success,
        "message": fit.message,
        "optimizer_status": fit.optimizer_status,
        "optimizer_nit": fit.optimizer_nit,
        "optimizer_nfev": fit.optimizer_nfev,
        "log_likelihood": fit.loglik,
        "negative_log_likelihood": fit.neg_loglik,
        "optimizer_objective_value": fit.optimizer_fun,
        "optimizer_x": fit.optimizer_x.tolist(),
        "n_free_parameters": fit.n_params,
        "AIC": fit.aic,
        "BIC": fit.bic,
        "n_starts": fit.n_starts,
        "lambda": fit.params.lambda_,
        "KP": fit.params.KP.tolist(),
        "kp_mask": fit.spec.kp_mask.astype(int).tolist(),
        "kp_fixed": fit.spec.kp_fixed.tolist(),
        "thetaP": fit.params.thetaP.tolist(),
        "theta_mask": fit.spec.theta_mask.astype(int).tolist(),
        "Sigma": fit.params.Sigma.tolist(),
        "H_diag": np.diag(fit.params.H).tolist(),
        "delta": fit.delta,
        "taus": fit.taus.tolist(),
        "level_unit_root": fit.spec.level_unit_root,
        "sigma_type": fit.spec.sigma_type,
        "kp_zero_restrictions": fit.spec.zero_restrictions_text,
        "kp_tstats": fit.kp_tstats,
    }


def _spec_from_serialized_params(payload: Dict[str, Any]) -> AFNSSpecification:
    """Reconstruct an AFNS specification from a saved JSON payload."""
    sigma_type = str(payload["sigma_type"])
    level_unit_root = bool(payload.get("level_unit_root", False))
    model_label = str(payload.get("model_label") or payload.get("specification_label") or "Saved AFNS")

    if "kp_mask" in payload:
        kp_mask = np.asarray(payload["kp_mask"], dtype=bool)
    else:
        kp_mask = np.ones((3, 3), dtype=bool)
        zero_text = str(payload.get("kp_zero_restrictions", "None"))
        for i_txt, j_txt, _ in re.findall(r"K\[(\d+),(\d+)\]=([^,\s]+)", zero_text):
            kp_mask[int(i_txt) - 1, int(j_txt) - 1] = False
        if level_unit_root:
            kp_mask[0, 0] = False

    if "kp_fixed" in payload:
        kp_fixed = np.asarray(payload["kp_fixed"], dtype=float)
    else:
        kp_fixed = np.zeros((3, 3), dtype=float)
        if "KP" in payload:
            kp_payload = np.asarray(payload["KP"], dtype=float)
            if kp_payload.shape == (3, 3):
                kp_fixed = np.where(kp_mask, 0.0, kp_payload)

    if "theta_mask" in payload:
        theta_mask = np.asarray(payload["theta_mask"], dtype=bool)
    else:
        theta_mask = np.array([not level_unit_root, True, True], dtype=bool)
        if not level_unit_root:
            theta_mask[:] = True

    return AFNSSpecification(
        name=model_label,
        sigma_type=sigma_type,
        kp_mask=kp_mask,
        kp_fixed=kp_fixed,
        level_unit_root=level_unit_root,
        theta_mask=theta_mask,
        description="Reconstructed from serialized parameter payload.",
    )


def fit_from_serialized_params(
    payload: Dict[str, Any],
    yields: pd.DataFrame | np.ndarray,
    taus: Optional[np.ndarray] = None,
) -> AFNSFitResult:
    """Rebuild Kalman filter / smoother outputs from saved parameter JSON."""
    yields_df, tau = _ensure_dataframe(yields, taus)
    tau_payload = np.asarray(payload["taus"], dtype=float)
    if tau.shape != tau_payload.shape or not np.allclose(tau, tau_payload, atol=1.0e-10, rtol=0.0):
        raise ValueError("Input maturities do not match serialized payload taus.")

    spec = _spec_from_serialized_params(payload)
    KP = np.asarray(payload["KP"], dtype=float)
    thetaP = np.asarray(payload["thetaP"], dtype=float)
    Sigma = np.asarray(payload["Sigma"], dtype=float)
    H_diag = np.asarray(payload["H_diag"], dtype=float)
    if KP.shape != (3, 3):
        raise ValueError("Serialized KP must be 3x3.")
    if thetaP.shape != (3,):
        raise ValueError("Serialized thetaP must have length 3.")
    if Sigma.shape != (3, 3):
        raise ValueError("Serialized Sigma must be 3x3.")
    if H_diag.shape != tau.shape:
        raise ValueError("Serialized H_diag length does not match input maturities.")

    delta = float(payload["delta"])
    lambda_ = float(payload["lambda"])
    H = np.diag(np.maximum(H_diag, 1.0e-12))
    log_meas_std = 0.5 * np.log(np.maximum(H_diag, 1.0e-12))
    params = AFNSStructuralParams(
        lambda_=lambda_,
        KP=KP,
        thetaP=thetaP,
        Sigma=Sigma,
        H=H,
        log_meas_std=log_meas_std,
    )

    y = yields_df.to_numpy(dtype=float)
    B = ns_loadings(lambda_, tau)
    a = afns_yield_adjustment(lambda_, tau, Sigma)
    Phi, Q = van_loan_discretization(KP, Sigma, delta)
    c = (np.eye(3, dtype=float) - Phi) @ thetaP
    x_init, P_init = initialize_state(
        yields=y,
        B=B,
        a=a,
        H=H,
        Phi=Phi,
        Q=Q,
        thetaP=thetaP,
        level_unit_root=spec.level_unit_root,
    )
    kf = kalman_filter_loglik(
        yields=y,
        B=B,
        a=a,
        Phi=Phi,
        c=c,
        Q=Q,
        H=H,
        x0=x_init,
        P0=P_init,
        store_outputs=True,
    )
    x_smooth, P_smooth = rts_smoother(
        filtered_states=kf.filtered_states,
        filtered_covs=kf.filtered_covs,
        predicted_states=kf.predicted_states,
        predicted_covs=kf.predicted_covs,
        Phi=Phi,
        c=c,
    )

    npar = int(payload.get("n_free_parameters", n_free_params(spec, int(tau.shape[0]))))
    ll = float(kf.loglik)
    aic = float(payload.get("AIC", 2.0 * npar - 2.0 * ll))
    bic = float(payload.get("BIC", np.log(y.shape[0]) * npar - 2.0 * ll))
    optimizer_x_raw = payload.get("optimizer_x")
    if optimizer_x_raw is None:
        optimizer_x = warm_start_from_serialized_params(payload, spec, int(tau.shape[0]))
    else:
        optimizer_x = np.asarray(optimizer_x_raw, dtype=float)

    return AFNSFitResult(
        spec=spec,
        success=bool(payload.get("converged", True) and kf.success),
        message=f"{payload.get('message', 'Serialized AFNS parameters')}; {kf.message}",
        optimizer_status=int(payload.get("optimizer_status", 0)),
        optimizer_nit=int(payload.get("optimizer_nit", 0)),
        optimizer_nfev=int(payload.get("optimizer_nfev", 0)),
        loglik=ll,
        neg_loglik=-ll,
        n_params=npar,
        aic=aic,
        bic=bic,
        params=params,
        taus=tau.copy(),
        delta=delta,
        B=B,
        a=a,
        Phi=Phi,
        c=c,
        Q=Q,
        kalman=kf,
        smoothed_states=x_smooth,
        smoothed_covs=P_smooth,
        optimizer_x=np.asarray(optimizer_x, dtype=float),
        optimizer_fun=float(payload.get("optimizer_objective_value", -ll)),
        param_standard_errors=None,
        kp_tstats={str(k): float(v) for k, v in payload.get("kp_tstats", {}).items()},
        n_starts=int(payload.get("n_starts", 1)),
    )


def build_single_fit_diagnostics(
    fit: AFNSFitResult,
    yields_df: pd.DataFrame,
    horizons_months: Sequence[float] = (12.0, 24.0),
    decomposition_maturities: Sequence[float] = DEFAULT_DECOMPOSITION_MATURITIES,
    target_maturity: float = 3.0,
    forecast_origin_start_index: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the standard diagnostics bundle for one fitted specification."""
    forecast_detail_frames: List[pd.DataFrame] = []
    forecast_summary_frames: List[pd.DataFrame] = []
    for state_type in ("filtered", "smoothed"):
        detail_df, summary_df = forecast_errors_target_maturity(
            fit=fit,
            yields_df=yields_df,
            horizons_months=horizons_months,
            target_maturity=target_maturity,
            origin_start_index=forecast_origin_start_index,
            state_type=state_type,
        )
        forecast_detail_frames.append(detail_df)
        forecast_summary_frames.append(summary_df)

    forecast_detail_df = pd.concat(forecast_detail_frames, axis=0, ignore_index=True)
    forecast_summary_df = pd.concat(forecast_summary_frames, axis=0, ignore_index=True)
    if not forecast_summary_df.empty:
        forecast_summary_df = (
            forecast_summary_df.groupby(["model_label", "forecast_horizon_months"], as_index=False)
            .agg(
                mean_forecast_error=("mean_forecast_error", "mean"),
                rmse=("rmse", "mean"),
            )
            .sort_values(["model_label", "forecast_horizon_months"])
        )

    decomposition_df = pd.concat(
        [
            decomposition_from_states(
                fit=fit,
                yields_df=yields_df,
                state_type="filtered",
                maturities=decomposition_maturities,
            ),
            decomposition_from_states(
                fit=fit,
                yields_df=yields_df,
                state_type="smoothed",
                maturities=decomposition_maturities,
            ),
        ],
        axis=0,
        ignore_index=True,
    )

    return forecast_detail_df, forecast_summary_df, decomposition_df


def save_single_fit_outputs(
    fit: AFNSFitResult,
    yields_df: pd.DataFrame,
    output_dir: str | Path,
    forecast_horizons_months: Sequence[float] = (12.0, 24.0),
    decomposition_maturities: Sequence[float] = DEFAULT_DECOMPOSITION_MATURITIES,
    target_forecast_maturity: float = 3.0,
    forecast_origin_start_index: Optional[int] = None,
) -> None:
    """Save one fitted model with the same core artifacts needed for later reuse."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_selection_table([fit]).to_csv(out / "model_selection_results.csv", index=False)
    forecast_detail_df, forecast_summary_df, decomposition_df = build_single_fit_diagnostics(
        fit=fit,
        yields_df=yields_df,
        horizons_months=forecast_horizons_months,
        decomposition_maturities=decomposition_maturities,
        target_maturity=target_forecast_maturity,
        forecast_origin_start_index=forecast_origin_start_index,
    )

    forecast_detail_df.to_csv(out / "forecast_error_results.csv", index=False)
    forecast_summary_df.to_csv(out / "forecast_error_summary.csv", index=False)
    decomposition_df.to_csv(out / "decomposition_results.csv", index=False)

    payload = _serialize_params(fit)
    with (out / "estimated_parameters.json").open("w", encoding="utf-8") as f:
        json.dump({fit.spec.name: payload}, f, indent=2)
    with (out / "all_specification_parameters.json").open("w", encoding="utf-8") as f:
        json.dump([payload], f, indent=2)

    tag = fit.spec.name.lower().replace(" ", "_")
    np.savez_compressed(
        out / "state_outputs.npz",
        **{
            f"{tag}_filtered_states": fit.kalman.filtered_states,
            f"{tag}_smoothed_states": fit.smoothed_states,
            f"{tag}_innovations": fit.kalman.innovations,
        },
    )


def save_workflow_outputs(output: AFNSWorkflowOutput, output_dir: str | Path) -> None:
    """Write all required AFNS outputs to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    output.model_selection_results.to_csv(out / "model_selection_results.csv", index=False)
    output.preferred_search_results.to_csv(out / "preferred_search_results.csv", index=False)
    output.lr_test_results.to_csv(out / "lr_test_results.csv", index=False)
    output.forecast_error_results.to_csv(out / "forecast_error_results.csv", index=False)
    output.forecast_error_summary.to_csv(out / "forecast_error_summary.csv", index=False)
    output.decomposition_results.to_csv(out / "decomposition_results.csv", index=False)

    params_payload = {
        label: _serialize_params(fit) for label, fit in output.fit_results.items()
    }
    with (out / "estimated_parameters.json").open("w", encoding="utf-8") as f:
        json.dump(params_payload, f, indent=2)

    all_spec_params = [
        _serialize_params(fit) for fit in output.all_specification_fits
    ]
    with (out / "all_specification_parameters.json").open("w", encoding="utf-8") as f:
        json.dump(all_spec_params, f, indent=2)

    # Save states as NPZ for compact storage and easy re-loading.
    state_arrays: Dict[str, np.ndarray] = {}
    for label, fit in output.fit_results.items():
        tag = label.lower().replace(" ", "_")
        state_arrays[f"{tag}_filtered_states"] = fit.kalman.filtered_states
        state_arrays[f"{tag}_smoothed_states"] = fit.smoothed_states
        state_arrays[f"{tag}_innovations"] = fit.kalman.innovations
    np.savez_compressed(out / "state_outputs.npz", **state_arrays)


def simulate_afns_yields(
    T: int,
    taus: Sequence[float],
    delta: float,
    lambda_: float = 0.6,
    KP: Optional[np.ndarray] = None,
    thetaP: Optional[np.ndarray] = None,
    Sigma: Optional[np.ndarray] = None,
    H_diag: Optional[np.ndarray] = None,
    seed: int = 1234,
) -> pd.DataFrame:
    """Generate synthetic AFNS-like yields for smoke testing the code path."""
    rng = np.random.default_rng(seed)
    tau = np.asarray(taus, dtype=float)
    N = tau.shape[0]
    if KP is None:
        KP = np.array(
            [
                [0.10, 0.00, 0.00],
                [0.02, 0.45, -0.05],
                [0.00, 0.00, 0.65],
            ],
            dtype=float,
        )
    if thetaP is None:
        thetaP = np.array([0.03, -0.01, 0.00], dtype=float)
    if Sigma is None:
        Sigma = np.diag([0.010, 0.012, 0.015])
    if H_diag is None:
        H_diag = np.full(N, 1.0e-6, dtype=float)

    B = ns_loadings(lambda_, tau)
    a = afns_yield_adjustment(lambda_, tau, Sigma)
    Phi, Q = van_loan_discretization(KP, Sigma, delta)
    c = (np.eye(3) - Phi) @ thetaP
    H = np.diag(H_diag)

    x = np.zeros((T, 3), dtype=float)
    y = np.zeros((T, N), dtype=float)
    x[0, :] = thetaP
    for t in range(1, T):
        x[t, :] = c + Phi @ x[t - 1, :] + rng.multivariate_normal(np.zeros(3), Q)
    for t in range(T):
        y[t, :] = a + B @ x[t, :] + rng.multivariate_normal(np.zeros(N), H)

    idx = pd.RangeIndex(start=0, stop=T, step=1, name="t")
    return pd.DataFrame(y, index=idx, columns=tau)
