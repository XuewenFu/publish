"""Command-line runner for AFNS estimation workflow.

Usage examples:

1) Synthetic smoke test (no data needed):
   python3 codes/run_afns_estimation.py --simulate-demo --output-dir results/output_demo

2) Real data CSV with numeric maturity columns:
   python3 codes/run_afns_estimation.py \
       --input-csv path/to/yields.csv \
       --date-col date \
       --maturity-cols auto \
       --delta 0.0476190476 \
       --output-dir results/output_real

CSV expectation:
- Rows are dates (or observations).
- One column is a date column (`--date-col`) or no date column.
- Remaining selected maturity columns are yields in decimal units.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from afns_estimation import (
    AFNSWorkflowOutput,
    _maybe_warm_start_from_fit,
    default_independent_factor_spec,
    default_unconstrained_spec,
    estimate_afns_model,
    fit_from_serialized_params,
    model_selection_table,
    preferred_model_stepwise_search,
    run_afns_workflow,
    save_single_fit_outputs,
    simulate_afns_yields,
    warm_start_from_serialized_params,
)


def _parse_maturity_list(raw: str) -> Optional[List[float]]:
    token = raw.strip().lower()
    if token == "auto":
        return None
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def load_yield_data_from_csv(
    csv_path: str | Path,
    maturity_cols: Optional[List[float]],
    date_col: str | None,
) -> pd.DataFrame:
    """Read and format yield panel from CSV."""
    df = pd.read_csv(csv_path)
    if date_col is not None and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).set_index(date_col)
    else:
        df.index = pd.RangeIndex(start=0, stop=df.shape[0], step=1)

    # Build one numeric-column map once to avoid repeated scanning/parsing.
    col_map = {}
    for c in df.columns:
        if date_col is not None and c == date_col:
            continue
        try:
            col_map[float(c)] = c
        except Exception:
            continue

    if maturity_cols is None:
        # Auto-detect numeric maturity columns and sort by maturity value.
        if not col_map:
            raise ValueError(
                "Could not auto-detect numeric maturity columns. "
                "Provide --maturity-cols explicitly."
            )
        detected = sorted(col_map.keys())
        ordered = df[[col_map[m] for m in detected]]
        ordered.columns = detected
    else:
        desired = [str(m) for m in maturity_cols]
        if set(desired).issubset(df.columns):
            ordered = df[desired]
            ordered.columns = maturity_cols
        else:
            missing = [m for m in maturity_cols if m not in col_map]
            if missing:
                raise ValueError(
                    f"Could not find maturity columns for {missing}. "
                    f"Available columns: {list(df.columns)}"
                )
            ordered = df[[col_map[m] for m in maturity_cols]]
            ordered.columns = maturity_cols

    ordered = ordered.apply(pd.to_numeric, errors="coerce")
    # Keep unbalanced panels for state-space estimation; only drop rows with no yield data at all.
    ordered = ordered.dropna(how="all")
    return ordered


def _fit_summary_payload(fit: object) -> dict:
    """Build a consistent fit summary payload for JSON export."""
    return {
        "specification_label": fit.spec.name,
        "success": bool(fit.success),
        "message": fit.message,
        "log_likelihood": float(fit.loglik),
        "n_free_parameters": int(fit.n_params),
        "AIC": float(fit.aic),
        "BIC": float(fit.bic),
        "optimizer_status": int(fit.optimizer_status),
        "optimizer_nit": int(fit.optimizer_nit),
        "optimizer_nfev": int(fit.optimizer_nfev),
        "n_starts": int(fit.n_starts),
    }


def _save_json_summary(output_path: Path, filename: str, payload: dict) -> None:
    """Write JSON summary payload to output directory."""
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / filename).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def _save_preferred_search_bridge_fit(
    previous_fit: object | None,
    preferred_fit: object | None,
    yields_df: pd.DataFrame,
    output_path: Path,
    folder_name: str = "stationary_before_unit_root",
) -> bool:
    """Save the last stationary preferred-search fit when it beats the final preferred fit on both ICs."""
    if previous_fit is None or preferred_fit is None:
        return False

    if not (
        float(previous_fit.aic) < float(preferred_fit.aic)
        and float(previous_fit.bic) < float(preferred_fit.bic)
    ):
        return False

    bridge_dir = output_path / folder_name
    save_single_fit_outputs(
        fit=previous_fit,
        yields_df=yields_df,
        output_dir=bridge_dir,
    )
    _save_json_summary(
        output_path=bridge_dir,
        filename=f"{folder_name}_summary.json",
        payload=_fit_summary_payload(previous_fit),
    )
    return True


def _save_full_workflow_subfolders(
    output: AFNSWorkflowOutput,
    yields_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Mirror the single-mode output layout inside one full-workflow directory."""
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)

    independent_fit = output.fit_results.get("Independent-Factor AFNS")
    if independent_fit is not None:
        independent_dir = base / "independent_only"
        save_single_fit_outputs(
            fit=independent_fit,
            yields_df=yields_df,
            output_dir=independent_dir,
        )
        _save_json_summary(
            output_path=independent_dir,
            filename="independent_only_summary.json",
            payload=_fit_summary_payload(independent_fit),
        )

    unconstrained_fit = output.fit_results.get("Unconstrained AFNS")
    if unconstrained_fit is not None:
        unconstrained_dir = base / "unconstrained_only"
        save_single_fit_outputs(
            fit=unconstrained_fit,
            yields_df=yields_df,
            output_dir=unconstrained_dir,
        )
        _save_json_summary(
            output_path=unconstrained_dir,
            filename="unconstrained_only_summary.json",
            payload=_fit_summary_payload(unconstrained_fit),
        )

    preferred_fit = output.fit_results.get("Preferred AFNS")
    if preferred_fit is not None and output.preferred_search_candidate_fits:
        preferred_dir = base / "preferred_search_only"
        save_single_fit_outputs(
            fit=preferred_fit,
            yields_df=yields_df,
            output_dir=preferred_dir,
        )
        _save_json_summary(
            output_path=preferred_dir,
            filename="preferred_search_preferred_summary.json",
            payload=_fit_summary_payload(preferred_fit),
        )
        output.preferred_search_results.to_csv(preferred_dir / "preferred_search_steps.csv", index=False)
        model_selection_table(output.preferred_search_candidate_fits).to_csv(
            preferred_dir / "preferred_search_model_selection.csv",
            index=False,
        )
        bridge_fit = output.preferred_search_candidate_fits[-2] if len(output.preferred_search_candidate_fits) >= 2 else None
        if _save_preferred_search_bridge_fit(
            previous_fit=bridge_fit,
            preferred_fit=preferred_fit,
            yields_df=yields_df,
            output_path=preferred_dir,
        ):
            print(
                "[AFNS] Saved stationary pre-unit-root preferred-search fit because its AIC/BIC are lower than the final preferred fit.",
                flush=True,
            )


def _maybe_build_sanity_warm_start(
    sanity_fit: object | None,
    spec: object,
    n_maturities: int,
    enabled: bool,
) -> np.ndarray | None:
    """Optionally transform the sanity fit into a warm-start vector."""
    if not enabled or sanity_fit is None:
        return None
    return _maybe_warm_start_from_fit(
        sanity_fit,
        spec,
        n_maturities,
    )


def _resolve_warm_start_path(
    warm_start_from_json: str | None,
    warm_start_from_output_dir: str | None,
) -> Path | None:
    """Resolve the explicit warm-start source path from CLI arguments."""
    if warm_start_from_json is not None:
        return Path(warm_start_from_json)

    if warm_start_from_output_dir is None:
        return None

    output_dir = Path(warm_start_from_output_dir)
    for candidate in ("estimated_parameters.json", "all_specification_parameters.json"):
        path = output_dir / candidate
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find estimated_parameters.json or all_specification_parameters.json "
        f"inside warm-start output directory: {output_dir}"
    )


def _load_warm_start_payload(json_path: Path, preferred_labels: List[str]) -> dict:
    """Load one serialized model payload from JSON, preferring requested labels."""
    if not json_path.exists():
        raise FileNotFoundError(f"Warm-start JSON file not found: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    payloads: List[dict] = []

    if isinstance(data, dict):
        if all(isinstance(v, dict) for v in data.values()):
            payloads = list(data.values())
        else:
            payloads = [data]
    elif isinstance(data, list):
        payloads = [item for item in data if isinstance(item, dict)]
    else:
        raise ValueError(f"Unsupported warm-start JSON structure in {json_path}")

    if not payloads:
        raise ValueError(f"No parameter payloads found in warm-start JSON: {json_path}")

    for label in preferred_labels:
        for payload in payloads:
            payload_label = payload.get("model_label") or payload.get("specification_label")
            if payload_label == label:
                return payload

    if len(payloads) == 1:
        return payloads[0]

    available = [payload.get("model_label") or payload.get("specification_label") for payload in payloads]
    raise ValueError(
        "Could not find a matching warm-start model label. "
        f"Preferred labels: {preferred_labels}. Available labels: {available}"
    )


def _warm_start_x0_from_disk(
    json_path: Path | None,
    spec: object,
    n_maturities: int,
    preferred_labels: List[str],
) -> tuple[np.ndarray | None, str | None]:
    """Build target-spec warm-start vector from saved JSON if requested."""
    if json_path is None:
        return None, None
    payload = _load_warm_start_payload(json_path, preferred_labels=preferred_labels)
    x0 = warm_start_from_serialized_params(
        payload=payload,
        spec=spec,
        n_maturities=n_maturities,
    )
    payload_label = payload.get("model_label") or payload.get("specification_label")
    return x0, payload_label


def _warm_start_fit_from_disk(
    json_path: Path | None,
    yields_df: pd.DataFrame,
    taus: np.ndarray,
    preferred_labels: List[str],
) -> tuple[object | None, str | None]:
    """Rebuild a saved fit for use as the workflow's independent-model warm start."""
    if json_path is None:
        return None, None
    payload = _load_warm_start_payload(json_path, preferred_labels=preferred_labels)
    fit = fit_from_serialized_params(
        payload=payload,
        yields=yields_df,
        taus=taus,
    )
    payload_label = payload.get("model_label") or payload.get("specification_label")
    return fit, payload_label


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate AFNS models and export required outputs.")
    parser.add_argument("--input-csv", type=str, default=None, help="Path to input yield CSV file.")
    parser.add_argument(
        "--maturity-cols",
        type=str,
        default="auto",
        help=(
            "Comma-separated maturity list in months, or 'auto' to detect numeric "
            "columns from the input CSV. Default: auto."
        ),
    )
    parser.add_argument("--date-col", type=str, default="date", help="Date column name in CSV.")
    parser.add_argument(
        "--delta",
        type=float,
        default=1.0 / 21.0,
        help=(
            "Observation spacing in months (same unit as maturities). "
            "Default assumes 21 trading days per month: delta=1/21."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/output_afns",
        help="Directory to save model outputs.",
    )
    parser.add_argument(
        "--preferred-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run preferred-model search within diagonal-Sigma AFNS family by "
            "fitting all one-drop off-diagonal candidates at each step and "
            "advancing along the child with the highest log likelihood."
        ),
    )
    parser.add_argument(
        "--search-criterion",
        type=str,
        default="bic",
        choices=["aic", "bic"],
        help="Deprecated compatibility argument (ignored in the current preferred-search implementation).",
    )
    parser.add_argument(
        "--preferred-tstat-threshold",
        type=float,
        default=1.96,
        help="Compatibility argument; current search ranks and logs parent-fit scores but does not stop on a t-stat threshold.",
    )
    parser.add_argument(
        "--preferred-lr-alpha",
        type=float,
        default=0.05,
        help="LR-test significance level reported for each one-drop candidate step.",
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=1200,
        help="Maximum optimizer iterations per model fit.",
    )
    parser.add_argument(
        "--ftol",
        type=float,
        default=1.0e-14,
        help="Optimizer function tolerance.",
    )
    parser.add_argument(
        "--gtol",
        type=float,
        default=1.0e-8,
        help="Optimizer gradient tolerance.",
    )
    parser.add_argument(
        "--n-starts",
        type=int,
        default=3,
        help="Number of optimizer starts per model; best log-likelihood is kept. Default: 3.",
    )
    parser.add_argument(
        "--start-scale",
        type=float,
        default=0.05,
        help="Random perturbation scale for additional optimizer starts.",
    )
    parser.add_argument(
        "--sanity-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run a quick pre-check first: estimate only Independent-Factor AFNS with "
            "reduced optimizer budget and no preferred-search."
        ),
    )
    parser.add_argument(
        "--sanity-maxiter",
        type=int,
        default=120,
        help="Maximum optimizer iterations for the fast sanity run.",
    )
    parser.add_argument(
        "--reuse-sanity-fit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reuse the fast sanity Independent-Factor fit as a warm start for the "
            "subsequent final estimation path when available. Default: enabled."
        ),
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print periodic progress updates with immediate flushing.",
    )
    parser.add_argument(
        "--progress-every-nfev",
        type=int,
        default=200,
        help="Print one progress line every N objective evaluations per fit.",
    )
    parser.add_argument(
        "--simulate-demo",
        action="store_true",
        help="Use synthetic AFNS-like data instead of reading CSV.",
    )
    warm_start_group = parser.add_mutually_exclusive_group()
    warm_start_group.add_argument(
        "--warm-start-from-json",
        type=str,
        default=None,
        help=(
            "Path to a parameter JSON file from a previous run "
            "(estimated_parameters.json or all_specification_parameters.json)."
        ),
    )
    warm_start_group.add_argument(
        "--warm-start-from-output-dir",
        type=str,
        default=None,
        help=(
            "Path to a previous output directory containing estimated parameter JSON "
            "to use as a disk-based warm start."
        ),
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--independent-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "After optional sanity run, estimate only Independent-Factor AFNS "
            "and skip full multi-model workflow."
        ),
    )
    mode_group.add_argument(
        "--unconstrained-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "After optional sanity run, estimate only Unconstrained AFNS "
            "and skip full multi-model workflow."
        ),
    )
    mode_group.add_argument(
        "--preferred-search-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "After optional sanity run, run only the all-candidate preferred-model "
            "search within diagonal-Sigma AFNS family and save preferred-search outputs."
        ),
    )
    parser.add_argument(
        "--demo-T",
        type=int,
        default=180,
        help="Length of synthetic sample when --simulate-demo is used.",
    )
    args = parser.parse_args()

    warm_start_path = _resolve_warm_start_path(
        warm_start_from_json=args.warm_start_from_json,
        warm_start_from_output_dir=args.warm_start_from_output_dir,
    )
    warm_start_requested = warm_start_path is not None
    effective_sanity_run = bool(args.sanity_run)
    if warm_start_requested and effective_sanity_run:
        print(
            "[AFNS] Disk-based warm start requested; skipping sanity run and ignoring sanity_fit.",
            flush=True,
        )
        effective_sanity_run = False

    maturities = _parse_maturity_list(args.maturity_cols)
    tau = np.array(maturities, dtype=float) if maturities is not None else None

    if args.simulate_demo:
        if tau is None:
            tau = np.array([3, 6, 12, 24, 36, 60, 84, 120], dtype=float)
        yields_df = simulate_afns_yields(T=args.demo_T, taus=tau, delta=args.delta)
        print(f"[AFNS] Simulated demo data with shape={yields_df.shape}", flush=True)
    else:
        if args.input_csv is None:
            raise ValueError("Provide --input-csv or use --simulate-demo.")
        yields_df = load_yield_data_from_csv(
            csv_path=args.input_csv,
            maturity_cols=maturities,
            date_col=args.date_col,
        )
        if tau is None:
            tau = np.array([float(c) for c in yields_df.columns], dtype=float)
        maturity_msg = ",".join(f"{float(t):g}" for t in tau)
        print(
            (
                f"[AFNS] Loaded data with shape={yields_df.shape} from {args.input_csv}; "
                f"maturities(months)=[{maturity_msg}]"
            ),
            flush=True,
        )

    sanity_fit = None
    if effective_sanity_run:
        sanity_maxiter = max(10, min(int(args.sanity_maxiter), int(args.maxiter)))
        sanity_options = {
            "maxiter": sanity_maxiter,
            "ftol": args.ftol,
            "gtol": args.gtol,
            "n_starts": 1,
            "start_scale": min(args.start_scale, 0.02),
        }
        print(
            (
                "[AFNS] Starting fast sanity run "
                "(Independent-Factor AFNS only, preferred-search disabled)."
            ),
            flush=True,
        )
        sanity_fit = estimate_afns_model(
            yields=yields_df.to_numpy(dtype=float),
            taus=tau,
            delta=args.delta,
            spec=default_independent_factor_spec(),
            optimizer_options=sanity_options,
            progress=args.progress,
            progress_label="Sanity Independent-Factor AFNS",
            progress_every_nfev=args.progress_every_nfev,
        )
        print(
            (
                "[AFNS] Sanity run complete: "
                f"converged={sanity_fit.success}, "
                f"loglik={sanity_fit.loglik:.6f}, "
                f"AIC={sanity_fit.aic:.6f}, BIC={sanity_fit.bic:.6f}, "
                f"optimizer_nfev={sanity_fit.optimizer_nfev}"
            ),
            flush=True,
        )

    output_path = Path(args.output_dir)

    if args.independent_only:
        print("[AFNS] Starting Independent-Factor AFNS estimation only.", flush=True)
        independent_spec = default_independent_factor_spec()
        if warm_start_requested:
            independent_x0, warm_start_label = _warm_start_x0_from_disk(
                json_path=warm_start_path,
                spec=independent_spec,
                n_maturities=int(tau.shape[0]),
                preferred_labels=["Independent-Factor AFNS"],
            )
            if independent_x0 is not None:
                print(
                    (
                        "[AFNS] Using disk-based warm start for Independent-Factor AFNS from: "
                        f"{warm_start_label}"
                    ),
                    flush=True,
                )
        else:
            independent_x0 = _maybe_build_sanity_warm_start(
                sanity_fit=sanity_fit,
                spec=independent_spec,
                n_maturities=int(tau.shape[0]),
                enabled=bool(args.reuse_sanity_fit),
            )
            if independent_x0 is not None:
                print(
                    "[AFNS] Reusing sanity fit as warm start for final Independent-Factor AFNS estimation.",
                    flush=True,
                )
        fit = estimate_afns_model(
            yields=yields_df.to_numpy(dtype=float),
            taus=tau,
            delta=args.delta,
            spec=independent_spec,
            x0=independent_x0,
            optimizer_options={
                "maxiter": args.maxiter,
                "ftol": args.ftol,
                "gtol": args.gtol,
                "n_starts": args.n_starts,
                "start_scale": args.start_scale,
            },
            progress=args.progress,
            progress_label="Independent-Factor AFNS",
            progress_every_nfev=args.progress_every_nfev,
        )
        print(
            (
                "[AFNS] Independent-only run complete: "
                f"converged={fit.success}, "
                f"loglik={fit.loglik:.6f}, "
                f"AIC={fit.aic:.6f}, BIC={fit.bic:.6f}, "
                f"optimizer_nfev={fit.optimizer_nfev}"
            ),
            flush=True,
        )
        _save_json_summary(
            output_path=output_path,
            filename="independent_only_summary.json",
            payload=_fit_summary_payload(fit),
        )
        save_single_fit_outputs(
            fit=fit,
            yields_df=yields_df,
            output_dir=output_path,
        )
        print(f"[AFNS] Saved independent-only summary to: {output_path}", flush=True)
        return

    if args.unconstrained_only:
        print("[AFNS] Starting Unconstrained AFNS estimation only.", flush=True)
        unconstrained_spec = default_unconstrained_spec()
        if warm_start_requested:
            warm_start_x0, warm_start_label = _warm_start_x0_from_disk(
                json_path=warm_start_path,
                spec=unconstrained_spec,
                n_maturities=int(tau.shape[0]),
                preferred_labels=["Independent-Factor AFNS"],
            )
            if warm_start_x0 is not None:
                print(
                    (
                        "[AFNS] Using disk-based warm start for Unconstrained AFNS from: "
                        f"{warm_start_label}"
                    ),
                    flush=True,
                )
        else:
            warm_start_x0 = _maybe_build_sanity_warm_start(
                sanity_fit=sanity_fit,
                spec=unconstrained_spec,
                n_maturities=int(tau.shape[0]),
                enabled=bool(args.reuse_sanity_fit),
            )
            if warm_start_x0 is not None:
                print(
                    "[AFNS] Reusing sanity fit as warm start for Unconstrained AFNS estimation.",
                    flush=True,
                )
        fit = estimate_afns_model(
            yields=yields_df.to_numpy(dtype=float),
            taus=tau,
            delta=args.delta,
            spec=unconstrained_spec,
            x0=warm_start_x0,
            optimizer_options={
                "maxiter": args.maxiter,
                "ftol": args.ftol,
                "gtol": args.gtol,
                "n_starts": args.n_starts,
                "start_scale": args.start_scale,
            },
            progress=args.progress,
            progress_label="Unconstrained AFNS",
            progress_every_nfev=args.progress_every_nfev,
        )
        print(
            (
                "[AFNS] Unconstrained-only run complete: "
                f"converged={fit.success}, "
                f"loglik={fit.loglik:.6f}, "
                f"AIC={fit.aic:.6f}, BIC={fit.bic:.6f}, "
                f"optimizer_nfev={fit.optimizer_nfev}"
            ),
            flush=True,
        )
        _save_json_summary(
            output_path=output_path,
            filename="unconstrained_only_summary.json",
            payload=_fit_summary_payload(fit),
        )
        save_single_fit_outputs(
            fit=fit,
            yields_df=yields_df,
            output_dir=output_path,
        )
        print(f"[AFNS] Saved unconstrained-only summary to: {output_path}", flush=True)
        return

    if args.preferred_search_only:
        print("[AFNS] Starting preferred-search-only estimation.", flush=True)
        preferred_initial_x0, warm_start_label = _warm_start_x0_from_disk(
            json_path=warm_start_path,
            spec=default_unconstrained_spec().copy_with(
                name="PreferredSearch_ST_step0_KPfree[11,12,13,21,22,23,31,32,33]",
                sigma_type="diag",
            ),
            n_maturities=int(tau.shape[0]),
            preferred_labels=["Unconstrained AFNS"],
        )
        if preferred_initial_x0 is not None:
            print(
                (
                    "[AFNS] Using disk-based warm start for Preferred search from: "
                    f"{warm_start_label}"
                ),
                flush=True,
            )
        all_fits, preferred_fit, search_df = preferred_model_stepwise_search(
            yields=yields_df.to_numpy(dtype=float),
            taus=tau,
            delta=args.delta,
            tstat_threshold=args.preferred_tstat_threshold,
            lr_alpha=args.preferred_lr_alpha,
            initial_x0=preferred_initial_x0,
            optimizer_options={
                "maxiter": args.maxiter,
                "ftol": args.ftol,
                "gtol": args.gtol,
                "n_starts": args.n_starts,
                "start_scale": args.start_scale,
            },
            progress=args.progress,
            progress_every_nfev=args.progress_every_nfev,
        )
        print(
            (
                "[AFNS] Preferred-search-only run complete: "
                f"preferred_converged={preferred_fit.success}, "
                f"preferred_loglik={preferred_fit.loglik:.6f}, "
                f"AIC={preferred_fit.aic:.6f}, BIC={preferred_fit.bic:.6f}, "
                f"optimizer_nfev={preferred_fit.optimizer_nfev}"
            ),
            flush=True,
        )
        output_path.mkdir(parents=True, exist_ok=True)
        _save_json_summary(
            output_path=output_path,
            filename="preferred_search_preferred_summary.json",
            payload=_fit_summary_payload(preferred_fit),
        )
        save_single_fit_outputs(
            fit=preferred_fit,
            yields_df=yields_df,
            output_dir=output_path,
        )
        search_df.to_csv(output_path / "preferred_search_steps.csv", index=False)
        model_selection_table(all_fits).to_csv(
            output_path / "preferred_search_model_selection.csv",
            index=False,
        )
        bridge_fit = all_fits[-2] if len(all_fits) >= 2 else None
        if _save_preferred_search_bridge_fit(
            previous_fit=bridge_fit,
            preferred_fit=preferred_fit,
            yields_df=yields_df,
            output_path=output_path,
        ):
            print(
                "[AFNS] Saved stationary pre-unit-root preferred-search fit because its AIC/BIC are lower than the final preferred fit.",
                flush=True,
            )
        print("[AFNS] Preferred-search steps:", flush=True)
        if search_df.empty:
            print("[AFNS] (No restriction steps were needed.)", flush=True)
        else:
            print(search_df.to_string(index=False), flush=True)
        print(f"[AFNS] Saved preferred-search outputs to: {output_path}", flush=True)
        return

    print("[AFNS] Starting full workflow estimation.", flush=True)
    if warm_start_requested:
        independent_initial_fit, warm_start_label = _warm_start_fit_from_disk(
            json_path=warm_start_path,
            yields_df=yields_df,
            taus=tau,
            preferred_labels=["Independent-Factor AFNS"],
        )
        if independent_initial_fit is not None:
            print(
                (
                    "[AFNS] Using disk-based warm start for the full workflow's "
                    f"Independent-Factor AFNS fit from: {warm_start_label}"
                ),
                flush=True,
            )
    else:
        independent_initial_fit = sanity_fit if args.reuse_sanity_fit else None
        if independent_initial_fit is not None:
            print(
                "[AFNS] Reusing sanity fit as warm start for the full workflow's final Independent-Factor AFNS fit.",
                flush=True,
            )
    output = run_afns_workflow(
        yields=yields_df,
        taus=tau,
        delta=args.delta,
        output_dir=args.output_dir,
        preferred_search=args.preferred_search,
        search_criterion=args.search_criterion,
        preferred_tstat_threshold=args.preferred_tstat_threshold,
        preferred_lr_alpha=args.preferred_lr_alpha,
        optimizer_options={
            "maxiter": args.maxiter,
            "ftol": args.ftol,
            "gtol": args.gtol,
            "n_starts": args.n_starts,
            "start_scale": args.start_scale,
        },
        independent_initial_fit=independent_initial_fit,
        progress=args.progress,
        progress_every_nfev=args.progress_every_nfev,
    )
    _save_full_workflow_subfolders(
        output=output,
        yields_df=yields_df,
        output_dir=args.output_dir,
    )

    print("[AFNS] Estimation completed.", flush=True)
    print("[AFNS] Model selection table:", flush=True)
    print(output.model_selection_results.head(20).to_string(index=False))
    print(
        "[AFNS] Use model_selection_results.csv (AIC/BIC) to choose your preferred specification.",
        flush=True,
    )
    print("[AFNS] LR comparisons:", flush=True)
    print(output.lr_test_results.to_string(index=False))
    if not output.preferred_search_results.empty:
        print(
            "[AFNS] Preferred stepwise search (all-candidate loglik path + LR diagnostics) summary:",
            flush=True,
        )
        print(output.preferred_search_results.to_string(index=False))
    print("[AFNS] Forecast summary:", flush=True)
    print(output.forecast_error_summary.to_string(index=False))
    print(
        "[AFNS] Sequential-style subfolders saved under: "
        f"{Path(args.output_dir)}"
        "/{independent_only,unconstrained_only,preferred_search_only}",
        flush=True,
    )
    print(f"[AFNS] Saved outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
