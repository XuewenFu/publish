# AFNS Estimation Code Guide

This guide documents the implementation in `codes/afns_estimation.py` and `codes/run_afns_estimation.py`.

The guide describes the estimation workflow, but the underlying yield data used in the project are not included in the public repository. Any example paths below should therefore be interpreted as local private paths supplied by the user.

## 1. What the code implements

The code estimates a three-factor AFNS term-structure model:

- latent state: `X_t = [L_t, S_t, C_t]'`
- short rate: `r_t = L_t + S_t`
- measurement equation:
  - `y_t = a + B X_t + e_t`
  - `B` is Nelson-Siegel loadings pinned by `lambda`
  - `a` is the AFNS yield-adjustment intercept (closed form from memo)
  - `H` is diagonal
- state equation:
  - continuous time: `dX_t = K^P(theta^P - X_t)dt + Sigma dW_t`
  - exact discrete map:
    - `Phi = exp(-K^P * Delta)`
    - `c = (I - Phi) theta^P`
    - `Q` from Van Loan block exponential

## 2. Model specifications covered

The module supports all three memo specifications with switchable restrictions:

- `Independent-Factor AFNS`
  - diagonal `K^P`
  - diagonal `Sigma`
- `Unconstrained AFNS`
  - full `K^P`
  - lower-triangular `Sigma`
- `Preferred AFNS`
  - selected sparse `K^P`
  - diagonal `Sigma`
  - level unit-root option (`K[1,1] = 0` and `theta_1^P = 0`)

The preferred specification can be obtained in two ways:

1. stepwise memo-style general-to-specific reduction over `K^P` inside diagonal-`Sigma` AFNS (default), then impose unit root
2. fixed US-style preferred pattern (`default_preferred_us_pattern_spec`)

Preferred-search rule now follows the memo ideal:

1. start with unrestricted `K^P` (diagonal-`Sigma`)
2. compute `K^P` t-stats from inverse-Hessian standard errors
3. drop the least significant **non-diagonal** `K^P` term
4. re-estimate and run LR test versus the previous model (one more free parameter)
5. continue until `K^P` becomes diagonal (LR p-values are still reported each step)

All intermediate specifications are saved with log likelihood, AIC, and BIC so you can choose the final preferred model manually.

## 3. Estimation details

The optimizer works on transformed parameters:

- `log(lambda)`
- free entries of `K^P` (unconstrained)
- free entries of `theta^P`
- volatility terms:
  - diagonal `Sigma`: log std devs
  - lower-triangular `Sigma`: log diagonals + free strict lower entries
- diagonal measurement-error log std devs for `H`

Likelihood evaluation path:

1. unpack transformed parameters
2. build `B` and AFNS intercept `a`
3. map to `Phi`, `c`, `Q`
4. initialize state moments:
   - stationary case: unconditional moments
   - unit-root case: Duffee-style first-cross-section initialization
5. run Kalman filter
6. sum Gaussian prediction-error likelihood
7. minimize negative log likelihood with L-BFGS-B
8. run RTS smoother after estimation

Numerical stability safeguards:

- Van Loan covariance mapping (no coarse-grid numerical integration)
- SPD check of innovation covariance via Cholesky
- Joseph form covariance update
- penalty return when invalid parameter draws imply unstable covariance objects
- optional multi-start optimization (`n_starts`) with best log likelihood retained

Optimization stopping is defined in the code as follows:

- each optimizer call uses `scipy.optimize.minimize(..., method="L-BFGS-B")`
- default optimizer options inside `estimate_afns_model(...)` are:
  - `maxiter = 3000`
  - `maxfun = 150000`
  - `maxls = 50`
  - `ftol = 1e-14`
  - `gtol = 1e-8`
- the L-BFGS-B call is wrapped by `_run_lbfgsb_with_continuation(...)`
- continuation defaults:
  - `continue_on_success = True`
  - `continuation_cycles = 6`
  - `continuation_improvement_tol = 1e-9`
  - `continuation_ftol_scale = 0.1`
  - `continuation_gtol_scale = 0.1`
- after each successful cycle, the code restarts L-BFGS-B from its own solution with tighter tolerances while budget remains
- the continuation loop stops when any one of these occurs:
  - the optimizer reports failure
  - the cycle uses zero iterations (`nit <= 0`)
  - cumulative iterations reach `maxiter`
  - cumulative function evaluations reach `maxfun`
  - relative objective improvement versus the previous cycle is at most `1e-9`

Invalid parameter draws or Kalman-filter failures do not trigger optimizer
termination by themselves; they return the penalty objective value `1e12`, which
the optimizer then tries to move away from.

## 4. Decomposition and forecasting outputs

The module computes:

- fitted yields: `y_fit(m) = a(m) + b(m)'X_t`
- expected-rate component from compounded expected `3-month` yields:
  - map one 3-month horizon to `round(3/delta)` observation steps
  - with `delta = 1/21`, this is `63` trading days
  - compound expected 3M gross returns over the maturity horizon
- term premium: `TP_t(m) = y_fit_t(m) - expected_rate_component_t(m)`

Saved decomposition series are built for:

- `60-month`, `120-month`, `180-month`, and `240-month` maturities
- both `filtered` and `smoothed` states

Forecast output table is built for:

- target maturity: `3-month`
- horizons: `12-month ahead` and `24-month ahead`
- saved panel includes forecast origin date, target date, realization date, realized yield, forecast, and error
- horizon fields are saved as `forecast_horizon_months` and `forecast_horizon_steps`
- summary table includes mean forecast error and RMSE

## 5. Required files produced by workflow

Calling `run_afns_workflow(..., output_dir=...)` writes:

- `model_selection_results.csv`
- `preferred_search_results.csv`
  - one row per dropped `K^P` term with: dropped term, its t-stat, unrestricted/restricted log likelihoods, LR statistic (df=1), LR p-value, and keep/drop decision
- `lr_test_results.csv`
- `forecast_error_results.csv`
- `forecast_error_summary.csv`
- `decomposition_results.csv`
- `estimated_parameters.json`
- `all_specification_parameters.json`
- `state_outputs.npz`

Single-model runs from `run_afns_estimation.py` now also save the core reusable
artifacts for that one fitted specification:

- `model_selection_results.csv` (one-row table)
- `forecast_error_results.csv`
- `forecast_error_summary.csv`
- `decomposition_results.csv`
- `estimated_parameters.json`
- `all_specification_parameters.json`
- `state_outputs.npz`

Saved parameter JSON now includes enough information to rebuild the Kalman
filter/smoother later via `fit_from_serialized_params(...)` without re-estimating
the model.

## 6. How to run

### Synthetic smoke test

```bash
python3 codes/run_afns_estimation.py --simulate-demo --output-dir results/output_demo
```

### Real data run (matches current code defaults)

```bash
python3 codes/run_afns_estimation.py \
  --input-csv /path/to/your/private/yield_panel.csv \
  --date-col date \
  --maturity-cols auto \
  --delta 0.0476190476 \
  --preferred-tstat-threshold 1.96 \
  --preferred-lr-alpha 0.05 \
  --output-dir results/output_real
```

Current runner defaults for real-data estimation are:

- `maxiter = 3000`
- `n-starts = 3`
- `ftol = 1e-14`
- `gtol = 1e-8`
- `sanity-maxiter = 120`

If you want a more expensive multi-start run, increase `--n-starts` beyond `3`.

## 7. Data conventions expected

- Yields should be in decimal units (`0.03` for 3%)
- Maturity columns are in months
- `delta` must use the same unit (months)
  - monthly data: `delta = 1`
  - daily data with 21 trading days/month: `delta = 1/21`

## 8. Recommended next step once your data arrives

1. run the synthetic smoke test once to validate environment
2. run real-data estimation
3. inspect `model_selection_results.csv` and `lr_test_results.csv` to finalize preferred model
4. inspect `decomposition_results.csv` for `60M` and `120M` term-premium series
