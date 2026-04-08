# China Term Premium Estimation with AFNS

This repository packages two pieces of work:

1. a reusable affine arbitrage-free Nelson-Siegel (AFNS) estimation toolkit for daily yield-curve data
2. canonical AFNS-based term-premium estimates for:
   - China's government bond curve at 10-year and 20-year maturities
   - China's offshore government bond curve at 10-year maturity

## Repository Layout

- `codes/`: AFNS estimation code
- `docs/`: AFNS estimation code guide plus the empirical writeup and figures for the China government bond yields (CGB) and Offshore CGB application
- `results/CGB/`: canonical CGB preferred-model parameter and state outputs
- `results/Offshore CGB/`: canonical Offshore CGB preferred-model parameter and state outputs
- `results/Term Premium Series/`: two Excel files for the main published term-premium series

## Main Files for Researchers

If you only want the final series, start here:

- `results/Term Premium Series/CGB_term_premium_10y_20y_filtered.xlsx`
- `results/Term Premium Series/Offshore_CGB_term_premium_10y_filtered.xlsx`

If you want the canonical fitted-model objects, use:

- `results/CGB/estimated_parameters.json`
- `results/CGB/state_outputs.npz`
- `results/Offshore CGB/estimated_parameters.json`
- `results/Offshore CGB/state_outputs.npz`

If you want the documentation, read:

- `docs/afns_estimation_code_guide.md`
- `docs/afns_application_china_government_bond_yields.pdf`
- `docs/afns_application_china_government_bond_yields.tex`

## Data Availability

The underlying yield data used for estimation cannot be shared publicly, so this repository does not include a `data/` folder.

The public materials in this repository therefore consist of:

- code for the AFNS estimation workflow
- documentation explaining the methodology
- derived result files, including estimated parameters, state outputs, and the main published term-premium series

To run the estimation yourself, you would need to supply your own local input data files and point the scripts to those paths.

Core Python dependencies are `numpy`, `pandas`, and `scipy`.
