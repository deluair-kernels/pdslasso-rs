# pdslasso-rs

Sparse high-dimensional regularized inference and cross-fitted Double/Debiased Machine Learning engine in Pure Base Rust (`std`-only, `#![forbid(unsafe_code)]`, zero external runtime dependencies).

## Implemented Estimators

1. **Penalized Regression & Screening (`lasso2`, `pdslasso_core::lasso`):**
   - Coordinate-descent Elastic Net ($\alpha \in [0, 1]$), Lasso ($\alpha = 1$), Ridge ($\alpha = 0$ with Cholesky & $p > n$ Woodbury dual), Adaptive Lasso ($|\hat{\beta}_j^{(0)}|^{-\gamma}$), and Belloni–Chernozhukov–Wang (2011) pivotal Square-Root Lasso with exact closed-form coordinate updates.
   - Sequential strong screening (Tibshirani et al. 2012) + Gap-Safe Fenchel duality screening (Fercoq–Gramfort–Salmon 2015), full KKT stationarity certification, AIC/BIC/EBIC/AICc & $K$-fold CV (`lambda.min`, `lambda.1se`), and Post-Lasso OLS.

2. **Rigorous Plugin Lasso (`rlasso`, `pdslasso_core::rlasso`):**
   - Belloni–Chernozhukov–Hansen (2012, 2014) iterative plugin penalty with homoskedastic, heteroskedastic, and cluster-robust score loadings.
   - Both X-independent asymptotic quantile $\Phi^{-1}(1 - \gamma / (2p))$ and X-dependent Chernozhukov–Chetverikov–Kato (CCK) Gaussian multiplier bootstrap (including cluster-level multipliers).

3. **Post-Double-Selection & Partialling-Out (`pdslasso`, `dsregress`, `poregress`, `xporegress`, `dslogit`, `dspois`, `pdslasso_core::pds`):**
   - Single & multiple endogenous treatments, unpenalized always-included controls, symmetric Halperin–Kaczmarz multi-way HDFE absorption, and Homoskedastic / HC0 / HC1 / HC2 / HC3 / Cluster VCEs.
   - `dslogit` & `dspois` (Belloni–Chernozhukov–Wei 2016): L1-penalized proximal-Newton GLM with BCH plugin scores + GLM-weighted treatment `rlasso`, supporting both Post-Double-Selection GLM refits and cross-fitted Neyman-orthogonal scores.

4. **High-Dimensional Instrumental Variables (`ivlasso`, `poivregress`, `xpoivregress`, `pdslasso_core::ivlasso`):**
   - Belloni–Chen–Chernozhukov–Hansen (2012) sparse optimal-instrument selection ($p_x \gg n$, $p_z \gg n$), cross-fitted partialling-out IV, first-stage effective $F$-statistics, weak-IV-robust CHS (2015) sup-score test (asymptotic + CCK multiplier bootstrap), and Anderson–Rubin test & exact quadratic 95% confidence interval.

5. **Multi-Learner Cross-Fitted DML Stacking (`ddml`, `pdslasso_core::ddml`):**
   - Ahrens–Hansen–Schaffer–Wiemann (2024) PLR, Interactive Regression (ATE & ATET), PLIV, and Interactive IV (LATE).
   - Multi-learner cross-fitting (`std::thread::scope` across folds) over OLS, Ridge (GCV/CV), CV-Lasso, CV-ElasticNet, Rigorous `rlasso`, Random Forest, and Gradient-Boosted Trees, combined via Lawson–Hanson NNLS / simplex stacking weights and Chernozhukov et al. (2018) median-across-splits aggregation.

## CLI Usage

```bash
cargo build --release
./target/release/pdslasso rlasso --input data.json --pretty
./target/release/pdslasso dsregress --input data.csv --y y --d d --x x1,x2,x3,x4 --vce hc1 --pretty
./target/release/pdslasso dslogit --input data.json --pretty
./target/release/pdslasso dspois --input data.json --pretty
./target/release/pdslasso ivlasso --input data.json --pretty
./target/release/pdslasso ddml --input data.json --folds 5 --splits 3 --pretty
```

## Verified Benchmarks & Numerical Parity

Receipt: [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-31T01:51:32Z` on Apple M5 across the full 8-model suite: `n=2000, p=300` Lasso/ElasticNet/`rlasso`, `n=1500, p=200` `dsregress`, `n=1200, p=80` `dslogit`/`dspois`, `n=1500, p_x=100, p_z=60` `ivlasso`+CHS, `n=1500, p=20` 5-fold multi-learner NNLS `ddml` PLR):

| Engine | Threading | Median Time | Peak RSS | Speedup vs Python |
|---|---|---:|---:|---:|
| **Rust (`pdslasso`, release)** | **Multi-thread (`std::thread::scope`, 10 cores)** | **1061.5 ms** | **162.172 MiB** | **3.09x** |
| **Rust (`pdslasso`, release)** | **Single-thread (`--threads 1`)** | **1245.88 ms** | **128.031 MiB** | **2.63x** |
| Python (`scikit-learn` + `SciPy` + `NumPy`) | Single-process (`n_jobs=1`) | 3280.443 ms | 460.5 MiB | 1.00x |

Dedicated `ddml` cross-fitted multi-learner stacking (`n=1500, p=20`, 5 folds, 5 learners + NNLS simplex):
- Single-thread (`--threads 1`): `1273.99 ms`
- Multi-thread (`std::thread::scope`, 10 threads): `149.188 ms` (`8.54x` scaling speedup; deterministic parity `max_abs_diff = 0.0`)

Parity & stationarity verification (`17` cross-engine checks against `scikit-learn`, `SciPy`, and `R stats + sandwich`):
- `max_abs_diff = 1.724e-08` (`max_rel_diff = 4.441e-04`), `max_kkt_violation = 4.413e-15`, `r_verified = true`.
- Sparse causal recovery on benchmark DGP: `dsregress = 1.761153` (true `1.75`), `ivlasso = 1.622776` (true `1.60`), `ddml = 2.050446` (true `2.00`).

## Local Verification

```bash
./scripts/verify.sh
```
