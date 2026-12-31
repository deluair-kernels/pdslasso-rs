//! Penalized linear regression (`lasso2` suite): Lasso, Elastic Net, Ridge,
//! Adaptive Lasso, and Belloni-Chernozhukov-Wang (2011) Square-Root Lasso with
//! sequential strong + Gap-Safe screening rules, KKT verification, IC/CV selection,
//! and Post-Lasso OLS.

use crate::error::{PdslassoError, Result};
use crate::linalg::{
    dot, norm2_sq, ols_fit, partial_out_controls, ridge_closed_form, validate_xy, weighted_dot,
    weighted_mean_sd, SplitMix64,
};

/// Penalty family for `lasso2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LassoMethod {
    /// Elastic Net with mixing parameter `alpha in [0, 1]` (`1.0` = Lasso, `0.0` = Ridge).
    ElasticNet {
        /// L1 ratio `alpha in [0.0, 1.0]`.
        alpha: f64,
    },
    /// Belloni-Chernozhukov-Wang (2011) pivotal Square-Root Lasso.
    SqrtLasso,
    /// Zou (2006) Adaptive Lasso (`psi_j = |beta_init_j|^{-gamma}`).
    AdaptiveLasso {
        /// Exponent `gamma > 0` (typically `1.0`).
        gamma: f64,
    },
}

impl Default for LassoMethod {
    fn default() -> Self {
        Self::ElasticNet { alpha: 1.0 }
    }
}

/// Information criterion for regularization path selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionCriterion {
    /// Akaike Information Criterion.
    Aic,
    /// Bayesian Information Criterion.
    Bic,
    /// Extended BIC (Chen & Chen 2008) for `p >> n`.
    Ebic,
    /// Corrected AIC.
    Aicc,
}

/// Configuration for single-lambda or path Lasso estimation.
#[derive(Debug, Clone)]
pub struct LassoConfig {
    /// Penalty method (`ElasticNet`, `SqrtLasso`, or `AdaptiveLasso`).
    pub method: LassoMethod,
    /// Whether to include an unpenalized intercept.
    pub intercept: bool,
    /// Whether to standardize predictors to unit weighted population SD before solving.
    pub standardize: bool,
    /// Coordinate descent convergence tolerance on max parameter change / KKT violation.
    pub tol: f64,
    /// Maximum coordinate descent passes per lambda.
    pub max_iter: usize,
    /// Whether to enable Gap-Safe + Strong sequential screening rules.
    pub use_screening: bool,
    /// Optional column-specific penalty loadings `psi_j > 0` (length `p`).
    pub penalty_loadings: Option<Vec<f64>>,
    /// Whether to also compute Post-Lasso OLS refit on the selected active set.
    pub post_ols: bool,
}

impl Default for LassoConfig {
    fn default() -> Self {
        Self {
            method: LassoMethod::ElasticNet { alpha: 1.0 },
            intercept: true,
            standardize: true,
            tol: 1e-10,
            max_iter: 10_000,
            use_screening: true,
            penalty_loadings: None,
            post_ols: false,
        }
    }
}

/// Result of fitting a penalized linear model at a single regularization parameter `lambda`.
#[derive(Debug, Clone)]
pub struct LassoFit {
    /// Regularization parameter `lambda` (on original objective scale).
    pub lambda: f64,
    /// Fitted intercept (in original `y`/`X` scale).
    pub intercept: f64,
    /// Fitted penalized coefficients (length `p`, in original `X` scale).
    pub coef: Vec<f64>,
    /// Post-Lasso OLS coefficients (length `p`, zero outside active set) if requested.
    pub post_coef: Option<Vec<f64>>,
    /// Post-Lasso OLS intercept if requested.
    pub post_intercept: Option<f64>,
    /// Selected nonzero column indices (`0..p`).
    pub active_set: Vec<usize>,
    /// Residuals `y - intercept - X beta` from penalized fit.
    pub residuals: Vec<f64>,
    /// Residuals from Post-Lasso OLS fit if requested.
    pub post_residuals: Option<Vec<f64>>,
    /// Mean squared error `(1/W) sum w_i r_i^2`.
    pub mse: f64,
    /// Maximum KKT stationarity violation across all `p` coordinates.
    pub kkt_violation: f64,
    /// Number of coordinate descent passes executed.
    pub iterations: usize,
    /// Number of variables pruned by Gap-Safe / Strong screening.
    pub screened_out: usize,
}

/// Result of fitting a regularization path across multiple `lambda` values.
#[derive(Debug, Clone)]
pub struct LassoPathResult {
    /// Descending `lambda` grid.
    pub lambdas: Vec<f64>,
    /// Fits at each `lambda` in `lambdas`.
    pub fits: Vec<LassoFit>,
}

/// Result of K-fold cross-validated Lasso / Elastic Net / Adaptive / Sqrt-Lasso.
#[derive(Debug, Clone)]
pub struct CvLassoResult {
    /// Candidate `lambda` grid (descending).
    pub lambdas: Vec<f64>,
    /// Mean out-of-fold MSE per `lambda`.
    pub cv_mse: Vec<f64>,
    /// Standard error of out-of-fold MSE across folds per `lambda`.
    pub cv_se: Vec<f64>,
    /// Index of `lambda.min` (minimum CV MSE).
    pub idx_min: usize,
    /// Index of `lambda.1se` (largest `lambda` within 1 SE of `lambda.min`).
    pub idx_1se: usize,
    /// Full-sample fit at `lambda.min`.
    pub fit_min: LassoFit,
    /// Full-sample fit at `lambda.1se`.
    pub fit_1se: LassoFit,
}

/// Preprocessed weighted & centered/standardized design representation.
pub(crate) struct PreparedDesign {
    n: usize,
    p: usize,
    w_sum: f64,
    /// Working centered (and scaled if `standardize`) response `yw = sqrt_w * (y - y_mean)`.
    pub(crate) yw: Vec<f64>,
    /// Working columns `xw[j] = sqrt_w * (x_j - x_mean_j) / x_scale_j`.
    pub(crate) xw: Vec<Vec<f64>>,
    /// Column norms `||xw[j]||_2^2 / w_sum`.
    col_gram: Vec<f64>,
    /// `||xw[j]||_2 / sqrt(w_sum)`.
    col_norm: Vec<f64>,
    y_mean: f64,
    x_means: Vec<f64>,
    x_scales: Vec<f64>,
    loadings: Vec<f64>,
}

impl PreparedDesign {
    pub(crate) fn build(
        x_cols: &[Vec<f64>],
        y: &[f64],
        weights: Option<&[f64]>,
        config: &LassoConfig,
        adaptive_weights: Option<&[f64]>,
    ) -> Result<Self> {
        let (n, p) = validate_xy(y, x_cols)?;
        let (w_vec, sqrt_w, w_sum): (Option<Vec<f64>>, Vec<f64>, f64) = match weights {
            Some(w) => {
                if w.len() != n {
                    return Err(PdslassoError::DimensionMismatch {
                        expected: n,
                        got: w.len(),
                        context: "Lasso weights".to_string(),
                    });
                }
                let mut sw = Vec::with_capacity(n);
                let mut ws = 0.0;
                for (i, &wi) in w.iter().enumerate() {
                    if !wi.is_finite() || wi < 0.0 {
                        return Err(PdslassoError::InvalidInput(format!(
                            "weight[{i}]={wi} must be >= 0"
                        )));
                    }
                    sw.push(wi.sqrt());
                    ws += wi;
                }
                if ws <= 0.0 {
                    return Err(PdslassoError::InvalidInput(
                        "sum of observation weights must be > 0".to_string(),
                    ));
                }
                (Some(w.to_vec()), sw, ws)
            }
            None => (None, vec![1.0; n], n as f64),
        };

        let y_mean = if config.intercept {
            weighted_mean_sd(y, w_vec.as_deref()).0
        } else {
            0.0
        };
        let yw: Vec<f64> = y
            .iter()
            .zip(sqrt_w.iter())
            .map(|(&yi, &sw)| sw * (yi - y_mean))
            .collect();

        let mut loadings = match &config.penalty_loadings {
            Some(psi) => {
                if psi.len() != p {
                    return Err(PdslassoError::DimensionMismatch {
                        expected: p,
                        got: psi.len(),
                        context: "penalty_loadings".to_string(),
                    });
                }
                for (j, &v) in psi.iter().enumerate() {
                    if !v.is_finite() || v <= 0.0 {
                        return Err(PdslassoError::InvalidInput(format!(
                            "penalty_loadings[{j}]={v} must be > 0"
                        )));
                    }
                }
                psi.clone()
            }
            None => vec![1.0; p],
        };

        if let Some(aw) = adaptive_weights {
            for j in 0..p {
                loadings[j] *= aw[j];
            }
        }

        let mut xw = Vec::with_capacity(p);
        let mut x_means = vec![0.0; p];
        let mut x_scales = vec![1.0; p];
        let mut col_gram = vec![0.0; p];
        let mut col_norm = vec![0.0; p];

        for (j, col) in x_cols.iter().enumerate() {
            let (mean, sd) = weighted_mean_sd(col, w_vec.as_deref());
            let x_mean = if config.intercept { mean } else { 0.0 };
            let x_scale = if config.standardize {
                if sd > 1e-13 {
                    sd
                } else {
                    1.0
                }
            } else {
                1.0
            };
            x_means[j] = x_mean;
            x_scales[j] = x_scale;
            let inv_s = 1.0 / x_scale;
            let wcol: Vec<f64> = col
                .iter()
                .zip(sqrt_w.iter())
                .map(|(&xij, &sw)| sw * (xij - x_mean) * inv_s)
                .collect();
            let g = norm2_sq(&wcol) / w_sum;
            col_gram[j] = g;
            col_norm[j] = g.sqrt();
            xw.push(wcol);
        }

        Ok(Self {
            n,
            p,
            w_sum,
            yw,
            xw,
            col_gram,
            col_norm,
            y_mean,
            x_means,
            x_scales,
            loadings,
        })
    }

    pub(crate) fn set_loadings(&mut self, psi: &[f64]) {
        self.loadings.copy_from_slice(psi);
    }

    pub(crate) fn w_sum(&self) -> f64 {
        self.w_sum
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_warm_lasso(
        &self,
        lambda: f64,
        beta_work: &mut [f64],
        r_work: &mut [f64],
        x_orig: &[Vec<f64>],
        y_orig: &[f64],
        weights: Option<&[f64]>,
        config: &LassoConfig,
    ) -> Result<LassoFit> {
        let (kkt, iters, screened) =
            solve_elastic_net_cd(self, lambda, 1.0, beta_work, r_work, None, config)?;
        self.unscale_fit(
            lambda, beta_work, x_orig, y_orig, weights, kkt, iters, screened, config,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn unscale_fit(
        &self,
        lambda: f64,
        beta_work: &[f64],
        x_orig: &[Vec<f64>],
        y_orig: &[f64],
        weights: Option<&[f64]>,
        kkt_violation: f64,
        iterations: usize,
        screened_out: usize,
        config: &LassoConfig,
    ) -> Result<LassoFit> {
        let mut coef = vec![0.0; self.p];
        let mut active_set = Vec::new();
        let mut b0 = self.y_mean;
        for j in 0..self.p {
            let b = beta_work[j] / self.x_scales[j];
            coef[j] = b;
            if b != 0.0 {
                active_set.push(j);
                if config.intercept {
                    b0 -= self.x_means[j] * b;
                }
            }
        }
        if !config.intercept {
            b0 = 0.0;
        }

        let mut residuals = vec![0.0; self.n];
        for i in 0..self.n {
            residuals[i] = y_orig[i] - b0;
        }
        for &j in &active_set {
            let b = coef[j];
            for i in 0..self.n {
                residuals[i] -= b * x_orig[j][i];
            }
        }
        let mse = match weights {
            Some(w) => weighted_dot(&residuals, &residuals, w) / self.w_sum,
            None => norm2_sq(&residuals) / self.w_sum,
        };

        let (post_coef, post_intercept, post_residuals) = if config.post_ols {
            if active_set.is_empty() {
                let mut pc = vec![0.0; self.p];
                let _ = &mut pc;
                let pi = if config.intercept { self.y_mean } else { 0.0 };
                let pr: Vec<f64> = y_orig.iter().map(|&yi| yi - pi).collect();
                (Some(pc), Some(pi), Some(pr))
            } else {
                let sub_cols: Vec<Vec<f64>> =
                    active_set.iter().map(|&j| x_orig[j].clone()).collect();
                let ols = ols_fit(&sub_cols, y_orig, weights, config.intercept, false)?;
                let mut pc = vec![0.0; self.p];
                for (pos, &j) in active_set.iter().enumerate() {
                    pc[j] = ols.coef[pos];
                }
                (Some(pc), Some(ols.intercept), Some(ols.residuals))
            }
        } else {
            (None, None, None)
        };

        Ok(LassoFit {
            lambda,
            intercept: b0,
            coef,
            post_coef,
            post_intercept,
            active_set,
            residuals,
            post_residuals,
            mse,
            kkt_violation,
            iterations,
            screened_out,
        })
    }
}

#[inline]
fn soft_threshold(z: f64, gamma: f64) -> f64 {
    if z > gamma {
        z - gamma
    } else if z < -gamma {
        z + gamma
    } else {
        0.0
    }
}

/// Computes `lambda_max` (smallest `lambda` yielding an all-zero coefficient vector) for the given design and method.
pub fn compute_lambda_max(
    x_cols: &[Vec<f64>],
    y: &[f64],
    weights: Option<&[f64]>,
    config: &LassoConfig,
) -> Result<f64> {
    let prep = PreparedDesign::build(x_cols, y, weights, config, None)?;
    if prep.p == 0 {
        return Ok(1.0);
    }
    let lmax = match config.method {
        LassoMethod::ElasticNet { alpha } => {
            let a = alpha.max(1e-3);
            let mut max_grad = 0.0f64;
            for j in 0..prep.p {
                if prep.col_gram[j] <= 1e-15 {
                    continue;
                }
                let g = (dot(&prep.xw[j], &prep.yw) / prep.w_sum).abs() / (a * prep.loadings[j]);
                if g > max_grad {
                    max_grad = g;
                }
            }
            max_grad.max(1e-8)
        }
        LassoMethod::SqrtLasso => {
            let sigma0 = (norm2_sq(&prep.yw) / prep.w_sum).sqrt().max(1e-15);
            let mut max_grad = 0.0f64;
            for j in 0..prep.p {
                if prep.col_gram[j] <= 1e-15 {
                    continue;
                }
                let g = ((dot(&prep.xw[j], &prep.yw) / (prep.w_sum * sigma0)).abs()
                    * (prep.n as f64))
                    / prep.loadings[j];
                if g > max_grad {
                    max_grad = g;
                }
            }
            max_grad.max(1e-8)
        }
        LassoMethod::AdaptiveLasso { .. } => {
            let mut max_grad = 0.0f64;
            for j in 0..prep.p {
                if prep.col_gram[j] <= 1e-15 {
                    continue;
                }
                let g = (dot(&prep.xw[j], &prep.yw) / prep.w_sum).abs() / prep.loadings[j];
                if g > max_grad {
                    max_grad = g;
                }
            }
            max_grad.max(1e-8)
        }
    };
    Ok(lmax)
}

/// Fits a single penalized linear model (`ElasticNet`, `SqrtLasso`, or `AdaptiveLasso`) at `lambda`.
pub fn fit_lasso(
    x_cols: &[Vec<f64>],
    y: &[f64],
    lambda: f64,
    weights: Option<&[f64]>,
    config: &LassoConfig,
) -> Result<LassoFit> {
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(PdslassoError::InvalidInput(format!(
            "lambda={lambda} must be finite and >= 0"
        )));
    }
    let (_n, p) = validate_xy(y, x_cols)?;

    match config.method {
        LassoMethod::ElasticNet { alpha } => {
            if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                return Err(PdslassoError::InvalidInput(format!(
                    "ElasticNet alpha={alpha} must lie in [0, 1]"
                )));
            }
            if alpha == 0.0 {
                // Pure Ridge: solve exact closed form (if standardize, scale columns first)
                let prep = PreparedDesign::build(x_cols, y, weights, config, None)?;
                let (_b0, beta_w) = if weights.is_none() {
                    let (_, bw) = ridge_closed_form(&prep.xw, &prep.yw, lambda, false)?;
                    (0.0, bw)
                } else {
                    // Weighted ridge via normal equations / dual
                    solve_weighted_ridge(&prep, lambda)?
                };
                let mut r = prep.yw.clone();
                for (&b, xj) in beta_w.iter().zip(prep.xw.iter()) {
                    if b != 0.0 {
                        for (ri, &xij) in r.iter_mut().zip(xj.iter()) {
                            *ri -= b * xij;
                        }
                    }
                }
                let mut kkt = 0.0f64;
                for (j, &bw_j) in beta_w.iter().enumerate() {
                    if prep.col_gram[j] <= 1e-15 {
                        continue;
                    }
                    let g = dot(&prep.xw[j], &r) / prep.w_sum;
                    let v = (g - lambda * bw_j).abs();
                    if v > kkt {
                        kkt = v;
                    }
                }
                return prep.unscale_fit(lambda, &beta_w, x_cols, y, weights, kkt, 1, 0, config);
            }
            let prep = PreparedDesign::build(x_cols, y, weights, config, None)?;
            let mut beta_w = vec![0.0; p];
            let mut r = prep.yw.clone();
            let (kkt, iters, screened) =
                solve_elastic_net_cd(&prep, lambda, alpha, &mut beta_w, &mut r, None, config)?;
            prep.unscale_fit(
                lambda, &beta_w, x_cols, y, weights, kkt, iters, screened, config,
            )
        }
        LassoMethod::SqrtLasso => {
            let prep = PreparedDesign::build(x_cols, y, weights, config, None)?;
            let mut beta_w = vec![0.0; p];
            let mut r = prep.yw.clone();
            let (kkt, iters, screened) =
                solve_sqrt_lasso_cd(&prep, lambda, &mut beta_w, &mut r, config)?;
            prep.unscale_fit(
                lambda, &beta_w, x_cols, y, weights, kkt, iters, screened, config,
            )
        }
        LassoMethod::AdaptiveLasso { gamma } => {
            if !gamma.is_finite() || gamma <= 0.0 {
                return Err(PdslassoError::InvalidInput(format!(
                    "AdaptiveLasso gamma={gamma} must be > 0"
                )));
            }
            let aw = compute_adaptive_weights(x_cols, y, weights, config, gamma)?;
            let prep = PreparedDesign::build(x_cols, y, weights, config, Some(&aw))?;
            let mut beta_w = vec![0.0; p];
            let mut r = prep.yw.clone();
            let (kkt, iters, screened) =
                solve_elastic_net_cd(&prep, lambda, 1.0, &mut beta_w, &mut r, None, config)?;
            prep.unscale_fit(
                lambda, &beta_w, x_cols, y, weights, kkt, iters, screened, config,
            )
        }
    }
}

/// Computes warm-started regularization path over a descending `lambdas` grid.
///
/// If `lambdas` is `None`, builds a log-spaced grid of length `n_lambdas` from `lambda_max` down to `lambda_min_ratio * lambda_max`.
pub fn fit_lasso_path(
    x_cols: &[Vec<f64>],
    y: &[f64],
    lambdas: Option<&[f64]>,
    n_lambdas: usize,
    lambda_min_ratio: Option<f64>,
    weights: Option<&[f64]>,
    config: &LassoConfig,
) -> Result<LassoPathResult> {
    let (n, p) = validate_xy(y, x_cols)?;
    let aw = match config.method {
        LassoMethod::AdaptiveLasso { gamma } => {
            if !gamma.is_finite() || gamma <= 0.0 {
                return Err(PdslassoError::InvalidInput(format!(
                    "AdaptiveLasso gamma={gamma} must be > 0"
                )));
            }
            Some(compute_adaptive_weights(x_cols, y, weights, config, gamma)?)
        }
        _ => None,
    };
    let prep = PreparedDesign::build(x_cols, y, weights, config, aw.as_deref())?;

    let grid: Vec<f64> = match lambdas {
        Some(ls) => {
            if ls.is_empty() {
                return Err(PdslassoError::InvalidInput(
                    "lambdas grid cannot be empty".to_string(),
                ));
            }
            for &l in ls {
                if !l.is_finite() || l < 0.0 {
                    return Err(PdslassoError::InvalidInput(format!(
                        "invalid lambda {l} in grid"
                    )));
                }
            }
            let mut sorted = ls.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            sorted
        }
        None => {
            if n_lambdas == 0 {
                return Err(PdslassoError::InvalidInput(
                    "n_lambdas must be >= 1".to_string(),
                ));
            }
            let lmax = compute_lambda_max(x_cols, y, weights, config)?;
            let ratio = lambda_min_ratio.unwrap_or(if n < p { 0.01 } else { 0.0001 });
            if n_lambdas == 1 {
                vec![lmax]
            } else {
                let log_max = lmax.ln();
                let log_min = (lmax * ratio.max(1e-8)).ln();
                (0..n_lambdas)
                    .map(|k| {
                        let frac = (k as f64) / ((n_lambdas - 1) as f64);
                        (log_max + frac * (log_min - log_max)).exp()
                    })
                    .collect()
            }
        }
    };

    let mut beta_w = vec![0.0; p];
    let mut r = prep.yw.clone();
    let mut prev_lambda: Option<f64> = None;
    let mut fits = Vec::with_capacity(grid.len());

    for &lam in &grid {
        let (kkt, iters, screened) = match config.method {
            LassoMethod::ElasticNet { alpha } => {
                if alpha == 0.0 {
                    let (_, bw) = solve_weighted_ridge(&prep, lam)?;
                    beta_w = bw;
                    r = prep.yw.clone();
                    for (&b, xj) in beta_w.iter().zip(prep.xw.iter()) {
                        if b != 0.0 {
                            for (ri, &xij) in r.iter_mut().zip(xj.iter()) {
                                *ri -= b * xij;
                            }
                        }
                    }
                    (0.0, 1, 0)
                } else {
                    solve_elastic_net_cd(
                        &prep,
                        lam,
                        alpha,
                        &mut beta_w,
                        &mut r,
                        prev_lambda,
                        config,
                    )?
                }
            }
            LassoMethod::SqrtLasso => solve_sqrt_lasso_cd(&prep, lam, &mut beta_w, &mut r, config)?,
            LassoMethod::AdaptiveLasso { .. } => {
                solve_elastic_net_cd(&prep, lam, 1.0, &mut beta_w, &mut r, prev_lambda, config)?
            }
        };
        prev_lambda = Some(lam);
        fits.push(prep.unscale_fit(
            lam, &beta_w, x_cols, y, weights, kkt, iters, screened, config,
        )?);
    }

    Ok(LassoPathResult {
        lambdas: grid,
        fits,
    })
}

/// Performs K-fold cross-validation across the regularization path (`lambda.min` and `lambda.1se`).
#[allow(clippy::too_many_arguments)]
pub fn cv_lasso(
    x_cols: &[Vec<f64>],
    y: &[f64],
    n_folds: usize,
    lambdas: Option<&[f64]>,
    n_lambdas: usize,
    weights: Option<&[f64]>,
    config: &LassoConfig,
    seed: u64,
    threads: Option<usize>,
) -> Result<CvLassoResult> {
    let (n, p) = validate_xy(y, x_cols)?;
    if n_folds < 2 || n_folds > n {
        return Err(PdslassoError::InvalidInput(format!(
            "n_folds={n_folds} must lie in 2..={n}"
        )));
    }
    let full_path = fit_lasso_path(x_cols, y, lambdas, n_lambdas, None, weights, config)?;
    let grid = full_path.lambdas.clone();
    let m_lam = grid.len();

    let mut rng = SplitMix64::new(seed);
    let perm = rng.shuffled_indices(n);
    let mut fold_of = vec![0usize; n];
    for (pos, &idx) in perm.iter().enumerate() {
        fold_of[idx] = pos % n_folds;
    }

    let n_threads = threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
        })
        .max(1)
        .min(n_folds);

    let fold_runner = |fold_id: usize| -> Result<Vec<f64>> {
        let mut train_idx = Vec::with_capacity(n);
        let mut val_idx = Vec::with_capacity(n / n_folds + 1);
        for (i, &f_i) in fold_of.iter().enumerate() {
            if f_i == fold_id {
                val_idx.push(i);
            } else {
                train_idx.push(i);
            }
        }
        let y_tr: Vec<f64> = train_idx.iter().map(|&i| y[i]).collect();
        let x_tr: Vec<Vec<f64>> = (0..p)
            .map(|j| train_idx.iter().map(|&i| x_cols[j][i]).collect())
            .collect();
        let w_tr: Option<Vec<f64>> = weights.map(|w| train_idx.iter().map(|&i| w[i]).collect());

        let mut fold_cfg = config.clone();
        fold_cfg.post_ols = false;
        let path = fit_lasso_path(
            &x_tr,
            &y_tr,
            Some(&grid),
            m_lam,
            None,
            w_tr.as_deref(),
            &fold_cfg,
        )?;
        let mut mses = Vec::with_capacity(m_lam);
        for fit in &path.fits {
            let mut se_sum = 0.0;
            let mut w_sum = 0.0;
            for &i in &val_idx {
                let mut pred = fit.intercept;
                for &j in &fit.active_set {
                    pred += fit.coef[j] * x_cols[j][i];
                }
                let err = y[i] - pred;
                let wi = weights.map_or(1.0, |w| w[i]);
                se_sum += wi * err * err;
                w_sum += wi;
            }
            mses.push(if w_sum > 0.0 { se_sum / w_sum } else { 0.0 });
        }
        Ok(mses)
    };

    let mut fold_mses: Vec<Vec<f64>> = Vec::with_capacity(n_folds);
    if n_threads == 1 {
        for f in 0..n_folds {
            fold_mses.push(fold_runner(f)?);
        }
    } else {
        let mut slot_results: Vec<Option<Result<Vec<f64>>>> = (0..n_folds).map(|_| None).collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let chunk = n_folds.div_ceil(n_threads);
            let mut offset = 0usize;
            for slice in slot_results.chunks_mut(chunk) {
                let start_f = offset;
                let len_f = slice.len();
                offset += len_f;
                handles.push(scope.spawn(move || {
                    for (local_i, slot) in slice.iter_mut().enumerate() {
                        *slot = Some(fold_runner(start_f + local_i));
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        for slot in slot_results {
            let res = slot.ok_or_else(|| {
                PdslassoError::InvalidInput("CV worker thread exited without result".to_string())
            })??;
            fold_mses.push(res);
        }
    }

    let mut cv_mse = vec![0.0; m_lam];
    let mut cv_se = vec![0.0; m_lam];
    for k in 0..m_lam {
        let mean = fold_mses.iter().map(|fm| fm[k]).sum::<f64>() / (n_folds as f64);
        let var = fold_mses
            .iter()
            .map(|fm| (fm[k] - mean) * (fm[k] - mean))
            .sum::<f64>()
            / ((n_folds - 1) as f64);
        cv_mse[k] = mean;
        cv_se[k] = (var / (n_folds as f64)).sqrt();
    }

    let mut idx_min = 0usize;
    for k in 1..m_lam {
        if cv_mse[k] < cv_mse[idx_min] {
            idx_min = k;
        }
    }
    let threshold = cv_mse[idx_min] + cv_se[idx_min];
    let mut idx_1se = idx_min;
    for (k, &mse_k) in cv_mse.iter().enumerate().take(idx_min + 1) {
        if mse_k <= threshold {
            idx_1se = k;
            break;
        }
    }

    let fit_min = full_path.fits[idx_min].clone();
    let fit_1se = full_path.fits[idx_1se].clone();

    Ok(CvLassoResult {
        lambdas: grid,
        cv_mse,
        cv_se,
        idx_min,
        idx_1se,
        fit_min,
        fit_1se,
    })
}

/// Selects the optimal fit along a `LassoPathResult` using an Information Criterion (`AIC`/`BIC`/`EBIC`/`AICc`).
pub fn select_by_ic(
    path: &LassoPathResult,
    n: usize,
    p: usize,
    criterion: SelectionCriterion,
    ebic_gamma: f64,
) -> Result<usize> {
    if path.fits.is_empty() {
        return Err(PdslassoError::InvalidInput(
            "empty LassoPathResult for IC selection".to_string(),
        ));
    }
    let nf = n as f64;
    let pf = p.max(1) as f64;
    let mut best_idx = 0usize;
    let mut best_score = f64::INFINITY;
    for (idx, fit) in path.fits.iter().enumerate() {
        let df = (fit.active_set.len() + 1) as f64;
        let mse = fit.mse.max(1e-15);
        let base = nf * mse.ln();
        let score = match criterion {
            SelectionCriterion::Aic => base + 2.0 * df,
            SelectionCriterion::Bic => base + nf.ln() * df,
            SelectionCriterion::Ebic => {
                let s = fit.active_set.len() as f64;
                let log_binom = if s > 0.0 && p > 0 {
                    s * (pf / s.max(1.0)).ln()
                } else {
                    0.0
                };
                base + nf.ln() * df + 2.0 * ebic_gamma.clamp(0.0, 1.0) * log_binom
            }
            SelectionCriterion::Aicc => {
                let denom = (nf - df - 1.0).max(1.0);
                base + 2.0 * df + (2.0 * df * (df + 1.0)) / denom
            }
        };
        if score < best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    Ok(best_idx)
}

/// Partials out unpenalized controls from `y` and `x_cols` prior to Lasso fitting.
pub fn partial_out_before_lasso(
    controls: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    y: &[f64],
    weights: Option<&[f64]>,
    intercept: bool,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let mut targets = Vec::with_capacity(x_cols.len() + 1);
    targets.push(y.to_vec());
    for col in x_cols {
        targets.push(col.clone());
    }
    partial_out_controls(controls, &mut targets, weights, intercept)?;
    let y_out = targets.remove(0);
    Ok((y_out, targets))
}

fn solve_weighted_ridge(prep: &PreparedDesign, lambda: f64) -> Result<(f64, Vec<f64>)> {
    let inv_sw = 1.0 / prep.w_sum.sqrt();
    let y_scaled: Vec<f64> = prep.yw.iter().map(|&v| v * inv_sw).collect();
    let x_scaled: Vec<Vec<f64>> = prep
        .xw
        .iter()
        .map(|col| col.iter().map(|&v| v * inv_sw).collect())
        .collect();
    // Since y_scaled and x_scaled already include sqrt(w/w_sum), 1/n factor in ridge_closed_form
    // must correspond to lambda directly -> scale lambda by n / 1.
    let lam_adj = lambda / (prep.n as f64);
    ridge_closed_form(&x_scaled, &y_scaled, lam_adj, false)
}

fn compute_adaptive_weights(
    x_cols: &[Vec<f64>],
    y: &[f64],
    weights: Option<&[f64]>,
    config: &LassoConfig,
    gamma: f64,
) -> Result<Vec<f64>> {
    let (n, p) = validate_xy(y, x_cols)?;
    let mut init_cfg = config.clone();
    init_cfg.method = LassoMethod::ElasticNet { alpha: 0.0 };
    init_cfg.post_ols = false;
    let init_beta = if p < n && weights.is_none() {
        let ols = ols_fit(x_cols, y, weights, config.intercept, false)?;
        // Scale to working standardized scale if standardize=true
        let prep = PreparedDesign::build(x_cols, y, weights, config, None)?;
        (0..p).map(|j| ols.coef[j] * prep.x_scales[j]).collect()
    } else {
        let prep = PreparedDesign::build(x_cols, y, weights, config, None)?;
        let lam_ridge = 1.0 / (n as f64).sqrt();
        let (_, bw) = solve_weighted_ridge(&prep, lam_ridge)?;
        bw
    };
    let eps = 1e-6;
    Ok(init_beta
        .into_iter()
        .map(|b| b.abs().max(eps).powf(-gamma).min(1e8))
        .collect())
}

/// Core coordinate descent solver for Elastic Net / Lasso with Strong + Gap-Safe screening
/// and exact KKT certification.
fn solve_elastic_net_cd(
    prep: &PreparedDesign,
    lambda: f64,
    alpha: f64,
    beta: &mut [f64],
    r: &mut [f64],
    prev_lambda: Option<f64>,
    config: &LassoConfig,
) -> Result<(f64, usize, usize)> {
    let p = prep.p;
    let n = prep.n;
    if p == 0 {
        return Ok((0.0, 0, 0));
    }

    let l1_lam = lambda * alpha;
    let l2_lam = lambda * (1.0 - alpha);
    let inv_w = 1.0 / prep.w_sum;

    // Initial sequential strong rule mask (Tibshirani et al. 2012)
    let mut active = vec![true; p];
    let mut screened_out = 0usize;
    if config.use_screening {
        if let Some(lam_prev) = prev_lambda {
            if lam_prev > lambda {
                let cutoff = alpha * (2.0 * lambda - lam_prev);
                for j in 0..p {
                    if beta[j] == 0.0 && prep.col_gram[j] > 1e-15 {
                        let g = dot(&prep.xw[j], r) * inv_w;
                        if g.abs() < prep.loadings[j] * cutoff {
                            active[j] = false;
                            screened_out += 1;
                        }
                    }
                }
            }
        }
    }

    let mut total_iters = 0usize;
    let yw_norm2 = norm2_sq(&prep.yw) * inv_w;
    let tol = config.tol.max(1e-14);

    // Outer loop: solve on active set, then run full KKT check (and Gap-Safe pruning)
    for _outer in 0..25 {
        // Active-set coordinate descent passes
        for pass in 0..config.max_iter {
            total_iters += 1;

            // Every 10 passes, apply Gap-Safe screening (Fercoq-Gramfort-Salmon 2015)
            if config.use_screening && pass > 0 && pass % 10 == 0 && l1_lam > 0.0 {
                let gap =
                    compute_elastic_net_duality_gap(prep, beta, r, yw_norm2, l1_lam, l2_lam, alpha);
                if gap.is_finite() && gap >= 0.0 {
                    let radius = (2.0 * gap).sqrt();
                    let inv_sqrt_w = inv_w.sqrt();
                    // Note: dual theta_raw = r * inv_sqrt_w, normalized for alpha=1 or direct for alpha<1
                    let mut dual_scale = 1.0f64;
                    if (alpha - 1.0).abs() <= 1e-12 {
                        let mut max_ratio = 1.0f64;
                        for j in 0..p {
                            if prep.col_gram[j] > 1e-15 {
                                let corr = (dot(&prep.xw[j], r) * inv_w).abs();
                                let ratio = corr / (l1_lam * prep.loadings[j]).max(1e-15);
                                if ratio > max_ratio {
                                    max_ratio = ratio;
                                }
                            }
                        }
                        dual_scale = max_ratio;
                    }
                    let inv_scale = 1.0 / dual_scale;
                    for j in 0..p {
                        if active[j] && beta[j] == 0.0 && prep.col_gram[j] > 1e-15 {
                            let corr_theta = (dot(&prep.xw[j], r) * inv_w).abs() * inv_scale;
                            let safe_bound = corr_theta + prep.col_norm[j] * radius;
                            if safe_bound < l1_lam * prep.loadings[j] {
                                active[j] = false;
                                screened_out += 1;
                            }
                        }
                    }
                    let _ = inv_sqrt_w;
                }
            }

            let mut max_delta = 0.0f64;
            for j in 0..p {
                if !active[j] {
                    continue;
                }
                let gram_j = prep.col_gram[j];
                if gram_j <= 1e-15 {
                    beta[j] = 0.0;
                    continue;
                }
                let old_b = beta[j];
                let xj = &prep.xw[j];
                let z = dot(xj, r) * inv_w + gram_j * old_b;
                let thresh = l1_lam * prep.loadings[j];
                let new_b = soft_threshold(z, thresh) / (gram_j + l2_lam);
                let delta = new_b - old_b;
                if delta != 0.0 {
                    beta[j] = new_b;
                    for i in 0..n {
                        r[i] -= delta * xj[i];
                    }
                    let abs_d = delta.abs() * prep.col_norm[j];
                    if abs_d > max_delta {
                        max_delta = abs_d;
                    }
                }
            }

            // Recompute residual periodically to eliminate floating-point drift
            if pass % 50 == 49 {
                recompute_residual(prep, beta, r);
            }

            if max_delta <= tol * 0.1 {
                break;
            }
        }

        recompute_residual(prep, beta, r);

        // Full KKT check across all `p` columns (including screened ones)
        let mut max_kkt = 0.0f64;
        let mut added_any = false;
        for j in 0..p {
            if prep.col_gram[j] <= 1e-15 {
                continue;
            }
            let g = dot(&prep.xw[j], r) * inv_w;
            let thresh = l1_lam * prep.loadings[j];
            let viol = if beta[j] != 0.0 {
                (g - l2_lam * beta[j] - beta[j].signum() * thresh).abs()
            } else {
                (g.abs() - thresh).max(0.0)
            };
            if viol > max_kkt {
                max_kkt = viol;
            }
            if !active[j] && viol > tol {
                active[j] = true;
                added_any = true;
            }
        }

        if !added_any && max_kkt <= tol {
            return Ok((max_kkt, total_iters, screened_out));
        }
        if !added_any {
            // Active set already holds all potential violators; tighten one more round if needed
            if max_kkt <= tol * 100.0 {
                return Ok((max_kkt, total_iters, screened_out));
            }
        }
    }

    let final_kkt = compute_elastic_net_kkt(prep, beta, r, l1_lam, l2_lam);
    Ok((final_kkt, total_iters, screened_out))
}

fn compute_elastic_net_duality_gap(
    prep: &PreparedDesign,
    beta: &[f64],
    r: &[f64],
    yw_norm2: f64,
    l1_lam: f64,
    l2_lam: f64,
    alpha: f64,
) -> f64 {
    let inv_w = 1.0 / prep.w_sum;
    let r_norm2 = norm2_sq(r) * inv_w;
    let mut l1_pen = 0.0;
    let mut l2_pen = 0.0;
    for (j, &b) in beta.iter().enumerate() {
        if b != 0.0 {
            l1_pen += prep.loadings[j] * b.abs();
            l2_pen += b * b;
        }
    }
    let primal = 0.5 * r_norm2 + l1_lam * l1_pen + 0.5 * l2_lam * l2_pen;

    let dual = if (alpha - 1.0).abs() <= 1e-12 {
        let mut max_ratio = 1.0f64;
        for j in 0..prep.p {
            if prep.col_gram[j] > 1e-15 {
                let corr = (dot(&prep.xw[j], r) * inv_w).abs();
                let ratio = corr / (l1_lam * prep.loadings[j]).max(1e-15);
                if ratio > max_ratio {
                    max_ratio = ratio;
                }
            }
        }
        let inv_s = 1.0 / max_ratio;
        let mut y_minus_theta_sq = 0.0;
        for (&ywi, &ri) in prep.yw.iter().zip(r.iter()) {
            let d = (ywi - ri * inv_s) * inv_w.sqrt();
            y_minus_theta_sq += d * d;
        }
        0.5 * yw_norm2 - 0.5 * y_minus_theta_sq
    } else {
        // Elastic Net dual at theta = r / sqrt(w_sum)
        let mut omega_star = 0.0;
        for j in 0..prep.p {
            if prep.col_gram[j] > 1e-15 {
                let corr = (dot(&prep.xw[j], r) * inv_w).abs();
                let excess = (corr - l1_lam * prep.loadings[j]).max(0.0);
                omega_star += (excess * excess) / (2.0 * l2_lam.max(1e-15));
            }
        }
        let mut y_minus_r_sq = 0.0;
        for (&ywi, &ri) in prep.yw.iter().zip(r.iter()) {
            let d = (ywi - ri) * inv_w.sqrt();
            y_minus_r_sq += d * d;
        }
        0.5 * yw_norm2 - 0.5 * y_minus_r_sq - omega_star
    };

    (primal - dual).max(0.0)
}

fn compute_elastic_net_kkt(
    prep: &PreparedDesign,
    beta: &[f64],
    r: &[f64],
    l1_lam: f64,
    l2_lam: f64,
) -> f64 {
    let inv_w = 1.0 / prep.w_sum;
    let mut max_kkt = 0.0f64;
    for (j, &b_j) in beta.iter().enumerate() {
        if prep.col_gram[j] <= 1e-15 {
            continue;
        }
        let g = dot(&prep.xw[j], r) * inv_w;
        let thresh = l1_lam * prep.loadings[j];
        let viol = if b_j != 0.0 {
            (g - l2_lam * b_j - b_j.signum() * thresh).abs()
        } else {
            (g.abs() - thresh).max(0.0)
        };
        if viol > max_kkt {
            max_kkt = viol;
        }
    }
    max_kkt
}

/// Closed-form coordinate descent for Square-Root Lasso (Belloni-Chernozhukov-Wang 2011).
fn solve_sqrt_lasso_cd(
    prep: &PreparedDesign,
    lambda: f64,
    beta: &mut [f64],
    r: &mut [f64],
    config: &LassoConfig,
) -> Result<(f64, usize, usize)> {
    let p = prep.p;
    let n = prep.n;
    if p == 0 {
        return Ok((0.0, 0, 0));
    }
    let inv_w = 1.0 / prep.w_sum;
    let lam_over_n = lambda / (n as f64);
    let tol = config.tol.max(1e-14);
    let mut total_iters = 0usize;

    for pass in 0..config.max_iter {
        total_iters += 1;
        let mut max_delta = 0.0f64;
        let mut r_sq = norm2_sq(r) * inv_w;

        for (j, b_slot) in beta.iter_mut().enumerate().take(p) {
            let a_j = prep.col_gram[j];
            if a_j <= 1e-15 {
                *b_slot = 0.0;
                continue;
            }
            let lam_j = lam_over_n * prep.loadings[j];
            let old_b = *b_slot;
            let xj = &prep.xw[j];
            let xj_dot_r = dot(xj, r) * inv_w;

            // r_{-j} = r + x_j * old_b
            let c_j = xj_dot_r + a_j * old_b;
            let r_minus_sq = (r_sq + 2.0 * old_b * xj_dot_r + old_b * old_b * a_j).max(0.0);
            let q_minus = (r_minus_sq - (c_j * c_j) / a_j).max(0.0);

            let new_b = if lam_j * lam_j >= a_j || c_j.abs() <= lam_j * r_minus_sq.sqrt() {
                0.0
            } else {
                let denom = (a_j * (a_j - lam_j * lam_j)).sqrt();
                let step = (lam_j / denom) * q_minus.sqrt();
                (c_j / a_j) - c_j.signum() * step
            };

            let delta = new_b - old_b;
            if delta != 0.0 {
                *b_slot = new_b;
                for (ri, &xij) in r.iter_mut().zip(xj.iter()) {
                    *ri -= delta * xij;
                }
                r_sq = (r_minus_sq - 2.0 * new_b * c_j + new_b * new_b * a_j).max(0.0);
                let d_norm = delta.abs() * prep.col_norm[j];
                if d_norm > max_delta {
                    max_delta = d_norm;
                }
            }
        }

        if pass % 50 == 49 {
            recompute_residual(prep, beta, r);
        }
        if max_delta <= tol * 0.1 {
            break;
        }
    }

    recompute_residual(prep, beta, r);
    let sigma = (norm2_sq(r) * inv_w).sqrt();
    let mut max_kkt = 0.0f64;
    if sigma > 1e-14 {
        for (j, &b_j) in beta.iter().enumerate() {
            if prep.col_gram[j] <= 1e-15 {
                continue;
            }
            let g = (dot(&prep.xw[j], r) * inv_w) / sigma;
            let thresh = lam_over_n * prep.loadings[j];
            let viol = if b_j != 0.0 {
                (g - b_j.signum() * thresh).abs()
            } else {
                (g.abs() - thresh).max(0.0)
            };
            if viol > max_kkt {
                max_kkt = viol;
            }
        }
    }
    Ok((max_kkt, total_iters, 0))
}

fn recompute_residual(prep: &PreparedDesign, beta: &[f64], r: &mut [f64]) {
    r.copy_from_slice(&prep.yw);
    for (j, &b) in beta.iter().enumerate() {
        if b != 0.0 {
            let xj = &prep.xw[j];
            for i in 0..prep.n {
                r[i] -= b * xj[i];
            }
        }
    }
}
