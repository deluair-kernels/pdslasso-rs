//! Rigorous plugin Lasso (`rlasso`) implementing Belloni-Chernozhukov-Hansen (2012, 2014)
//! with homoskedastic, heteroskedastic, and cluster-robust loadings, X-independent
//! asymptotic penalties, Chernozhukov-Chetverikov-Kato Gaussian multiplier bootstrap
//! sup-score quantiles, and Post-Lasso OLS.

use crate::error::{PdslassoError, Result};
use crate::lasso::{LassoConfig, LassoFit, LassoMethod, PreparedDesign};
use crate::linalg::{
    absorb_hdfe, norm2_sq, norm_ppf, ols_fit, partial_out_controls, remap_ids, validate_clusters,
    validate_xy, SplitMix64,
};

/// Loading / score variance structure for `rlasso`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RlassoScoreMode {
    /// Homoskedastic loading `sigma * sd(x_j)`.
    Homoskedastic,
    /// Heteroskedasticity-robust loading `sqrt(mean((x_{ij} * e_i)^2))` (BCH 2012, 2014).
    #[default]
    Heteroskedastic,
    /// Cluster-robust loading `sqrt((1/n) sum_g (sum_{i in g} x_{ij} * e_i)^2)`.
    Cluster,
}

/// Sup-score quantile mode for `rlasso`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RlassoPenaltyMode {
    /// Asymptotic X-independent bound: `Phi^{-1}(1 - gamma / (2 * p))`.
    #[default]
    XIndependent,
    /// Chernozhukov-Chetverikov-Kato (CCK) Gaussian multiplier bootstrap over score maxima.
    XDependentBootstrap,
}

/// Configuration for `rlasso`.
#[derive(Debug, Clone)]
pub struct RlassoConfig {
    /// Penalty multiplier `c > 1.0` (BCH standard: `1.1`).
    pub c: f64,
    /// Significance level `gamma in (0, 1)` (if `None`, uses `0.1 / ln(n.max(4))`).
    pub gamma: Option<f64>,
    /// Score variance / loading structure.
    pub score_mode: RlassoScoreMode,
    /// Penalty quantile calculation mode.
    pub penalty_mode: RlassoPenaltyMode,
    /// Number of Gaussian multiplier bootstrap draws when `penalty_mode == XDependentBootstrap`.
    pub bootstrap_reps: usize,
    /// Maximum iterative BCH loading updates.
    pub max_loading_iter: usize,
    /// Whether to include an intercept.
    pub intercept: bool,
    /// Whether to standardize covariates before computing loadings/penalties.
    pub standardize: bool,
    /// Whether to use Post-Lasso OLS residuals for updating BCH loadings (recommended by BCH).
    pub post_ols_update: bool,
    /// Coordinate descent tolerance.
    pub tol: f64,
    /// Deterministic PRNG seed for multiplier bootstrap.
    pub seed: u64,
}

impl Default for RlassoConfig {
    fn default() -> Self {
        Self {
            c: 1.1,
            gamma: None,
            score_mode: RlassoScoreMode::Heteroskedastic,
            penalty_mode: RlassoPenaltyMode::XIndependent,
            bootstrap_reps: 1000,
            max_loading_iter: 15,
            intercept: true,
            standardize: true,
            post_ols_update: true,
            tol: 1e-10,
            seed: 42,
        }
    }
}

/// Output from rigorous plugin Lasso (`rlasso`).
#[derive(Debug, Clone)]
pub struct RlassoResult {
    /// Coordinate-descent penalty `lambda_cd = (c / sqrt(n)) * quantile`.
    pub lambda_cd: f64,
    /// BCH objective-2 penalty `lambda_bch = 2 * c * sqrt(n) * quantile`.
    pub lambda_bch: f64,
    /// Effective significance level `gamma` used.
    pub gamma: f64,
    /// Critical quantile (`Phi^{-1}(1 - gamma / (2 * p))` or CCK multiplier quantile).
    pub critical_quantile: f64,
    /// Fitted Lasso intercept.
    pub intercept: f64,
    /// Fitted penalized coefficients (length `p`).
    pub coef: Vec<f64>,
    /// Post-Lasso OLS coefficients (length `p`).
    pub post_coef: Vec<f64>,
    /// Post-Lasso OLS intercept.
    pub post_intercept: f64,
    /// Selected variable indices (`0..p`).
    pub active_set: Vec<usize>,
    /// Final penalty loadings `psi_j` (in working standardized scale).
    pub loadings: Vec<f64>,
    /// Residuals from Lasso fit.
    pub residuals: Vec<f64>,
    /// Residuals from Post-Lasso OLS fit.
    pub post_residuals: Vec<f64>,
    /// Number of BCH loading iterations executed.
    pub loading_iterations: usize,
    /// Maximum KKT stationarity violation on the final fit.
    pub kkt_violation: f64,
}

/// Fits Belloni-Chernozhukov-Hansen (2012, 2014) rigorous plugin Lasso (`rlasso`),
/// optionally absorbing `fe_ids` and partialling out unpenalized `controls`.
pub fn fit_rlasso(
    x_cols: &[Vec<f64>],
    y: &[f64],
    controls: Option<&[Vec<f64>]>,
    fe_ids: Option<&[Vec<usize>]>,
    weights: Option<&[f64]>,
    clusters: Option<&[usize]>,
    config: &RlassoConfig,
) -> Result<RlassoResult> {
    let (n, p) = validate_xy(y, x_cols)?;
    if !config.c.is_finite() || config.c <= 0.0 {
        return Err(PdslassoError::InvalidInput(format!(
            "rlasso c={} must be > 0",
            config.c
        )));
    }
    if config.score_mode == RlassoScoreMode::Cluster {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("RlassoScoreMode::Cluster requires cluster IDs".to_string())
        })?;
        let _ = validate_clusters(cl, n)?;
    }

    let gamma = match config.gamma {
        Some(g) => {
            if !g.is_finite() || g <= 0.0 || g >= 1.0 {
                return Err(PdslassoError::InvalidInput(format!(
                    "rlasso gamma={g} must lie in (0, 1)"
                )));
            }
            g
        }
        None => (0.1 / ((n.max(4) as f64).ln())).clamp(1e-4, 0.2),
    };

    // Absorb HDFE and partial out unpenalized controls if supplied
    let mut y_work = y.to_vec();
    let mut x_work = x_cols.to_vec();
    let mut effective_intercept = config.intercept;

    if let Some(fes) = fe_ids {
        if !fes.is_empty() {
            let mut all_cols = Vec::with_capacity(1 + p);
            all_cols.push(y_work);
            all_cols.extend(x_work);
            let _ = absorb_hdfe(fes, &mut all_cols, weights, 1e-10, 5000)?;
            y_work = all_cols.remove(0);
            x_work = all_cols;
            effective_intercept = false;
        }
    }
    if let Some(ctrls) = controls {
        if !ctrls.is_empty() {
            let mut c_work = ctrls.to_vec();
            if let Some(fes) = fe_ids {
                if !fes.is_empty() {
                    let _ = absorb_hdfe(fes, &mut c_work, weights, 1e-10, 5000)?;
                }
            }
            let mut all_cols = Vec::with_capacity(1 + p);
            all_cols.push(y_work);
            all_cols.extend(x_work);
            partial_out_controls(&c_work, &mut all_cols, weights, effective_intercept)?;
            y_work = all_cols.remove(0);
            x_work = all_cols;
            effective_intercept = false;
        }
    }

    if p == 0 {
        let ols = ols_fit(&[], &y_work, weights, effective_intercept, false)?;
        return Ok(RlassoResult {
            lambda_cd: 0.0,
            lambda_bch: 0.0,
            gamma,
            critical_quantile: 0.0,
            intercept: ols.intercept,
            coef: Vec::new(),
            post_coef: Vec::new(),
            post_intercept: ols.intercept,
            active_set: Vec::new(),
            loadings: Vec::new(),
            residuals: ols.residuals.clone(),
            post_residuals: ols.residuals,
            loading_iterations: 0,
            kkt_violation: 0.0,
        });
    }

    let sqrt_w: Vec<f64> = match weights {
        Some(w) => {
            if w.len() != n {
                return Err(PdslassoError::DimensionMismatch {
                    expected: n,
                    got: w.len(),
                    context: "rlasso weights".to_string(),
                });
            }
            w.iter().map(|&wi| wi.sqrt()).collect()
        }
        None => vec![1.0; n],
    };

    let base_lcfg = LassoConfig {
        method: LassoMethod::ElasticNet { alpha: 1.0 },
        intercept: effective_intercept,
        standardize: config.standardize,
        tol: config.tol,
        max_iter: 10_000,
        use_screening: true,
        penalty_loadings: None,
        post_ols: true,
    };
    let mut prep = PreparedDesign::build(&x_work, &y_work, weights, &base_lcfg, None)?;
    let w_sum = prep.w_sum();

    // Initial residual estimate via top-k correlation screening (BCH 2012/2014 pilot)
    let mut e_cur = initial_pilot_residuals(&prep.xw, &prep.yw, n, p)?;

    let mapped_clusters: Option<(Vec<usize>, usize)> = match clusters {
        Some(cl) if config.score_mode == RlassoScoreMode::Cluster => Some(remap_ids(cl)),
        _ => None,
    };

    // Effective number of active candidate columns (non-degenerate variance)
    let p_eff = prep
        .xw
        .iter()
        .filter(|col| norm2_sq(col) > 1e-13)
        .count()
        .max(1);

    let mut loadings = compute_loadings(
        &prep.xw,
        &e_cur,
        w_sum,
        config.score_mode,
        mapped_clusters.as_ref(),
    );

    let mut final_fit: Option<LassoFit> = None;
    let mut final_crit = 0.0;
    let mut final_lambda_cd = 0.0;
    let mut loading_iters = 0usize;
    let mut prev_active: Option<Vec<usize>> = None;
    let mut beta_warm = vec![0.0; p];
    let mut r_warm = prep.yw.clone();
    let tail_prob = 1.0 - gamma / (2.0 * (p_eff as f64));
    let asym_crit = norm_ppf(tail_prob.clamp(0.5 + 1e-12, 1.0 - 1e-15))?;

    for iter in 0..config.max_loading_iter.max(1) {
        loading_iters = iter + 1;

        let crit = match config.penalty_mode {
            RlassoPenaltyMode::XIndependent => asym_crit,
            RlassoPenaltyMode::XDependentBootstrap => multiplier_bootstrap_quantile(
                &prep.xw,
                &e_cur,
                &loadings,
                w_sum,
                gamma,
                config.bootstrap_reps,
                mapped_clusters.as_ref(),
                config.seed.wrapping_add(iter as u64),
            )?,
        };

        let lambda_cd = (config.c / (n as f64).sqrt()) * crit;
        prep.set_loadings(&loadings);
        let fit = prep.solve_warm_lasso(
            lambda_cd,
            &mut beta_warm,
            &mut r_warm,
            &x_work,
            &y_work,
            weights,
            &base_lcfg,
        )?;

        let next_e: Vec<f64> = if config.post_ols_update {
            fit.post_residuals
                .as_ref()
                .unwrap_or(&fit.residuals)
                .iter()
                .zip(sqrt_w.iter())
                .map(|(&ri, &sw)| ri * sw)
                .collect()
        } else {
            fit.residuals
                .iter()
                .zip(sqrt_w.iter())
                .map(|(&ri, &sw)| ri * sw)
                .collect()
        };

        let next_loadings = compute_loadings(
            &prep.xw,
            &next_e,
            w_sum,
            config.score_mode,
            mapped_clusters.as_ref(),
        );

        let mut max_rel_change = 0.0f64;
        for j in 0..p {
            let diff = (next_loadings[j] - loadings[j]).abs() / loadings[j].max(1e-12);
            if diff > max_rel_change {
                max_rel_change = diff;
            }
        }
        let same_support = prev_active.as_ref().is_some_and(|pa| pa == &fit.active_set);

        final_crit = crit;
        final_lambda_cd = lambda_cd;
        final_fit = Some(fit.clone());
        e_cur = next_e;
        loadings = next_loadings;

        if same_support && max_rel_change <= 1e-6 {
            break;
        }
        prev_active = Some(fit.active_set);
    }

    let fit = final_fit
        .ok_or_else(|| PdslassoError::InvalidInput("rlasso failed to produce a fit".to_string()))?;
    let post_coef = fit.post_coef.unwrap_or_else(|| fit.coef.clone());
    let post_intercept = fit.post_intercept.unwrap_or(fit.intercept);
    let post_residuals = fit.post_residuals.unwrap_or_else(|| fit.residuals.clone());

    Ok(RlassoResult {
        lambda_cd: final_lambda_cd,
        lambda_bch: 2.0 * (n as f64) * final_lambda_cd,
        gamma,
        critical_quantile: final_crit,
        intercept: fit.intercept,
        coef: fit.coef,
        post_coef,
        post_intercept,
        active_set: fit.active_set,
        loadings,
        residuals: fit.residuals,
        post_residuals,
        loading_iterations: loading_iters,
        kkt_violation: fit.kkt_violation,
    })
}

fn initial_pilot_residuals(
    x_std: &[Vec<f64>],
    y_cent: &[f64],
    n: usize,
    p: usize,
) -> Result<Vec<f64>> {
    let k_pilot = 5usize.min(p).min((n / 4).max(1));
    if k_pilot == 0 {
        return Ok(y_cent.to_vec());
    }
    let mut corrs: Vec<(usize, f64)> = (0..p)
        .filter_map(|j| {
            let xx = norm2_sq(&x_std[j]);
            if xx <= 1e-13 {
                return None;
            }
            let xy = crate::linalg::dot(&x_std[j], y_cent);
            Some((j, xy.abs() / xx.sqrt()))
        })
        .collect();
    corrs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_cols: Vec<Vec<f64>> = corrs
        .into_iter()
        .take(k_pilot)
        .map(|(j, _)| x_std[j].clone())
        .collect();
    if top_cols.is_empty() {
        return Ok(y_cent.to_vec());
    }
    let ols = ols_fit(&top_cols, y_cent, None, false, false)?;
    Ok(ols.residuals)
}

fn compute_loadings(
    x_std: &[Vec<f64>],
    e: &[f64],
    w_sum: f64,
    mode: RlassoScoreMode,
    clusters: Option<&(Vec<usize>, usize)>,
) -> Vec<f64> {
    let p = x_std.len();
    let n = e.len();
    let inv_w = 1.0 / w_sum;
    let mut out = vec![1.0; p];

    match mode {
        RlassoScoreMode::Homoskedastic => {
            let sigma = (norm2_sq(e) * inv_w).sqrt().max(1e-12);
            for j in 0..p {
                let x_sd = (norm2_sq(&x_std[j]) * inv_w).sqrt();
                out[j] = (sigma * x_sd).max(1e-12);
            }
        }
        RlassoScoreMode::Heteroskedastic => {
            for j in 0..p {
                let xj = &x_std[j];
                let mut acc = 0.0;
                for i in 0..n {
                    let xe = xj[i] * e[i];
                    acc += xe * xe;
                }
                out[j] = (acc * inv_w).sqrt().max(1e-12);
            }
        }
        RlassoScoreMode::Cluster => {
            if let Some((cl_ids, g_cnt)) = clusters {
                let mut grp_sums = vec![0.0; *g_cnt];
                for j in 0..p {
                    grp_sums.fill(0.0);
                    let xj = &x_std[j];
                    for i in 0..n {
                        grp_sums[cl_ids[i]] += xj[i] * e[i];
                    }
                    let acc: f64 = grp_sums.iter().map(|&s| s * s).sum();
                    out[j] = (acc * inv_w).sqrt().max(1e-12);
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn multiplier_bootstrap_quantile(
    x_std: &[Vec<f64>],
    e: &[f64],
    loadings: &[f64],
    w_sum: f64,
    gamma: f64,
    reps: usize,
    clusters: Option<&(Vec<usize>, usize)>,
    seed: u64,
) -> Result<f64> {
    let b_reps = reps.max(100);
    let n = e.len();
    let p = x_std.len();
    let inv_sqrt_w = 1.0 / w_sum.sqrt();
    let mut rng = SplitMix64::new(seed);
    let mut maxima = Vec::with_capacity(b_reps);

    if let Some((cl_ids, g_cnt)) = clusters {
        // Precompute cluster score matrix G x p: C_{g,j} = sum_{i in g} x_{ij} e_i / loading_j
        let mut c_scores = vec![0.0; (*g_cnt) * p];
        for j in 0..p {
            let inv_l = inv_sqrt_w / loadings[j].max(1e-12);
            let xj = &x_std[j];
            for i in 0..n {
                c_scores[cl_ids[i] * p + j] += xj[i] * e[i] * inv_l;
            }
        }
        let mut mult = vec![0.0; *g_cnt];
        let mut scores = vec![0.0; p];
        for _ in 0..b_reps {
            for m in &mut mult {
                *m = rng.next_standard_normal();
            }
            scores.fill(0.0);
            for g in 0..*g_cnt {
                let mg = mult[g];
                let row = &c_scores[g * p..(g + 1) * p];
                for j in 0..p {
                    scores[j] += mg * row[j];
                }
            }
            let max_s = scores.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            maxima.push(max_s);
        }
    } else {
        let mut ge = vec![0.0; n];
        for _ in 0..b_reps {
            for i in 0..n {
                ge[i] = rng.next_standard_normal() * e[i];
            }
            let mut max_s = 0.0f64;
            for j in 0..p {
                let s = (crate::linalg::dot(&x_std[j], &ge) * inv_sqrt_w / loadings[j].max(1e-12))
                    .abs();
                if s > max_s {
                    max_s = s;
                }
            }
            maxima.push(max_s);
        }
    }

    maxima.sort_by(|a, b| a.total_cmp(b));
    let q_idx = (((1.0 - gamma) * (b_reps as f64)).ceil() as usize)
        .saturating_sub(1)
        .min(b_reps - 1);
    Ok(maxima[q_idx].max(1.0))
}
