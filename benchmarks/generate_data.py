#!/usr/bin/env python3
"""Deterministic synthetic dataset generator for pdslasso-rs benchmarks and parity checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def generate_fixture(
    seed: int = 20261231,
    n_lasso: int = 2000,
    p_lasso: int = 300,
    n_pds: int = 1500,
    p_pds: int = 200,
    n_glm: int = 1200,
    p_glm: int = 80,
    n_iv: int = 1500,
    p_iv_x: int = 100,
    p_iv_z: int = 60,
    n_ddml: int = 1500,
    p_ddml: int = 20,
) -> dict:
    """Generates a deterministic multi-estimator benchmark and parity suite."""
    rng = np.random.default_rng(seed)

    # 1. Lasso / Elastic Net / Ridge / rlasso workload (n=2000, p=300)
    x_lasso = rng.standard_normal((n_lasso, p_lasso))
    beta_true = np.zeros(p_lasso)
    beta_true[[0, 4, 11, 27, 45]] = [2.5, -1.8, 1.4, -1.1, 0.9]
    het_sd = 0.5 + 0.4 * np.abs(x_lasso[:, 0])
    y_lasso = x_lasso @ beta_true + het_sd * rng.standard_normal(n_lasso)

    # 2. PDS / dsregress workload (n=1500, p=200)
    x_pds = rng.standard_normal((n_pds, p_pds))
    d_pds = (
        0.7 * x_pds[:, 0]
        - 0.5 * x_pds[:, 1]
        + 0.4 * x_pds[:, 5]
        + 0.8 * rng.standard_normal(n_pds)
    )
    y_pds = (
        1.75 * d_pds
        + 1.1 * x_pds[:, 0]
        + 0.8 * x_pds[:, 2]
        - 0.6 * x_pds[:, 5]
        + 0.7 * rng.standard_normal(n_pds)
    )

    # 3. dslogit & dspois workload (n=1200, p=80)
    x_glm = rng.standard_normal((n_glm, p_glm))
    d_glm = 0.55 * x_glm[:, 0] - 0.45 * x_glm[:, 1] + 0.8 * rng.standard_normal(n_glm)
    eta_logit = -0.15 + 0.95 * d_glm + 0.8 * x_glm[:, 0] + 0.65 * x_glm[:, 2]
    p_logit = 1.0 / (1.0 + np.exp(-eta_logit))
    y_logit = rng.binomial(1, p_logit).astype(np.float64)

    eta_pois = 0.25 + 0.55 * d_glm + 0.35 * x_glm[:, 0] - 0.3 * x_glm[:, 1]
    y_pois = rng.poisson(np.exp(np.clip(eta_pois, -5.0, 5.0))).astype(np.float64)

    # 4. ivlasso workload (n=1500, p_x=100, p_z=60)
    x_iv = rng.standard_normal((n_iv, p_iv_x))
    z_iv = rng.standard_normal((n_iv, p_iv_z))
    u_iv = rng.standard_normal(n_iv)
    v_iv = 0.55 * u_iv + 0.6 * rng.standard_normal(n_iv)
    d_iv = (
        0.85 * z_iv[:, 0]
        + 0.65 * z_iv[:, 7]
        + 0.5 * z_iv[:, 19]
        + 0.7 * x_iv[:, 0]
        + v_iv
    )
    y_iv = 1.6 * d_iv + 0.9 * x_iv[:, 0] - 0.6 * x_iv[:, 3] + u_iv

    # 5. ddml PLR multi-learner stacking workload (n=1500, p=20)
    x_ddml = rng.standard_normal((n_ddml, p_ddml))
    d_ddml = (
        0.6 * np.sin(x_ddml[:, 0])
        + 0.45 * x_ddml[:, 1]
        + 0.7 * rng.standard_normal(n_ddml)
    )
    y_ddml = (
        2.0 * d_ddml
        + 1.3 * np.sin(x_ddml[:, 0])
        + 0.5 * (x_ddml[:, 1] ** 2)
        + 0.4 * x_ddml[:, 2]
        + 0.6 * rng.standard_normal(n_ddml)
    )

    return {
        "lasso2": {
            "y": y_lasso.tolist(),
            "x_cols": x_lasso.T.tolist(),
            "method": "lasso",
            "lambda": 0.15,
            "standardize": False,
            "intercept": True,
            "post_ols": False,
        },
        "elastic_net": {
            "y": y_lasso.tolist(),
            "x_cols": x_lasso.T.tolist(),
            "method": "elastic_net",
            "alpha": 0.5,
            "lambda": 0.20,
            "standardize": False,
            "intercept": True,
            "post_ols": False,
        },
        "rlasso": {
            "y": y_lasso.tolist(),
            "x_cols": x_lasso.T.tolist(),
            "score_mode": "heteroskedastic",
            "penalty_mode": "x_independent",
        },
        "dsregress": {
            "y": y_pds.tolist(),
            "d_cols": [d_pds.tolist()],
            "x_cols": x_pds.T.tolist(),
            "vce": "hc1",
        },
        "dslogit": {
            "y": y_logit.tolist(),
            "d_cols": [d_glm.tolist()],
            "x_cols": x_glm.T.tolist(),
            "vce": "hc1",
        },
        "dspois": {
            "y": y_pois.tolist(),
            "d_cols": [d_glm.tolist()],
            "x_cols": x_glm.T.tolist(),
            "vce": "hc1",
        },
        "ivlasso": {
            "y": y_iv.tolist(),
            "d_cols": [d_iv.tolist()],
            "z_cols": z_iv.T.tolist(),
            "x_cols": x_iv.T.tolist(),
            "vce": "hc1",
            "compute_chs_sup_score": True,
            "chs_bootstrap_reps": 200,
        },
        "ddml": {
            "y": y_ddml.tolist(),
            "d_cols": [d_ddml.tolist()],
            "x_cols": x_ddml.T.tolist(),
            "model": "plr",
            "learners": ["ols", "ridge", "lasso", "rlasso", "rf"],
            "stacking": "nnls_simplex",
            "n_folds": 5,
            "n_splits": 1,
            "seed": 42,
        },
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "suite.json"
    data = generate_fixture()
    out_path.write_text(json.dumps(data), encoding="utf-8")
    print(f"Wrote deterministic suite fixture to {out_path}")


if __name__ == "__main__":
    main()
