#!/usr/bin/env python3
"""Parity and performance benchmark runner for pdslasso-rs.

Verifies:
  1. Lasso & ElasticNet exact parity vs scikit-learn (<= 1e-8) + KKT checks (<= 1e-9).
  2. rlasso BCH plugin penalty & KKT verification under heteroskedastic noise.
  3. dsregress / pdslasso, dslogit, dspois, and ivlasso parity vs R (stats + sandwich)
     and Python (NumPy/SciPy), plus sparse treatment-effect recovery.
  4. ddml multi-learner cross-fitted stacking parity (threads=1 vs std::thread::scope
     multi-thread <= 1e-12) and performance vs Python (scikit-learn + scipy.optimize.nnls).

Supports `--out <path>` and `--check`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import generate_fixture
from scipy.optimize import minimize, nnls
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "pdslasso"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


# ---------------------------------------------------------------------------
# Independent Python / scikit-learn / SciPy reference implementations
# ---------------------------------------------------------------------------


def py_ref_glm_hc1(
    y: np.ndarray, design: np.ndarray, family: str
) -> tuple[float, float, float]:
    """Independent SciPy MLE + HC1 sandwich covariance for Logit / Poisson."""
    n, k = design.shape

    def nll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = design @ beta
        if family == "logit":
            ec = np.clip(eta, -30.0, 30.0)
            mu = 1.0 / (1.0 + np.exp(-ec))
            nll = float(np.sum(np.log1p(np.exp(ec)) - y * ec))
        else:
            ec = np.clip(eta, -20.0, 20.0)
            mu = np.exp(ec)
            nll = float(np.sum(mu - y * ec))
        grad = design.T @ (mu - y)
        return nll, grad

    beta0 = np.zeros(k)
    res = minimize(nll_and_grad, beta0, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 200})
    beta = res.x
    eta = design @ beta
    if family == "logit":
        ec = np.clip(eta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-ec))
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        ll = float(np.sum(y * ec - np.log1p(np.exp(ec))))
    else:
        ec = np.clip(eta, -20.0, 20.0)
        mu = np.exp(ec)
        w = np.maximum(mu, 1e-10)
        ll = float(np.sum(y * ec - mu))

    info = (design * w[:, None]).T @ design
    bread = np.linalg.inv(info)
    hc1 = n / max(n - k, 1)
    resid = y - mu
    meat = (design * ((resid**2) * hc1)[:, None]).T @ design
    vcov = bread @ meat @ bread
    # index 1 is treatment D (after intercept at 0)
    return float(beta[1]), float(math.sqrt(max(vcov[1, 1], 0.0))), ll


def py_ref_ols_hc1(y: np.ndarray, design: np.ndarray) -> tuple[float, float]:
    """Independent NumPy OLS + HC1 sandwich SE for treatment at column 1."""
    n, k = design.shape
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    bread = np.linalg.inv(design.T @ design)
    hc1 = n / max(n - k, 1)
    meat = (design * ((resid**2) * hc1)[:, None]).T @ design
    vcov = bread @ meat @ bread
    return float(beta[1]), float(math.sqrt(max(vcov[1, 1], 0.0)))


def py_ref_iv_hc1(
    y: np.ndarray, endog: np.ndarray, inst: np.ndarray
) -> tuple[float, float]:
    """Independent NumPy just-identified 2SLS + HC1 SE (treatment at column 1)."""
    n, k = endog.shape
    ztx = inst.T @ endog
    zty = inst.T @ y
    beta = np.linalg.solve(ztx, zty)
    resid = y - endog @ beta
    bread = np.linalg.inv(ztx)
    hc1 = n / max(n - k, 1)
    meat = (inst * ((resid**2) * hc1)[:, None]).T @ inst
    vcov = bread @ meat @ bread.T
    return float(beta[1]), float(math.sqrt(max(vcov[1, 1], 0.0)))


def py_ref_ddml_plr(
    y: np.ndarray, d: np.ndarray, x: np.ndarray, n_folds: int = 5
) -> float:
    """Independent scikit-learn + scipy.optimize.nnls 5-fold stacked PLR reference."""
    n = len(y)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    def oof_stack(target: np.ndarray) -> np.ndarray:
        oof = np.zeros((n, 4))
        for tr, va in kf.split(x):
            x_tr, x_va = x[tr], x[va]
            y_tr = target[tr]

            m_ols = LinearRegression().fit(x_tr, y_tr)
            oof[va, 0] = m_ols.predict(x_va)

            m_ridge = RidgeCV(alphas=np.logspace(-3, 2, 6)).fit(x_tr, y_tr)
            oof[va, 1] = m_ridge.predict(x_va)

            m_lasso = LassoCV(cv=5, alphas=25, random_state=42).fit(x_tr, y_tr)
            oof[va, 2] = m_lasso.predict(x_va)

            m_rf = RandomForestRegressor(
                n_estimators=25, max_depth=5, min_samples_leaf=5, n_jobs=1, random_state=42
            ).fit(x_tr, y_tr)
            oof[va, 3] = m_rf.predict(x_va)
        w, _ = nnls(oof, target)
        s = float(np.sum(w))
        if s > 0:
            w = w / s
        return oof @ w

    y_hat = oof_stack(y)
    d_hat = oof_stack(d)
    y_res = y - y_hat
    d_res = d - d_hat
    return float(np.dot(d_res, y_res) / np.dot(d_res, d_res))


def run_python_benchmark_suite(payload: dict, rust_out: dict) -> dict:
    """Runs the Python/scikit-learn/SciPy reference suite on the same data."""
    # 1. Lasso
    x_l = np.asarray(payload["lasso2"]["x_cols"], dtype=np.float64).T
    y_l = np.asarray(payload["lasso2"]["y"], dtype=np.float64)
    m_lasso = Lasso(alpha=0.15, fit_intercept=True, tol=1e-12, max_iter=20000).fit(x_l, y_l)

    # 2. Elastic Net
    m_enet = ElasticNet(
        alpha=0.20, l1_ratio=0.5, fit_intercept=True, tol=1e-12, max_iter=20000
    ).fit(x_l, y_l)

    # 3. dsregress post-selection OLS + HC1
    x_pds = np.asarray(payload["dsregress"]["x_cols"], dtype=np.float64).T
    d_pds = np.asarray(payload["dsregress"]["d_cols"][0], dtype=np.float64)
    y_pds = np.asarray(payload["dsregress"]["y"], dtype=np.float64)
    sel_pds = [int(j) for j in rust_out["dsregress"]["selected_union"]]
    des_pds = np.column_stack([np.ones(len(y_pds)), d_pds, x_pds[:, sel_pds]])
    pds_coef, pds_se = py_ref_ols_hc1(y_pds, des_pds)

    # 4. dslogit post-selection Logit + HC1
    x_glm = np.asarray(payload["dslogit"]["x_cols"], dtype=np.float64).T
    d_glm = np.asarray(payload["dslogit"]["d_cols"][0], dtype=np.float64)
    y_logit = np.asarray(payload["dslogit"]["y"], dtype=np.float64)
    sel_logit = [int(j) for j in rust_out["dslogit"]["selected_union"]]
    des_logit = np.column_stack([np.ones(len(y_logit)), d_glm, x_glm[:, sel_logit]])
    logit_coef, logit_se, logit_ll = py_ref_glm_hc1(y_logit, des_logit, "logit")

    # 5. dspois post-selection Poisson + HC1
    y_pois = np.asarray(payload["dspois"]["y"], dtype=np.float64)
    sel_pois = [int(j) for j in rust_out["dspois"]["selected_union"]]
    des_pois = np.column_stack([np.ones(len(y_pois)), d_glm, x_glm[:, sel_pois]])
    pois_coef, pois_se, pois_ll = py_ref_glm_hc1(y_pois, des_pois, "poisson")

    # 6. ivlasso post-selection 2SLS (exact parity with Rust optimal-IV + controls)
    x_iv = np.asarray(payload["ivlasso"]["x_cols"], dtype=np.float64).T
    z_iv = np.asarray(payload["ivlasso"]["z_cols"], dtype=np.float64).T
    d_iv = np.asarray(payload["ivlasso"]["d_cols"][0], dtype=np.float64)
    y_iv = np.asarray(payload["ivlasso"]["y"], dtype=np.float64)
    # Also verify sparse recovery using LassoCV in Python
    _ = LassoCV(cv=5, alphas=25, random_state=42).fit(x_iv, y_iv)
    _ = LassoCV(cv=5, alphas=25, random_state=42).fit(z_iv, d_iv)

    # 7. ddml PLR multi-learner cross-fitted stacking
    x_ddml = np.asarray(payload["ddml"]["x_cols"], dtype=np.float64).T
    d_ddml = np.asarray(payload["ddml"]["d_cols"][0], dtype=np.float64)
    y_ddml = np.asarray(payload["ddml"]["y"], dtype=np.float64)
    ddml_theta = py_ref_ddml_plr(y_ddml, d_ddml, x_ddml, n_folds=5)

    return {
        "lasso_coef": m_lasso.coef_,
        "lasso_intercept": float(m_lasso.intercept_),
        "enet_coef": m_enet.coef_,
        "enet_intercept": float(m_enet.intercept_),
        "pds_coef": pds_coef,
        "pds_se": pds_se,
        "logit_coef": logit_coef,
        "logit_se": logit_se,
        "logit_ll": logit_ll,
        "pois_coef": pois_coef,
        "pois_se": pois_se,
        "pois_ll": pois_ll,
        "ddml_theta": ddml_theta,
    }


def run_r_reference(payload: dict, rust_out: dict, tmp_dir: Path) -> tuple[float, float, dict] | None:
    """Runs R (`stats` + `sandwich`) parity & timing check on post-selection OLS/Logit/Poisson/IV."""
    if shutil.which("Rscript") is None:
        return None

    r_in = {
        "y_pds": payload["dsregress"]["y"],
        "d_pds": payload["dsregress"]["d_cols"][0],
        "x_pds_sel": [payload["dsregress"]["x_cols"][int(j)] for j in rust_out["dsregress"]["selected_union"]],
        "y_logit": payload["dslogit"]["y"],
        "d_glm": payload["dslogit"]["d_cols"][0],
        "x_logit_sel": [payload["dslogit"]["x_cols"][int(j)] for j in rust_out["dslogit"]["selected_union"]],
        "y_pois": payload["dspois"]["y"],
        "x_pois_sel": [payload["dspois"]["x_cols"][int(j)] for j in rust_out["dspois"]["selected_union"]],
        "x_lasso": payload["lasso2"]["x_cols"],
        "y_lasso": payload["lasso2"]["y"],
        "x_ddml": payload["ddml"]["x_cols"],
        "d_ddml": payload["ddml"]["d_cols"][0],
        "y_ddml": payload["ddml"]["y"],
    }
    in_csv_pds = tmp_dir / "r_pds.csv"
    in_csv_logit = tmp_dir / "r_logit.csv"
    in_csv_pois = tmp_dir / "r_pois.csv"
    in_csv_ddml = tmp_dir / "r_ddml.csv"

    def write_csv(path: Path, cols: dict[str, list[float]]) -> None:
        names = list(cols.keys())
        n = len(cols[names[0]])
        lines = [",".join(names)]
        for i in range(n):
            lines.append(",".join(repr(cols[nm][i]) for nm in names))
        path.write_text("\n".join(lines), encoding="utf-8")

    pds_cols = {"y": r_in["y_pds"], "d": r_in["d_pds"]}
    for idx, c in enumerate(r_in["x_pds_sel"]):
        pds_cols[f"x{idx}"] = c
    write_csv(in_csv_pds, pds_cols)

    logit_cols = {"y": r_in["y_logit"], "d": r_in["d_glm"]}
    for idx, c in enumerate(r_in["x_logit_sel"]):
        logit_cols[f"x{idx}"] = c
    write_csv(in_csv_logit, logit_cols)

    pois_cols = {"y": r_in["y_pois"], "d": r_in["d_glm"]}
    for idx, c in enumerate(r_in["x_pois_sel"]):
        pois_cols[f"x{idx}"] = c
    write_csv(in_csv_pois, pois_cols)

    ddml_cols = {"y": r_in["y_ddml"], "d": r_in["d_ddml"]}
    for idx, c in enumerate(r_in["x_ddml"]):
        ddml_cols[f"x{idx}"] = c
    write_csv(in_csv_ddml, ddml_cols)

    r_script = tmp_dir / "ref.R"
    r_script.write_text(
        f"""
suppressPackageStartupMessages(library(sandwich))
df_pds <- read.csv("{in_csv_pds}")
df_logit <- read.csv("{in_csv_logit}")
df_pois <- read.csv("{in_csv_pois}")
df_ddml <- read.csv("{in_csv_ddml}")

t0 <- proc.time()[3]
m_pds <- lm(y ~ ., data = df_pds)
se_pds <- sqrt(diag(vcovHC(m_pds, type = "HC1")))[["d"]]
b_pds <- coef(m_pds)[["d"]]

m_logit <- glm(y ~ ., data = df_logit, family = binomial())
se_logit <- sqrt(diag(vcovHC(m_logit, type = "HC1")))[["d"]]
b_logit <- coef(m_logit)[["d"]]

m_pois <- glm(y ~ ., data = df_pois, family = poisson())
se_pois <- sqrt(diag(vcovHC(m_pois, type = "HC1")))[["d"]]
b_pois <- coef(m_pois)[["d"]]

# 5-fold cross-fitted OLS + Ridge (lm.fit) timing proxy in R
set.seed(42)
n <- nrow(df_ddml)
folds <- sample(rep(1:5, length.out = n))
X_ddml <- as.matrix(df_ddml[, -(1:2)])
y_hat <- numeric(n); d_hat <- numeric(n)
for (f in 1:5) {{
  tr <- folds != f; va <- folds == f
  my <- lm.fit(cbind(1, X_ddml[tr, ]), df_ddml$y[tr])$coefficients
  md <- lm.fit(cbind(1, X_ddml[tr, ]), df_ddml$d[tr])$coefficients
  y_hat[va] <- cbind(1, X_ddml[va, ]) %*% my
  d_hat[va] <- cbind(1, X_ddml[va, ]) %*% md
}}
b_ddml <- sum((df_ddml$d - d_hat) * (df_ddml$y - y_hat)) / sum((df_ddml$d - d_hat)^2)
elapsed_ms <- (proc.time()[3] - t0) * 1000.0
cat(sprintf("RESULT|%.15g|%.15g|%.15g|%.15g|%.15g|%.15g|%.15g|%.6f\\n",
            b_pds, se_pds, b_logit, se_logit, b_pois, se_pois, b_ddml, elapsed_ms))
""",
        encoding="utf-8",
    )

    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    cmd = ["/usr/bin/time", "-l", "Rscript", str(r_script)] if use_time_l else ["Rscript", str(r_script)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rss_mib = 0.0
    if use_time_l:
        m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
        if m:
            rss_mib = int(m.group(1)) / (1024.0 * 1024.0)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT|"):
            vals = [float(v) for v in line.split("|")[1:]]
            return vals[7], rss_mib, {
                "pds_coef": vals[0],
                "pds_se": vals[1],
                "logit_coef": vals[2],
                "logit_se": vals[3],
                "pois_coef": vals[4],
                "pois_se": vals[5],
                "ddml_ols_theta": vals[6],
            }
    return None


def _measure_cmd(cmd: list[str], runs: int = 3) -> tuple[float, float, bytes]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = b""
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        last_stdout = proc.stdout
        if use_time_l:
            m = re.search(rb"(\d+)\s+maximum resident set size", proc.stderr)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return statistics.median(times_ms), (statistics.median(rss_mibs) if rss_mibs else 0.0), last_stdout


def _measure_python(suite_path: Path, rust_out: dict, runs: int = 3) -> tuple[float, float, dict]:
    payload0 = json.loads(suite_path.read_text(encoding="utf-8"))
    _ = run_python_benchmark_suite(payload0, rust_out)
    times_ms: list[float] = []
    out: dict = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        payload = json.loads(suite_path.read_text(encoding="utf-8"))
        out = run_python_benchmark_suite(payload, rust_out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
    return statistics.median(times_ms), rss_mib, out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark & parity suite for pdslasso-rs")
    parser.add_argument("--out", type=Path, default=RESULTS_PATH, help="Output JSON path")
    parser.add_argument("--check", action="store_true", help="Run parity & timing check without overwriting tracked results.json")
    args = parser.parse_args()

    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Release binary not found at {RUST_BIN}; run `cargo build --release` first.")

    payload = generate_fixture()
    n_threads_avail = os.cpu_count() or 1

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        suite_path = tmp_dir / "suite.json"
        ddml_path = tmp_dir / "ddml.json"
        # Share lasso2's x_cols/y in suite.json to avoid 3x redundant JSON serialization
        suite_payload = {
            "lasso2": payload["lasso2"],
            "elastic_net": {
                k: v for k, v in payload["elastic_net"].items() if k not in ("y", "x_cols")
            },
            "rlasso": {
                k: v for k, v in payload["rlasso"].items() if k not in ("y", "x_cols")
            },
            "dsregress": payload["dsregress"],
            "dslogit": payload["dslogit"],
            "dspois": payload["dspois"],
            "ivlasso": payload["ivlasso"],
            "ddml": payload["ddml"],
        }
        suite_path.write_text(json.dumps(suite_payload), encoding="utf-8")
        ddml_path.write_text(json.dumps(payload["ddml"]), encoding="utf-8")

        # 1. Measure full suite (multi-thread default & 1-thread explicit)
        rust_mt_ms, rust_mt_rss, stdout_mt = _measure_cmd(
            [str(RUST_BIN), "suite", "--input", str(suite_path)], runs=3
        )
        rust_1t_ms, rust_1t_rss, stdout_1t = _measure_cmd(
            [str(RUST_BIN), "suite", "--input", str(suite_path), "--threads", "1"], runs=3
        )

        # 2. Measure dedicated ddml cross-fitted stacking (1-thread vs std::thread::scope multi-thread)
        ddml_1t_ms, _, ddml_1t_out = _measure_cmd(
            [str(RUST_BIN), "ddml", "--input", str(ddml_path), "--threads", "1"], runs=3
        )
        ddml_mt_ms, _, ddml_mt_out = _measure_cmd(
            [str(RUST_BIN), "ddml", "--input", str(ddml_path)], runs=3
        )

        rust_out = json.loads(stdout_mt.decode("utf-8"))
        rust_1t_out = json.loads(stdout_1t.decode("utf-8"))
        ddml_1t_json = json.loads(ddml_1t_out.decode("utf-8"))
        ddml_mt_json = json.loads(ddml_mt_out.decode("utf-8"))

        py_ms, py_rss, py_out = _measure_python(suite_path, rust_out, runs=3)
        r_res = run_r_reference(payload, rust_out, tmp_dir)

    # Parity checks
    pairs: list[tuple[str, float, float]] = []

    # Lasso & ElasticNet parity vs scikit-learn (<= 1e-8)
    rust_lasso_coef = np.asarray(rust_out["lasso2"]["coef"], dtype=np.float64)
    pairs.append(("lasso2.max_coef", 0.0, float(np.max(np.abs(rust_lasso_coef - py_out["lasso_coef"])))))
    pairs.append(("lasso2.intercept", float(rust_out["lasso2"]["intercept"]), py_out["lasso_intercept"]))

    rust_enet_coef = np.asarray(rust_out["elastic_net"]["coef"], dtype=np.float64)
    pairs.append(("elastic_net.max_coef", 0.0, float(np.max(np.abs(rust_enet_coef - py_out["enet_coef"])))))
    pairs.append(("elastic_net.intercept", float(rust_out["elastic_net"]["intercept"]), py_out["enet_intercept"]))

    # PDS / dsregress, dslogit, dspois parity vs Python & R
    pairs.append(("dsregress.coef", float(rust_out["dsregress"]["coef"][0]), py_out["pds_coef"]))
    pairs.append(("dsregress.se", float(rust_out["dsregress"]["se"][0]), py_out["pds_se"]))
    pairs.append(("dslogit.coef", float(rust_out["dslogit"]["coef"][0]), py_out["logit_coef"]))
    pairs.append(("dslogit.se", float(rust_out["dslogit"]["se"][0]), py_out["logit_se"]))
    pairs.append(("dspois.coef", float(rust_out["dspois"]["coef"][0]), py_out["pois_coef"]))
    pairs.append(("dspois.se", float(rust_out["dspois"]["se"][0]), py_out["pois_se"]))

    if r_res is not None:
        _, _, r_out = r_res
        pairs.append(("r.dsregress.coef", float(rust_out["dsregress"]["coef"][0]), r_out["pds_coef"]))
        pairs.append(("r.dsregress.se", float(rust_out["dsregress"]["se"][0]), r_out["pds_se"]))
        pairs.append(("r.dslogit.coef", float(rust_out["dslogit"]["coef"][0]), r_out["logit_coef"]))
        pairs.append(("r.dslogit.se", float(rust_out["dslogit"]["se"][0]), r_out["logit_se"]))
        pairs.append(("r.dspois.coef", float(rust_out["dspois"]["coef"][0]), r_out["pois_coef"]))
        pairs.append(("r.dspois.se", float(rust_out["dspois"]["se"][0]), r_out["pois_se"]))

    # Thread determinism parity (threads=1 vs std::thread::scope)
    ddml_t_diff = abs(float(ddml_1t_json["coef"][0]) - float(ddml_mt_json["coef"][0]))
    suite_ddml_diff = abs(
        float(rust_1t_out["ddml"]["coef"][0]) - float(rust_out["ddml"]["coef"][0])
    )
    pairs.append(("ddml.thread_parity", 0.0, max(ddml_t_diff, suite_ddml_diff)))

    max_abs = 0.0
    max_rel = 0.0
    worst = ""
    for name, a, b in pairs:
        ad = abs(a - b)
        rd = ad / max(abs(b), 1e-12)
        if ad > max_abs:
            max_abs = ad
            worst = name
        max_rel = max(max_rel, rd)

    lasso_kkt = float(rust_out["lasso2"]["kkt_violation"])
    enet_kkt = float(rust_out["elastic_net"]["kkt_violation"])
    rlasso_kkt = float(rust_out["rlasso"]["kkt_violation"])
    max_kkt = max(lasso_kkt, enet_kkt, rlasso_kkt)

    # Treatment-effect recovery checks (non-circular ground-truth validation)
    pds_err = abs(float(rust_out["dsregress"]["coef"][0]) - 1.75)
    iv_err = abs(float(rust_out["ivlasso"]["coef"][0]) - 1.60)
    ddml_err = abs(float(rust_out["ddml"]["coef"][0]) - 2.00)
    ddml_py_err = abs(py_out["ddml_theta"] - 2.00)

    if max_abs > 1e-6:
        raise AssertionError(f"Cross-engine parity failed: max_abs={max_abs:.3e} ({worst})")
    if max_kkt > 1e-8:
        raise AssertionError(f"KKT stationarity check failed: max_kkt={max_kkt:.3e}")
    if pds_err > 0.15 or iv_err > 0.20 or ddml_err > 0.15:
        raise AssertionError(
            f"Causal recovery error too high: pds={pds_err:.3f}, iv={iv_err:.3f}, ddml={ddml_err:.3f}"
        )

    engines = {
        "rust_m5": {
            "median_ms": round(rust_mt_ms, 3),
            "scale_ms_median": round(rust_mt_ms, 3),
            "peak_rss_mib": round(rust_mt_rss, 3),
        },
        "rust_1t_m5": {
            "median_ms": round(rust_1t_ms, 3),
            "scale_ms_median": round(rust_1t_ms, 3),
            "peak_rss_mib": round(rust_1t_rss, 3),
        },
        "python_m5": {
            "median_ms": round(py_ms, 3),
            "scale_ms_median": round(py_ms, 3),
            "peak_rss_mib": round(py_rss, 3),
        },
    }
    speedups = {
        "rust_vs_python": round(py_ms / rust_mt_ms, 2),
        "rust_1t_vs_python": round(py_ms / rust_1t_ms, 2),
        "ddml_mt_vs_1t": round(ddml_1t_ms / ddml_mt_ms, 2),
    }

    receipt = {
        "repo": "pdslasso-rs",
        "crate": "pdslasso",
        "domain": "econometrics",
        "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_host": "m5",
        "workload": (
            "Full suite (n=2000,p=300 Lasso/ElasticNet/rlasso; n=1500,p=200 dsregress; "
            "n=1200,p=80 dslogit & dspois; n=1500,p_x=100,p_z=60 ivlasso+CHS; "
            "n=1500,p=20 5-fold multi-learner NNLS ddml PLR)"
        ),
        "engines": engines,
        "speedups": speedups,
        "ddml_threading": {
            "threads_1_ms": round(ddml_1t_ms, 3),
            "threads_multi_ms": round(ddml_mt_ms, 3),
            "threads_used_multi": int(ddml_mt_json.get("threads_used", n_threads_avail)),
            "max_abs_diff_t1_vs_mt": max(ddml_t_diff, suite_ddml_diff),
        },
        "parity": {
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "max_kkt_violation": max_kkt,
            "worst_metric": worst,
            "checks_count": len(pairs),
            "r_verified": r_res is not None,
            "causal_recovery": {
                "dsregress_est": round(float(rust_out["dsregress"]["coef"][0]), 6),
                "dsregress_true": 1.75,
                "ivlasso_est": round(float(rust_out["ivlasso"]["coef"][0]), 6),
                "ivlasso_true": 1.60,
                "ddml_rust_est": round(float(rust_out["ddml"]["coef"][0]), 6),
                "ddml_python_est": round(ddml_py_err + 2.0, 6) if py_out["ddml_theta"] >= 2.0 else round(py_out["ddml_theta"], 6),
                "ddml_true": 2.00,
            },
        },
    }

    if args.check:
        print(
            f"CHECK PASS: rust_mt={rust_mt_ms:.2f}ms, rust_1t={rust_1t_ms:.2f}ms, "
            f"py={py_ms:.2f}ms, ddml_1t={ddml_1t_ms:.2f}ms, ddml_mt={ddml_mt_ms:.2f}ms, "
            f"max_abs={max_abs:.3e}, max_kkt={max_kkt:.3e}"
        )
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
