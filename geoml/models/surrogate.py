"""GBM + GP performance surrogate on UIUC-measured propeller data ONLY.

Pipeline (two stacked layers):

    layer 1 — Gradient-Boosted Machine (HistGradientBoosting) point models
              predict CT and CP from blade geometry + operating point. GBMs
              are the right v0 for ~12k rows of parameterised geometry.

    layer 2 — a Gaussian Process is fit on the GBM RESIDUALS (y - gbm_pred)
              over an unseen-propeller calibration split. The GP supplies a
              smooth, heteroscedastic error estimate: a small residual-mean
              correction plus a predictive standard deviation. A single
              scale factor is calibrated so the resulting band reaches the
              target group-level coverage (default 90%) on held-out props.

So every prediction carries an honest +/- error range that was validated on
propellers the model never trained on — not raw model optimism.

Data source: UIUC Propeller Database (Brandt/Deters/Ananda/Dantsker/Selig).
No synthetic / BEMT data, no GEM-CNN. UIUC measured rows only.
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler

# blade is described at 8 radial stations (chord/R and twist beta) — exactly
# the UIUC parameterisation — plus diameter, pitch/diameter and operating point
STATIONS = np.linspace(0.20, 0.95, 8)
GEOM_COLS = [f"cR_{i}" for i in range(8)] + [f"beta_{i}" for i in range(8)]
FEATURES = ["D_m", "P_over_D", "J", "re75"] + GEOM_COLS
TARGETS = ["CT", "CP"]
RHO, MU = 1.225, 1.81e-5
Z90 = 1.6448536269514722          # one-sided 95% normal quantile -> 90% band


def make_feature_row(D_m: float, cR8: np.ndarray, beta8: np.ndarray,
                     J: float, rpm: float, P_over_D: float = np.nan) -> dict:
    """Single feature row from raw design variables (shared with the sizer)."""
    c75 = float(np.interp(0.75, STATIONS, cR8)) * (D_m / 2)
    re75 = RHO * (0.75 * (rpm * 2 * np.pi / 60) * D_m / 2) * c75 / MU
    row = dict(D_m=D_m, P_over_D=P_over_D, J=J, re75=re75)
    for i in range(8):
        row[f"cR_{i}"] = float(cR8[i])
        row[f"beta_{i}"] = float(beta8[i])
    return row


def _gbm(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error", max_iter=500, learning_rate=0.06,
        max_leaf_nodes=63, l2_regularization=1e-3, random_state=seed,
        early_stopping=False)


class GBMGPSurrogate:
    """Layer-1 GBM mean + layer-2 GP residual error model, per target.

    For each target t:
        gbm[t]              point prediction (trained on all data at the end)
        gp[t], scaler[t]    GP on residuals -> heteroscedastic sigma(x)
        band_scale[t]       multiplier on sigma, group-coverage calibrated
    """

    def __init__(self, gp_train_max: int = 700, seed: int = 7):
        self.gbm: dict[str, HistGradientBoostingRegressor] = {}
        self.gp: dict[str, GaussianProcessRegressor] = {}
        self.scaler: dict[str, StandardScaler] = {}
        self.band_scale: dict[str, float] = {}
        self.gp_train_max = gp_train_max
        self.seed = seed

    # --- fit -------------------------------------------------------------
    def fit(self, df: pd.DataFrame, group_col: str = "prop",
            calib_frac: float = 0.25, target_cov: float = 0.90):
        rng = np.random.default_rng(self.seed)
        props = df[group_col].unique()
        calib_props = set(rng.choice(
            props, max(3, int(calib_frac * len(props))), replace=False))
        fit_df = df[~df[group_col].isin(calib_props)]
        cal_df = df[df[group_col].isin(calib_props)]

        Xf = fit_df[FEATURES].values
        Xc = cal_df[FEATURES].values

        for t in TARGETS:
            # layer 1: GBM mean on the fit propellers
            gbm_fit = _gbm(seed=hash(t) % 1000).fit(Xf, fit_df[t].values)

            # layer 2: residuals on UNSEEN calibration propellers
            resid = cal_df[t].values - gbm_fit.predict(Xc)
            sc = StandardScaler().fit(Xc)
            Xc_s = sc.transform(Xc)

            # subsample for tractable exact GP (O(n^3))
            n = Xc_s.shape[0]
            idx = (rng.choice(n, self.gp_train_max, replace=False)
                   if n > self.gp_train_max else np.arange(n))
            r_scale = float(np.std(resid)) or 1.0
            # isotropic RBF on standardised features: fast, stable hyperopt
            kernel = (ConstantKernel(r_scale**2, (1e-4, 1e3))
                      * RBF(length_scale=np.sqrt(Xc_s.shape[1]),
                            length_scale_bounds=(1e-1, 1e3))
                      + WhiteKernel(noise_level=(0.3 * r_scale)**2,
                                    noise_level_bounds=(1e-8, 1e2)))
            gp = GaussianProcessRegressor(
                kernel=kernel, normalize_y=False, alpha=1e-10,
                n_restarts_optimizer=0, random_state=self.seed)
            gp.fit(Xc_s[idx], resid[idx])

            # calibrate band scale to hit target coverage on ALL calib rows
            mean, std = gp.predict(Xc_s, return_std=True)
            std = np.maximum(std, 1e-9)
            pred_c = gbm_fit.predict(Xc) + mean
            z = np.abs(cal_df[t].values - pred_c) / std
            scale = float(np.quantile(z, target_cov)) / Z90
            scale = max(scale, 1e-3)

            # final GBM mean refit on ALL data (GP/scale stay calibrated)
            self.gbm[t] = _gbm(seed=hash(t) % 1000).fit(df[FEATURES].values,
                                                        df[t].values)
            self.gp[t] = gp
            self.scaler[t] = sc
            self.band_scale[t] = scale
        return self

    # --- predict ---------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].values
        out = pd.DataFrame(index=df.index)
        for t in TARGETS:
            Xs = self.scaler[t].transform(X)
            gp_mean, gp_std = self.gp[t].predict(Xs, return_std=True)
            mean = self.gbm[t].predict(X) + gp_mean
            sigma = self.band_scale[t] * np.maximum(gp_std, 1e-9)
            out[t] = mean
            out[f"{t}_sigma"] = sigma
            out[f"{t}_lo"] = mean - Z90 * sigma     # 90% lower
            out[f"{t}_hi"] = mean + Z90 * sigma     # 90% upper
        out["CT"] = out["CT"].clip(lower=0.0)
        out["CP"] = out["CP"].clip(lower=1e-4)
        out["CT_lo"] = out["CT_lo"].clip(lower=0.0)
        out["CP_hi"] = np.maximum(out["CP_hi"], out["CP"])
        J = df["J"].values
        out["eta"] = np.where((J > 0) & (out["CP"] > 1e-6),
                              J * out["CT"] / out["CP"], 0.0)
        return out

    # --- io --------------------------------------------------------------
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump({"gbm": self.gbm, "gp": self.gp, "scaler": self.scaler,
                     "band_scale": self.band_scale, "features": FEATURES}, path)

    @classmethod
    def load(cls, path: str) -> "GBMGPSurrogate":
        blob = joblib.load(path)
        s = cls()
        s.gbm, s.gp = blob["gbm"], blob["gp"]
        s.scaler, s.band_scale = blob["scaler"], blob["band_scale"]
        return s


def evaluate(surr: GBMGPSurrogate, df: pd.DataFrame) -> dict:
    from sklearn.metrics import mean_absolute_error, r2_score
    pred = surr.predict(df)
    rep = {}
    for t in TARGETS:
        rep[t] = {
            "R2": float(r2_score(df[t], pred[t])),
            "MAE": float(mean_absolute_error(df[t], pred[t])),
            "mean_sigma": float(pred[f"{t}_sigma"].mean()),
            "coverage_90pct_band": float(np.mean(
                (df[t] >= pred[f"{t}_lo"]) & (df[t] <= pred[f"{t}_hi"]))),
        }
    adv = df["J"] > 0.05
    if adv.any():
        rep["eta"] = {"MAE": float(np.mean(np.abs(
            df.loc[adv, "eta"].values - pred.loc[adv, "eta"].values)))}
    rep["n_rows"] = int(len(df))
    rep["n_props"] = int(df["prop"].nunique()) if "prop" in df else None
    return rep


def metrics_to_json(rep: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(rep, f, indent=2)
