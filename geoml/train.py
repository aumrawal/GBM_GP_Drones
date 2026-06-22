"""Train + validate the GBM+GP surrogate on UIUC-measured data ONLY.

Honest evaluation: split by PROPELLER (GroupShuffleSplit), never by row, so
the model and its GP error bands are scored only on props it never saw.

    python -m geoml.train
        -> runs/surrogate_gbmgp.joblib
        -> outputs/metrics.json
        -> outputs/parity.png        (pred vs measured CT/CP w/ GP error bars)
        -> outputs/eta_bands.png     (eta-J overlays with GP 90% bands)
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .models.surrogate import GBMGPSurrogate, evaluate, metrics_to_json

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_CSV = os.path.join(REPO, "data", "uiuc_ml.csv")
RUNS = os.path.join(REPO, "runs")
OUT = os.path.join(REPO, "outputs")


def main():
    df = pd.read_csv(ML_CSV)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(df, groups=df["prop"]))
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    print(f"train: {len(tr)} rows / {tr['prop'].nunique()} props | "
          f"test: {len(te)} rows / {te['prop'].nunique()} UNSEEN props")

    surr = GBMGPSurrogate().fit(tr)
    rep = {"train": evaluate(surr, tr), "test_unseen_props": evaluate(surr, te)}
    print(json.dumps(rep["test_unseen_props"], indent=2))

    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    surr.save(os.path.join(RUNS, "surrogate_gbmgp.joblib"))
    metrics_to_json(rep, os.path.join(OUT, "metrics.json"))

    pred = surr.predict(te)

    # parity with GP error bars
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, t in zip(axes, TARGETS_PLOT):
        ax.errorbar(te[t], pred[t], yerr=1.6448 * pred[f"{t}_sigma"],
                    fmt="o", ms=3, alpha=0.30, lw=0.5, ecolor="C0",
                    elinewidth=0.4, capsize=0)
        lim = [0, max(te[t].max(), pred[t].max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel(f"measured {t}")
        ax.set_ylabel(f"predicted {t} (+/- GP 90%)")
        ax.set_title(f"{t} — unseen props "
                     f"(R2={rep['test_unseen_props'][t]['R2']:.3f}, "
                     f"cov={rep['test_unseen_props'][t]['coverage_90pct_band']:.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "parity.png"), dpi=150)

    # eta-J overlay for the 2 test props with the most advance-ratio rows
    adv = te[te["J"] > 0.05]
    picks = adv["prop"].value_counts().index[:2]
    fig, axes = plt.subplots(1, len(picks), figsize=(5.4 * len(picks), 4.2),
                             squeeze=False)
    for ax, prop in zip(axes[0], picks):
        rows = adv[adv["prop"] == prop].sort_values("J")
        rpm_main = rows["rpm"].mode().iloc[0]
        rows = rows[rows["rpm"] == rpm_main]
        p = surr.predict(rows)
        eta_lo = rows["J"] * p["CT_lo"] / np.maximum(p["CP_hi"], 1e-4)
        eta_hi = rows["J"] * p["CT_hi"] / np.maximum(p["CP_lo"], 1e-4)
        ax.fill_between(rows["J"], eta_lo, eta_hi, alpha=0.25, label="GP 90% band")
        ax.plot(rows["J"], p["eta"], "-", label="GBM+GP")
        ax.plot(rows["J"], rows["eta"], "o", ms=4, label="wind tunnel")
        ax.set_xlabel("advance ratio J")
        ax.set_ylabel("efficiency eta")
        ax.set_ylim(0, 0.9)
        ax.set_title(f"{prop} @ {int(rpm_main)} RPM (never seen)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eta_bands.png"), dpi=150)
    print(f"saved model + plots. test props: {list(te['prop'].unique()[:8])} ...")


TARGETS_PLOT = ["CT", "CP"]


if __name__ == "__main__":
    main()
