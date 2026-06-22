# GeoML_Drone — UIUC-only GBM+GP inverse design → STEP blade

A single clean pipeline from drone mission requirements to a manufacturable
rotor blade: **measured UIUC data only**, a **gradient-boosted (GBM)**
performance model, a **Gaussian-Process (GP) layer** that puts calibrated error
ranges on every prediction, and a mission-driven inverse design that emits the
chosen rotor blade as a true **B-rep STEP file** (with an optional STL).

```
mission requirements ──▶ GBM+GP surrogate (UIUC) ──▶ blade geometry ──▶ STEP B-rep
                              │                            │
                         ± GP error band            apcsf_11x4.7 ×2.03, etc.
```

Design choices in brief: training data is the UIUC measured database only (no
synthetic or simulated rows); the performance model is a GBM mean with a
Gaussian-Process residual layer for coverage-calibrated σ(x) error bands; and
geometry is exported as an exact STEP B-rep solid (OpenCASCADE), with an
optional faceted STL tessellated from the same solid.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Train + validate the GBM+GP surrogate (split by UNSEEN propeller)
python -m geoml.train
#   → runs/surrogate_gbmgp.joblib, outputs/metrics.json, parity.png, eta_bands.png

# 2. THE PRODUCT — mission → blade geometry + STEP (and STL) file
python -m geoml.product.sizer --payload 2.0 --hover-min 25 --rotors 4
#   → console design sheet, outputs/design_*.json,
#     outputs/design_*.step (exact B-rep) + outputs/design_*.stl (faceted)
#   --format {step,stl,both}   choose which geometry file(s) to write (default both)

# 3. Export any UIUC blade to STEP directly
python -m geoml.geometry.blade_step --uiuc-geom path/to/apce_11x5.5_geom.txt \
    --diameter-in 11 --out outputs/apce_11x5.5.step
```

## The two model layers

**Layer 1 — GBM.** `HistGradientBoostingRegressor` predicts the static thrust
and power coefficients `CT`, `CP` from the blade's 8-station chord/twist
distribution plus diameter, pitch/diameter and operating point (advance ratio,
Reynolds at 0.75R). Tabular GBMs are the right model for ~12k rows of
parameterised geometry.

**Layer 2 — GP error range.** A Gaussian Process is fit on the GBM *residuals*
over a held-out calibration set of propellers the GBM never trained on. The GP
gives a smooth, heteroscedastic standard deviation σ(x): a small residual-mean
correction plus a predictive variance. A single scale factor is calibrated so
the resulting band reaches ~90 % group-level coverage on unseen propellers.
Every prediction therefore carries an honest ± error range —
`CT_lo/CT_hi`, `CP_lo/CP_hi`, and the power band in the design sheet.

## Validation (scored only on propellers never seen in training)

| target | R² | MAE | 90 % band coverage |
|---|---|---|---|
| CT | 0.888 | 0.011 | 0.86 |
| CP | 0.833 | 0.008 | 0.89 |

27 unseen propellers / 2,361 measured points. See `outputs/parity.png`
(prediction vs measurement with GP error bars) and `outputs/eta_bands.png`
(efficiency–J overlays with the GP 90 % band).

## How the inverse design uses the bands

The sizer iterates a mass-closure loop (MTOW = payload + battery + motors +
frame). At each step it scans a library of real UIUC blades, scaled in
diameter and swept over RPM; the surrogate scores every candidate. Thrust
feasibility uses the **GP lower bound** on CT (conservative) and battery
sizing uses the **GP upper bound** on CP (pessimistic), so the design is
robust to the model's own stated uncertainty. The cheapest-power feasible
blade wins and is exported to STEP.

## STEP (B-rep) export

`geoml/geometry/blade_step.py` builds an exact solid, not a mesh: each pitched,
scaled airfoil section is interpolated by a periodic B-spline wire, the wires
are lofted with `BRepOffsetAPI_ThruSections`, and the solid is written as STEP
AP214 via `STEPControl_Writer`. Each export is validated with
`BRepCheck_Analyzer` (topologically valid) and `GProp` (positive volume), and
the file opens in any CAD package. STEP carries analytic surfaces and explicit
topology (faces/edges/vertices) — the CAD-native representation that B-rep
geometric-deep-learning methods (UV-Net, BRepNet) consume directly, unlike a
tessellated STL.

A companion **STL** (`design_*.stl`) is tessellated from the *same* solid
(`BRepMesh_IncrementalMesh` at ~0.2 mm chordal tolerance → binary STL) so you
also get a mesh for quick viewing, slicing or 3-D printing. Both files describe
identical geometry; STEP is exact, STL is faceted. Choose formats with the
sizer's `--format {step,stl,both}` flag (or the standalone exporter's), or
call `export_step(..., also_step=False)` for STL-only / `also_stl=False` for
STEP-only.

## Layout

| Path | What |
|---|---|
| `geoml/models/surrogate.py` | GBM mean + GP residual error model |
| `geoml/train.py` | train + unseen-prop validation, metrics, plots |
| `geoml/geometry/blade_step.py` | blade → B-rep STEP (OpenCASCADE loft) |
| `geoml/geometry/airfoils.py` | NACA-4 / .dat airfoil section generators |
| `geoml/product/sizer.py` | mission → blade geometry + STEP |
| `data/uiuc_ml.csv`, `data/uiuc_geom.csv` | UIUC measured tables |

## Future directions

The current pipeline is deliberately compact — measured data, a GBM, a GP
band, and an exact STEP solid. Natural extensions:

- **AeroForge direction — a mesh-native GDL surrogate.** Grow beyond tabular
  CT/CP regression into a geometric-deep-learning model that learns directly on
  the blade surface. Tessellate the STEP solid (or sample its UV surfaces) into
  a graph/mesh and train a gauge-equivariant mesh CNN (GEM-CNN) or a B-rep
  network (UV-Net / BRepNet) to predict per-surface fields — pressure, sectional
  loading, wall shear — rather than just integrated coefficients. The exact
  B-rep export here is the right substrate for this: analytic surfaces and
  explicit topology feed CAD-native GDL methods without meshing error.
- **Higher-fidelity labels.** Augment the UIUC measurements with BEMT/CFD runs
  to densify the design space and de-bias the GP bands in extrapolated regions
  (large diameter scales currently flagged in the design notes).
- **Multi-objective / full-rotor design.** Optimise efficiency, noise and mass
  jointly, and loft all blades plus a hub into a single watertight assembly.
- **Active learning with the GP.** Use the GP variance to choose which new
  geometries to measure or simulate next, tightening the bands where the model
  is least certain.

## Data citation
J.B. Brandt, R.W. Deters, G.K. Ananda, O.D. Dantsker, and M.S. Selig,
*UIUC Propeller Database, Vols 1–4*, University of Illinois at Urbana-Champaign,
https://m-selig.ae.illinois.edu/props/propDB.html
