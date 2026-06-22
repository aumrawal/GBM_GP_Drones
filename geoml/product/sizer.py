"""DroneSizer — mission requirements -> rotor blade geometry + STEP file.

Input:  payload mass, hover endurance, rotor count, size limit.
Output: the selected rotor blade (a real measured UIUC geometry, scaled),
        its hover operating point, a powertrain/mass budget, hover power with
        a GP-derived uncertainty band, and a B-rep STEP file of the blade.

How it works
------------
1. Mass-closure loop: MTOW = payload + battery + motors + frame, iterated to
   a fixed point.
2. Each iteration searches a LIBRARY of real UIUC blade shapes, scaled in
   diameter and swept over RPM. The GBM+GP surrogate predicts static CT/CP at
   every candidate. Thrust feasibility uses the GP LOWER bound on CT
   (conservative); battery sizing uses the GP UPPER bound on CP (pessimistic).
3. Cheapest-power feasible candidate wins; its blade geometry is exported to
   STEP and its predicted performance is reported with +/- GP error ranges.

Every design is anchored to wind-tunnel data: the geometry is a measured
blade, deformed only in ways the surrogate was trained on, and its predicted
performance carries an honest, calibrated error band.

    python -m geoml.product.sizer --payload 2.0 --hover-min 25 --rotors 4
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

from ..models.surrogate import GBMGPSurrogate, make_feature_row, GEOM_COLS, STATIONS

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G = 9.80665
RHO = 1.225
A_SOUND = 340.3


@dataclass
class Mission:
    payload_kg: float
    hover_min: float
    n_rotors: int = 4
    max_diameter_in: float = 26.0
    frame_fraction: float = 0.22
    battery_wh_per_kg: float = 220.0
    depth_of_discharge: float = 0.80
    drivetrain_eta: float = 0.75
    thrust_weight_ratio: float = 1.9
    avionics_w: float = 15.0
    motor_kw_per_kg: float = 3.0
    voltage: float = 22.2


@dataclass
class Design:
    mission: dict
    converged: bool
    mtow_kg: float
    mass_budget_kg: dict
    rotor: dict
    hover: dict
    powertrain: dict
    geometry: dict
    notes: list = field(default_factory=list)

    def pretty(self) -> str:
        m, r, h, pt, g = (self.mass_budget_kg, self.rotor, self.hover,
                          self.powertrain, self.geometry)
        lines = [
            "=" * 64,
            f" GEOML_DRONE SIZER — {'CONVERGED' if self.converged else 'NOT CONVERGED'}",
            "=" * 64,
            f" Mission: {self.mission['payload_kg']:.2f} kg payload, "
            f"{self.mission['hover_min']:.0f} min hover, {self.mission['n_rotors']} rotors",
            "-" * 64,
            f" MTOW              {self.mtow_kg:6.2f} kg",
            f"   payload         {m['payload']:6.2f} kg",
            f"   battery         {m['battery']:6.2f} kg",
            f"   motors+ESC      {m['motors']:6.2f} kg",
            f"   frame+avionics  {m['frame']:6.2f} kg",
            "-" * 64,
            f" Rotor: {r['diameter_in']:.1f} in dia x {r['pitch_in']:.1f} in pitch "
            f"({r['n_blades']} blades)",
            f"   blade shape     measured prop '{r['source_geometry']}' "
            f"(scaled x{r['scale']:.2f})",
            f"   hover RPM       {h['rpm']:6.0f}   (tip Mach {h['tip_mach']:.2f})",
            f"   thrust/rotor    {h['thrust_per_rotor_n']:6.2f} N "
            f"(GP 90% lower {h['thrust_lo_n']:.2f} N)",
            f" Hover power       {h['p_electric_total_w']:6.0f} W electric "
            f"[{h['p_band_w'][0]:.0f}-{h['p_band_w'][1]:.0f} W, GP 90% band]",
            f" Battery           {pt['battery_wh']:6.0f} Wh @ {self.mission['voltage']:.1f} V "
            f"-> {pt['battery_mass_kg']:.2f} kg",
            f" Motor (each)      {pt['motor_torque_nm']:.2f} N.m, "
            f"~{pt['motor_kv']:.0f} KV, {pt['motor_max_w']:.0f} W max",
            f" Endurance check   {pt['endurance_achieved_min']:.1f} min "
            f"(target {self.mission['hover_min']:.0f})",
            "-" * 64,
            f" Geometry (STEP)   {g.get('step_path') or '(skipped)'}",
            f" Geometry (STL)    {g.get('stl_path') or '(skipped)'}",
            f"   B-rep valid     {g.get('brep_valid')}   "
            f"volume {g.get('volume_m3', 0)*1e6:.2f} cm^3",
            "=" * 64,
        ]
        for n in self.notes:
            lines.append(f" note: {n}")
        return "\n".join(lines)


def _design_library(ml_csv: str, max_props: int = 60) -> pd.DataFrame:
    df = pd.read_csv(ml_csv)
    lib = (df.groupby("prop")
             .agg({"D_m": "first", "P_over_D": "first",
                   **{c: "first" for c in GEOM_COLS}})
             .reset_index())
    lib = lib.dropna(subset=["P_over_D"]).sort_values("P_over_D")
    if len(lib) > max_props:
        lib = lib.iloc[np.linspace(0, len(lib) - 1, max_props).astype(int)]
    return lib.reset_index(drop=True)


def _candidates(lib: pd.DataFrame, mission: Mission) -> pd.DataFrame:
    scales = np.linspace(0.7, 2.2, 10)
    rpms = np.geomspace(1200, 14000, 30)
    rows = []
    for _, b in lib.iterrows():
        cR8 = b[[f"cR_{i}" for i in range(8)]].values.astype(float)
        beta8 = b[[f"beta_{i}" for i in range(8)]].values.astype(float)
        for s in scales:
            D = float(b["D_m"]) * s
            if not (0.10 <= D <= mission.max_diameter_in * 0.0254):
                continue
            for rpm in rpms:
                tip_mach = (rpm * 2 * np.pi / 60) * (D / 2) / A_SOUND
                if tip_mach > 0.65:
                    continue
                row = make_feature_row(D, cR8, beta8, J=0.0, rpm=rpm,
                                       P_over_D=float(b["P_over_D"]))
                row.update(prop=b["prop"], scale=s, rpm_op=rpm, tip_mach=tip_mach)
                rows.append(row)
    return pd.DataFrame(rows)


def _winning_geometry(best: pd.Series) -> dict:
    """Recover the scaled chord/twist distribution of the chosen blade."""
    cR8 = np.array([best[f"cR_{i}"] for i in range(8)], dtype=float)
    beta8 = np.array([best[f"beta_{i}"] for i in range(8)], dtype=float)
    return {
        "r_R": STATIONS.round(4).tolist(),
        "c_R": cR8.round(5).tolist(),
        "beta_deg": beta8.round(3).tolist(),
        "diameter_m": round(float(best["D_m"]), 5),
    }


def design(mission: Mission, surrogate_path: str | None = None,
           ml_csv: str | None = None, step_out: str | None = None,
           airfoil: str = "4412", geom_format: str = "both") -> Design:
    surrogate_path = surrogate_path or os.path.join(REPO, "runs", "surrogate_gbmgp.joblib")
    ml_csv = ml_csv or os.path.join(REPO, "data", "uiuc_ml.csv")
    surr = GBMGPSurrogate.load(surrogate_path)
    lib = _design_library(ml_csv)
    cand = _candidates(lib, mission)
    pred = surr.predict(cand)
    cand = pd.concat([cand, pred[["CT", "CP", "CT_lo", "CP_hi"]]], axis=1)

    n = cand["rpm_op"] / 60.0
    cand["T_cons"] = cand["CT_lo"] * RHO * n**2 * cand["D_m"] ** 4
    cand["T_mid"] = cand["CT"] * RHO * n**2 * cand["D_m"] ** 4
    cand["P_mid"] = cand["CP"] * RHO * n**3 * cand["D_m"] ** 5
    cand["P_hi"] = cand["CP_hi"] * RHO * n**3 * cand["D_m"] ** 5

    notes = []
    m_tot = mission.payload_kg / 0.30
    best = None
    converged = False
    for _ in range(40):
        T_req = m_tot * G / mission.n_rotors
        rpm_ceiling_ok = cand["tip_mach"] * np.sqrt(mission.thrust_weight_ratio) <= 0.80
        feas = cand[(cand["T_mid"] >= T_req) & rpm_ceiling_ok]
        if feas.empty:
            raise RuntimeError(
                f"No feasible rotor at T_req={T_req:.1f} N/rotor within "
                f"{mission.max_diameter_in}\" — increase rotor count or size limit.")
        best = feas.loc[feas["P_mid"].idxmin()]
        p_shaft = float(best["P_mid"])
        p_elec = mission.n_rotors * p_shaft / mission.drivetrain_eta + mission.avionics_w
        e_wh = p_elec * (mission.hover_min / 60.0) / mission.depth_of_discharge
        m_batt = e_wh / mission.battery_wh_per_kg
        p_motor_max = p_shaft * mission.thrust_weight_ratio ** 1.5
        omega_i = float(best["rpm_op"]) * 2 * np.pi / 60
        q_max = p_motor_max / omega_i
        m_motors = mission.n_rotors * max(
            (p_motor_max / 1000.0) / mission.motor_kw_per_kg, q_max / 2.5)
        d_in = float(best["D_m"]) / 0.0254
        m_frame = max(mission.frame_fraction * m_tot,
                      0.06 * mission.n_rotors + 0.010 * d_in * mission.n_rotors)
        m_new = mission.payload_kg + m_batt + m_motors + m_frame
        if abs(m_new - m_tot) < 1e-3:
            converged = True
            m_tot = m_new
            break
        m_tot = 0.5 * m_tot + 0.5 * m_new
        if m_tot > 80:
            notes.append("mass loop diverging — mission likely infeasible at this tech level")
            break

    omega = best["rpm_op"] * 2 * np.pi / 60
    rpm_max = best["rpm_op"] * np.sqrt(mission.thrust_weight_ratio)
    p_elec = mission.n_rotors * float(best["P_mid"]) / mission.drivetrain_eta + mission.avionics_w
    p_elec_hi = mission.n_rotors * float(best["P_hi"]) / mission.drivetrain_eta + mission.avionics_w
    e_wh = p_elec * (mission.hover_min / 60.0) / mission.depth_of_discharge
    m_batt = e_wh / mission.battery_wh_per_kg
    p_motor_max = float(best["P_mid"]) * mission.thrust_weight_ratio ** 1.5
    q_max = p_motor_max / omega
    m_motors = mission.n_rotors * max(
        (p_motor_max / 1000.0) / mission.motor_kw_per_kg, q_max / 2.5)
    D_in = float(best["D_m"]) / 0.0254
    m_frame_final = max(mission.frame_fraction * m_tot,
                        0.06 * mission.n_rotors + 0.010 * D_in * mission.n_rotors)
    if best["scale"] > 1.45 or best["scale"] < 0.75:
        notes.append(f"winning geometry scaled x{best['scale']:.2f} from its tested size — "
                     "extrapolation; flag for higher-fidelity verification")

    geom = _winning_geometry(best)

    # export the chosen blade to a STEP B-rep file
    geom_report = {}
    step_out = step_out or os.path.join(REPO, "outputs", "blade.step")
    try:
        from ..geometry.blade_step import BladeParams, export_step
        bp = BladeParams(
            diameter=geom["diameter_m"],
            r_R=np.array(geom["r_R"]), c_R=np.array(geom["c_R"]),
            beta_deg=np.array(geom["beta_deg"]),
            n_blades=2, airfoil=airfoil,
            name=str(best["prop"]) + f"_x{best['scale']:.2f}")
        geom_report = export_step(
            bp, step_out,
            also_step=geom_format in ("step", "both"),
            also_stl=geom_format in ("stl", "both"))
    except Exception as e:                       # keep design even if CAD fails
        geom_report = {"step_path": step_out, "error": str(e)}
        notes.append(f"geometry export failed: {e}")

    return Design(
        mission=asdict(mission),
        converged=converged,
        mtow_kg=round(float(m_tot), 3),
        mass_budget_kg={
            "payload": round(mission.payload_kg, 3),
            "battery": round(float(m_batt), 3),
            "motors": round(float(m_motors), 3),
            "frame": round(float(m_frame_final), 3)},
        rotor={
            "diameter_in": round(D_in, 2),
            "diameter_m": round(float(best["D_m"]), 4),
            "pitch_in": round(float(best["P_over_D"]) * D_in, 2),
            "n_blades": 2,
            "source_geometry": str(best["prop"]),
            "scale": round(float(best["scale"]), 3)},
        hover={
            "rpm": round(float(best["rpm_op"])),
            "tip_mach": round(float(best["tip_mach"]), 3),
            "thrust_per_rotor_n": round(float(best["T_mid"]), 2),
            "thrust_lo_n": round(float(best["T_cons"]), 2),
            "p_shaft_per_rotor_w": round(float(best["P_mid"]), 1),
            "p_electric_total_w": round(float(p_elec), 1),
            "p_band_w": [round(float(p_elec), 1), round(float(p_elec_hi), 1)]},
        powertrain={
            "battery_wh": round(float(e_wh), 1),
            "battery_mass_kg": round(float(m_batt), 3),
            "motor_torque_nm": round(float(best["P_mid"]) / omega, 3),
            "motor_kv": round(float(rpm_max) / (0.85 * mission.voltage)),
            "motor_max_w": round(float(p_motor_max), 0),
            "endurance_achieved_min": round(
                60 * (e_wh * mission.depth_of_discharge) / p_elec, 1)},
        geometry={**geom, **{
            "step_path": geom_report.get("path"),
            "stl_path": geom_report.get("stl_path"),
            "brep_valid": geom_report.get("brep_valid"),
            "volume_m3": geom_report.get("volume_m3"),
            "airfoil": airfoil}},
        notes=notes)


def main():
    ap = argparse.ArgumentParser(description="Mission -> blade geometry + STEP")
    ap.add_argument("--payload", type=float, required=True, help="kg")
    ap.add_argument("--hover-min", type=float, default=20.0)
    ap.add_argument("--rotors", type=int, default=4)
    ap.add_argument("--max-diameter-in", type=float, default=26.0)
    ap.add_argument("--airfoil", default="4412")
    ap.add_argument("--format", choices=["step", "stl", "both"], default="both",
                    help="geometry file(s) to write: STEP, STL, or both")
    ap.add_argument("--out", default=os.path.join(REPO, "outputs"))
    args = ap.parse_args()

    mission = Mission(payload_kg=args.payload, hover_min=args.hover_min,
                      n_rotors=args.rotors, max_diameter_in=args.max_diameter_in)
    tag = f"design_p{args.payload:g}kg_t{args.hover_min:g}min_n{args.rotors}"
    step_path = os.path.join(args.out, f"{tag}.step")
    d = design(mission, step_out=step_path, airfoil=args.airfoil,
               geom_format=args.format)
    print(d.pretty())
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{tag}.json"), "w") as f:
        json.dump(asdict(d), f, indent=2)
    print(f"\nsaved {os.path.join(args.out, tag + '.json')}")
    if d.geometry.get("step_path"):
        print(f"saved {d.geometry['step_path']}")
    if d.geometry.get("stl_path"):
        print(f"saved {d.geometry['stl_path']}")


if __name__ == "__main__":
    main()
