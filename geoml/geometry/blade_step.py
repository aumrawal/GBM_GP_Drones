"""Parameterised rotor blade -> true B-rep STEP file (OpenCASCADE).

This module builds an exact **B-rep solid** and writes a STEP (ISO 10303
AP214) file — analytic spline surfaces, explicit topology
(faces/edges/vertices), the CAD-native representation, openable in any
CAD package (SolidWorks, Fusion, FreeCAD, CATIA). An optional STL is
tessellated from the same solid for quick viewing / slicing / printing.

Pipeline:
    chord/twist distribution (UIUC parameterisation) + airfoil section
    -> resample distributions over the span
    -> place a pitched, scaled airfoil loop at each radial station
    -> interpolate each loop with a periodic B-spline wire (smooth section)
    -> BRepOffsetAPI_ThruSections lofts the wires into a solid
    -> STEPControl_Writer exports the B-rep
    -> BRepCheck + GProp validate the solid (closed, positive volume)

Coordinate frame: +z thrust/rotation axis, +y spanwise (radial), x chordwise.
Twist beta measured from the rotation plane, positive leading-edge-up,
pitch axis at quarter chord.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np

from .airfoils import naca4, load_dat, resample_loop

from OCP.gp import gp_Pnt
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.IFSelect import IFSelect_RetDone
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.StlAPI import StlAPI_Writer


@dataclass
class BladeParams:
    diameter: float                      # m
    r_R: np.ndarray                      # radial stations 0..1
    c_R: np.ndarray                      # chord / R
    beta_deg: np.ndarray                 # twist from rotation plane (deg)
    n_blades: int = 2
    airfoil: object = "4412"             # NACA code, .dat path, or (N,2) coords
    name: str = "blade"

    def section_coords(self, n_chord: int = 40) -> np.ndarray:
        if isinstance(self.airfoil, np.ndarray):
            return resample_loop(self.airfoil, 2 * n_chord - 2)
        if isinstance(self.airfoil, str) and self.airfoil.endswith(".dat"):
            return load_dat(self.airfoil, n=2 * n_chord - 2)
        return naca4(str(self.airfoil), n=n_chord)


def from_uiuc_geom(path: str, diameter_m: float, n_blades: int = 2,
                   airfoil: object = "4412", name: str | None = None) -> BladeParams:
    arr = np.loadtxt(path, skiprows=1)
    return BladeParams(
        diameter=diameter_m, r_R=arr[:, 0], c_R=arr[:, 1], beta_deg=arr[:, 2],
        n_blades=n_blades, airfoil=airfoil,
        name=name or os.path.basename(path).replace("_geom.txt", ""))


def _section_points(p: BladeParams, r: float, c_R: float, beta_deg: float,
                    sec2d: np.ndarray) -> np.ndarray:
    """3-D points of one airfoil section placed/pitched at radius r."""
    R = 0.5 * p.diameter
    s = (sec2d - np.array([0.25, 0.0])) * (c_R * R)   # metres, pitch axis @ c/4
    beta = np.deg2rad(beta_deg)
    x = s[:, 0] * np.cos(beta) + s[:, 1] * np.sin(beta)
    z = -s[:, 0] * np.sin(beta) + s[:, 1] * np.cos(beta)
    return np.stack([x, np.full(len(s), r * R), z], axis=1)


def _wire_from_points(pts: np.ndarray):
    """Closed periodic B-spline wire through a loop of 3-D points."""
    n = len(pts)
    harr = TColgp_HArray1OfPnt(1, n)
    for i in range(n):
        harr.SetValue(i + 1, gp_Pnt(float(pts[i, 0]), float(pts[i, 1]),
                                    float(pts[i, 2])))
    interp = GeomAPI_Interpolate(harr, True, 1e-6)    # periodic=True -> closed
    interp.Perform()
    curve = interp.Curve()
    edge = BRepBuilderAPI_MakeEdge(curve).Edge()
    return BRepBuilderAPI_MakeWire(edge).Wire()


def build_blade_solid(p: BladeParams, n_span: int = 24, n_chord: int = 40):
    """Loft pitched airfoil sections into a single B-rep solid (TopoDS_Shape)."""
    sec2d = p.section_coords(n_chord)
    r0 = float(np.clip(p.r_R.min(), 0.08, 0.5))
    rr = np.linspace(r0, min(float(p.r_R.max()), 0.999), n_span)
    cc = np.interp(rr, p.r_R, p.c_R)
    bb = np.interp(rr, p.r_R, p.beta_deg)

    loft = BRepOffsetAPI_ThruSections(True, False, 1e-6)  # solid=True, smooth
    for r, c, b in zip(rr, cc, bb):
        pts = _section_points(p, r, c, b, sec2d)
        loft.AddWire(_wire_from_points(pts))
    loft.Build()
    return loft.Shape()


def _write_step(shape, path: str) -> bool:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    return writer.Write(path) == IFSelect_RetDone


def _write_stl(shape, path: str, deflection: float = 2e-4) -> bool:
    """Tessellate the SAME B-rep solid and write a watertight STL.

    deflection is the chordal tolerance in metres (~0.2 mm) controlling how
    finely the analytic surfaces are faceted.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    BRepMesh_IncrementalMesh(shape, deflection, False, 0.5, True)
    writer = StlAPI_Writer()
    writer.ASCIIMode = False                  # binary STL (compact)
    return bool(writer.Write(shape, path))


def export_step(p: BladeParams, path: str, n_span: int = 24,
                n_chord: int = 40, also_stl: bool = True, also_step: bool = True,
                stl_deflection: float = 2e-4) -> dict:
    """Build the solid once, validate it, and write STEP and/or STL.

    Both files are derived from the exact same B-rep solid, so they describe
    identical geometry — STEP exact, STL faceted for quick viewing / slicing /
    printing. Set `also_step=False` for an STL-only export, or `also_stl=False`
    for STEP only. At least one format must be enabled. Returns a QA report.

    `path` is the STEP path; the STL path is the same stem with a .stl suffix.
    When `also_step=False`, `path` may be given with either a .step or .stl
    extension — only the STL is written.
    """
    if not (also_step or also_stl):
        raise ValueError("export_step: at least one of also_step / also_stl "
                         "must be True")
    shape = build_blade_solid(p, n_span, n_chord)

    valid = BRepCheck_Analyzer(shape).IsValid()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    volume = props.Mass()

    rep = {
        "format": "B-rep solid (STEP AP214 / STL tessellation)",
        "brep_valid": bool(valid),
        "volume_m3": float(volume),
        "n_sections": int(n_span),
        "n_section_pts": int(2 * n_chord - 2),
    }
    if also_step:
        rep["path"] = path
        rep["written"] = _write_step(shape, path)
    if also_stl:
        stl_path = os.path.splitext(path)[0] + ".stl"
        rep["stl_path"] = stl_path
        rep["stl_written"] = _write_stl(shape, stl_path, stl_deflection)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uiuc-geom", default=None, help="UIUC *_geom.txt file")
    ap.add_argument("--diameter-in", type=float, default=11.0)
    ap.add_argument("--airfoil", default="4412")
    ap.add_argument("--n-blades", type=int, default=2)
    ap.add_argument("--out", default="outputs/blade.step")
    ap.add_argument("--format", choices=["step", "stl", "both"], default="both",
                    help="which geometry file(s) to write")
    args = ap.parse_args()

    if args.uiuc_geom:
        p = from_uiuc_geom(args.uiuc_geom, args.diameter_in * 0.0254,
                           n_blades=args.n_blades, airfoil=args.airfoil)
    else:
        p = BladeParams(
            diameter=args.diameter_in * 0.0254,
            r_R=np.array([0.15, 0.3, 0.5, 0.7, 0.9, 1.0]),
            c_R=np.array([0.13, 0.16, 0.15, 0.13, 0.10, 0.06]),
            beta_deg=np.array([28.0, 24.0, 18.0, 14.0, 11.0, 10.0]),
            n_blades=args.n_blades, airfoil=args.airfoil, name="demo")
    print(export_step(p, args.out,
                      also_step=args.format in ("step", "both"),
                      also_stl=args.format in ("stl", "both")))


if __name__ == "__main__":
    main()
