"""Airfoil section generators.

Closed 2-D airfoil coordinate loops used for (a) blade-surface lofting and
(b) polar evaluation (NeuralFoil consumes raw coordinates directly).

Convention: Selig ordering — TE -> upper surface -> LE -> lower surface -> TE,
counter-clockwise, chord in [0, 1]. Loops are returned WITHOUT the duplicated
closing point (polygon is implicitly closed) so they can be lofted directly.
"""
from __future__ import annotations

import numpy as np


def naca4(code: str = "4412", n: int = 60) -> np.ndarray:
    """Closed-TE NACA 4-digit airfoil. Returns (2n-2, 2) unique points."""
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0

    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))          # cosine clustering at LE/TE
    # -0.1036 closes the trailing edge exactly
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    else:
        yc = np.where(x < p,
                      m / p**2 * (2 * p * x - x**2),
                      m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p,
                       2 * m / p**2 * (p - x),
                       2 * m / (1 - p)**2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)

    upper = np.stack([xu[::-1], yu[::-1]], axis=1)   # TE -> LE (n pts)
    lower = np.stack([xl, yl], axis=1)[1:-1]         # LE+1 -> TE-1 (n-2 pts)
    return np.vstack([upper, lower])                 # (2n-2, 2), unique pts


def load_dat(path: str, n: int | None = None) -> np.ndarray:
    """Load a Selig-format .dat coordinate file; optionally resample to n pts."""
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                try:
                    x, y = float(parts[0]), float(parts[1])
                except ValueError:
                    continue
                if -0.5 <= x <= 1.5:
                    rows.append((x, y))
    pts = np.array(rows)
    if pts.shape[0] < 10:
        raise ValueError(f"Could not parse airfoil coordinates from {path}")
    # drop duplicated closing point if present
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if n is not None:
        pts = resample_loop(pts, n)
    return pts


def resample_loop(pts: np.ndarray, n: int) -> np.ndarray:
    """Arc-length resample a closed loop to n unique points."""
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    si = np.linspace(0.0, s[-1], n + 1)[:-1]
    return np.stack([np.interp(si, s, closed[:, 0]),
                     np.interp(si, s, closed[:, 1])], axis=1)
