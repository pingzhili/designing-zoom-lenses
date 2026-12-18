"""
Export solved `PhysicalZoomPrescription` objects to:
  1. Standardized JSON prescription format (lossless reload into frozen M0 `evaluator.py`)
  2. Multi-configuration Zemax OpticStudio `.zmx` text format (with MCE zoom gaps + stop radii)
  3. Optiland `.json` format (per-anchor optical prescription for independent verification)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from evaluator import PhysicalZoomPrescription, ZoomSpec, EVAL_WAVELENGTHS_UM


def prescription_to_dict(presc: PhysicalZoomPrescription) -> dict[str, Any]:
    return {
        "curvs": [float(v) for v in presc.curvs],
        "thicks_base": [float(v) for v in presc.thicks_base],
        "conics": [float(v) for v in presc.conics],
        "a4s": [float(v) for v in presc.a4s],
        "a6s": [float(v) for v in presc.a6s],
        "a8s": [float(v) for v in presc.a8s],
        "glasses": list(presc.glasses),
        "glass_catalogs": list(presc.glass_catalogs),
        "stop_idx": int(presc.stop_idx),
        "semi_diams": [float(v) for v in presc.semi_diams],
        "zoom_gap_indices": [int(i) for i in presc.zoom_gap_indices],
        "cam_knots_t": [float(v) for v in presc.cam_knots_t],
        "cam_gaps_mm": [[float(v) for v in row] for row in presc.cam_gaps_mm],
        "stop_radii_mm": [float(v) for v in presc.stop_radii_mm],
        "elements": [[int(a), int(b), int(g)] for (a, b, g) in presc.elements],
    }


def dict_to_prescription(d: dict[str, Any]) -> PhysicalZoomPrescription:
    return PhysicalZoomPrescription(
        curvs=np.array(d["curvs"], dtype=np.float64),
        thicks_base=np.array(d["thicks_base"], dtype=np.float64),
        conics=np.array(d["conics"], dtype=np.float64),
        a4s=np.array(d["a4s"], dtype=np.float64),
        a6s=np.array(d["a6s"], dtype=np.float64),
        a8s=np.array(d["a8s"], dtype=np.float64),
        glasses=list(d["glasses"]),
        glass_catalogs=list(d["glass_catalogs"]),
        stop_idx=int(d["stop_idx"]),
        semi_diams=np.array(d["semi_diams"], dtype=np.float64),
        zoom_gap_indices=[int(i) for i in d["zoom_gap_indices"]],
        cam_knots_t=np.array(d["cam_knots_t"], dtype=np.float64),
        cam_gaps_mm=np.array(d["cam_gaps_mm"], dtype=np.float64),
        stop_radii_mm=np.array(d["stop_radii_mm"], dtype=np.float64),
        elements=[(int(a), int(b), int(g)) for (a, b, g) in d["elements"]],
    )


def save_prescription_json(presc: PhysicalZoomPrescription, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prescription_to_dict(presc), indent=2))


def export_zemax_zmx(presc: PhysicalZoomPrescription, spec: ZoomSpec, path: Path, title: str = "") -> None:
    """Write a clean multi-configuration Zemax OpticStudio `.zmx` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "VERS 190513 24 12345",
        "MODE SEQ",
        f"NAME {title or spec.name}",
        "UNIT MM X W X CM MR CPMM",
        "GCAT SCHOTT OHARA",
        "ENPD 10.0",
        "FTYP 0 0 5 7 0 0 0",
    ]
    # 7 evaluation wavelengths in micrometers
    for wi, wl in enumerate(EVAL_WAVELENGTHS_UM, start=1):
        wt = 1.0 if wi == 5 else 0.5
        lines.append(f"WAVM {wi} {wl:.6f} {wt:.4f}")
    lines.append("PWAV 5")

    # Wide-angle fields (config 1)
    f0 = spec.f_anchors_mm[0]
    angs = [math.degrees(math.atan(ff * spec.sensor_half_diag_mm / f0)) for ff in (0.0, 0.35, 0.65, 0.85, 1.0)]
    lines.append("XFLN 0 0 0 0 0")
    lines.append("YFLN " + " ".join(f"{a:.4f}" for a in angs))

    # Surface 0 (Object at infinity)
    lines.extend([
        "SURF 0",
        "  TYPE STANDARD",
        "  CURV 0.0",
        "  DISZ INFINITY",
    ])

    n_s = len(presc.curvs)
    th0 = presc.thicks_base.copy()
    for gi, sidx in enumerate(presc.zoom_gap_indices):
        th0[sidx] = presc.cam_gaps_mm[0, gi]

    for i in range(n_s):
        is_asph = (abs(presc.a4s[i]) > 1e-18) or (abs(presc.a6s[i]) > 1e-22) or (abs(presc.a8s[i]) > 1e-26)
        lines.append(f"SURF {i + 1}")
        if i == presc.stop_idx:
            lines.append("  STOP")
        lines.append("  TYPE EVENASPH" if is_asph else "  TYPE STANDARD")
        lines.append(f"  CURV {presc.curvs[i]:.12e}")
        lines.append(f"  DISZ {th0[i]:.8f}")
        if abs(presc.conics[i]) > 1e-12:
            lines.append(f"  CONI {presc.conics[i]:.8f}")
        if is_asph:
            lines.append(f"  PARM 2 {presc.a4s[i]:.12e}")
            lines.append(f"  PARM 3 {presc.a6s[i]:.12e}")
            lines.append(f"  PARM 4 {presc.a8s[i]:.12e}")
        if presc.glasses[i] != "air":
            lines.append(f"  GLAS {presc.glasses[i]} 0 0")
        sd = presc.stop_radii_mm[0] if i == presc.stop_idx else presc.semi_diams[i]
        lines.append(f"  DIAM {sd:.4f} 1 0 0 1 \"\"")

    # Image surface
    lines.extend([
        f"SURF {n_s + 1}",
        "  TYPE STANDARD",
        "  CURV 0.0",
        "  DISZ 0.0",
        f"  DIAM {spec.sensor_half_diag_mm:.4f} 1 0 0 1 \"\"",
    ])

    # Multi-Configuration Editor (MFO / MCE) block for zoom cam gaps & iris radii
    n_cfg = len(presc.cam_knots_t)
    lines.append(f"MNUM {n_cfg} 1")
    for gi, sidx in enumerate(presc.zoom_gap_indices):
        vals = " ".join(f"{presc.cam_gaps_mm[ci, gi]:.6f}" for ci in range(n_cfg))
        lines.append(f"MOFF THIC {sidx + 1} 0 0 {vals}")
    s_vals = " ".join(f"{presc.stop_radii_mm[ci]:.6f}" for ci in range(n_cfg))
    lines.append(f"MOFF SDIA {presc.stop_idx + 1} 0 0 {s_vals}")

    path.write_text("\n".join(lines) + "\n")
