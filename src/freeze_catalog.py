"""
Build and freeze the deterministic 7-wavelength Schott + Ohara optical glass catalog
with exact dispersion (435.83-656.27 nm), official density (g/cm^3), and official
thermal expansion coefficient CTE (-30 to +70 C, in 10^-6 / K) into `catalog_frozen.json`.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from optiland.materials import Material
import opticalglass.schott as og_schott
import opticalglass.ohara as og_ohara

warnings.filterwarnings("ignore")

EVAL_WAVELENGTHS_UM = [0.43583, 0.48613, 0.51500, 0.54607, 0.58756, 0.62000, 0.65627]


def freeze_catalog(out_path: Path) -> dict:
    sc = og_schott.SchottCatalog()
    oh = og_ohara.OharaCatalog()
    records = []
    seen = set()

    for cat_name, df in (("schott", sc.df), ("ohara", oh.df)):
        dens_col = ("specific gravity", "d")
        if cat_name == "schott":
            cte_col = ("thermal properties", "alpha -30/70")
            cte_scale = 1.0   # already 10^-6 / K
        else:
            cte_col = ("CTE α(10-7 K-1)", "(-30~70)")
            cte_scale = 0.1   # 10^-7 / K -> 10^-6 / K

        for raw_name in df.index:
            name = str(raw_name).strip()
            if name in seen:
                continue
            try:
                rho = float(df.loc[raw_name, dens_col])
                if not (1.8 <= rho <= 7.5):
                    continue
            except Exception:
                continue
            try:
                cte = float(df.loc[raw_name, cte_col]) * cte_scale
                if not (0.2 <= cte <= 25.0):
                    cte = None
            except Exception:
                cte = None
            if cte is None:
                continue

            try:
                mat = Material(name, catalog=cat_name)
                n7 = [round(float(np.asarray(mat.n(w)).item()), 7) for w in EVAL_WAVELENGTHS_UM]
                if not all(1.38 < v < 2.20 for v in n7):
                    continue
                ng, nF, _, _, nd, _, nC = n7
                if nF <= nC + 1e-5:
                    continue
                vd = (nd - 1.0) / (nF - nC)
                pgf = (ng - nF) / (nF - nC)
                if not (16.0 <= vd <= 100.0):
                    continue
                records.append({
                    "name": name,
                    "catalog": cat_name,
                    "nd": round(nd, 6),
                    "vd": round(vd, 3),
                    "pgf": round(pgf, 5),
                    "density": round(rho, 4),
                    "cte_1e6": round(cte, 3),
                    "n7": n7,
                })
                seen.add(name)
            except Exception:
                continue

    records.sort(key=lambda r: (r["catalog"], r["name"]))
    payload = {
        "wavelengths_um": EVAL_WAVELENGTHS_UM,
        "count": len(records),
        "glasses": records,
    }
    raw_bytes = json.dumps(payload, sort_keys=True, indent=2).encode("utf-8")
    payload["sha256"] = hashlib.sha256(raw_bytes).hexdigest()[:16]
    out_path.write_text(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    p = Path(__file__).resolve().parent / "catalog_frozen.json"
    res = freeze_catalog(p)
    print(f"Frozen catalog saved: {res['count']} glasses, sha256={res['sha256']}")
    for g in ["S-FPL53", "N-FK51A", "S-LAH64", "N-LASF9", "S-TIH53", "N-BK7"]:
        m = [r for r in res["glasses"] if r["name"] == g]
        if m:
            r = m[0]
            print(f"  {r['name']:8s} ({r['catalog']:6s}): nd={r['nd']:.4f} Vd={r['vd']:.2f} Pgf={r['pgf']:.4f} rho={r['density']:.3f} cte={r['cte_1e6']:.2f}")
