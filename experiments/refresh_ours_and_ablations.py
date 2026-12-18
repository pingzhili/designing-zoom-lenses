"""
Fast parallel refresh of Ours_EESB_LM + 4 ablations on dev_24_70_f4 and Ours_EESB_LM on
compact10, test1, and test2 (reusing already-completed B1/B2/B3/B4 and stressA/B in
m1_m2_dev.json & spec_ladder.json), plus zero-overhead optimization trace export for Video 1.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from spec_ladder import SPECS
from evaluator import evaluate_prescription, EVAL_WAVELENGTHS_UM
from export_prescriptions import save_prescription_json, export_zemax_zmx
from zoom_synthesis import GLASS_MAP
from solvers import (
    run_eesb_lm,
    ZoomProblemRunner,
    _eval_config_nb,
    PX_SOLVER,
    PY_SOLVER,
    FIELD_FRACS_SOLVER,
    FIELD_WEIGHTS_SOLVER,
    SOLVER_WL_IDXS,
    SOLVER_WL_MM,
    SOLVER_WL_WEIGHTS,
)


def _solve_job(job: tuple[str, str, int, bool]):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    from spec_ladder import SPECS
    from solvers import run_eesb_lm, run_b1_multistart_dls, run_b2_cma_es, run_b4_zed_de_local

    spec_name, method, seed, capture_trace = job
    spec = SPECS[spec_name]
    sink = [] if capture_trace else None
    if method == "Ours_EESB_LM":
        presc, info = run_eesb_lm(spec, seed, trace_sink=sink)
    elif method == "Abl_NoExactElim":
        presc, info = run_eesb_lm(spec, seed, use_exact_elim=False)
    elif method == "Abl_NoSmoothBarrier":
        presc, info = run_eesb_lm(spec, seed, use_smooth_barrier=False)
    elif method == "Abl_NoQRAsph":
        presc, info = run_eesb_lm(spec, seed, use_qr_asph=False)
    elif method == "Abl_NoGlassCont":
        presc, info = run_eesb_lm(spec, seed, use_glass_cont=False)
    elif method == "B1_MultiStart_DLS":
        presc, info = run_b1_multistart_dls(spec, seed)
    elif method == "B2_CMA_ES":
        presc, info = run_b2_cma_es(spec, seed, max_evals=10000)
    elif method == "B4_ZED_DE_Local":
        presc, info = run_b4_zed_de_local(spec, seed)
    else:
        raise ValueError(method)
    return spec_name, method, seed, presc, info, sink


def _export_video1_trace(spec, sink: list[dict], out_path: Path):
    """Reconstruct ~32 clean keyframes offline from recorded stage vectors with fixed-condition RMS."""
    keyframes = []
    # Fixed common-condition RMS evaluation at wide (zi=0), full field, 5 wavelengths!
    def build_kf(stage_name: str, bp_st: dict, ctemp: float, snap_cands: list):
        n_s = bp_st["n_surfs"]
        n_tab7 = np.ones((n_s + 1, 7), dtype=np.float64)
        for s1, _, _ in bp_st["elements"]:
            if ctemp > 0.0:
                n7, _, _ = GLASS_MAP.eval_continuous(float(bp_st["glass_nd_lat"][s1]), float(bp_st["glass_vd_lat"][s1]), temp=ctemp)
                n_tab7[s1 + 1] = n7
            else:
                n_tab7[s1 + 1] = GLASS_MAP.n7s[int(bp_st["glass_idx"][s1])]
        n_tab5 = n_tab7[:, SOLVER_WL_IDXS]
        # Fixed-condition RMS across all 4 anchors (average RMS spot in um!)
        rms_list = []
        for zi in range(4):
            th = bp_st["thicks_base"].copy()
            for gi, sidx in enumerate(bp_st["zoom_gap_indices"]):
                th[sidx] = bp_st["cam_gaps_mm"][zi, gi]
            ft = spec.f_anchors_mm[zi]
            thetas = np.arctan(FIELD_FRACS_SOLVER * spec.sensor_half_diag_mm / ft)
            _, _, _, _, dx, dy, _, ok_a, _, _, _, _, _, _, _, _, _, _, _ = _eval_config_nb(
                bp_st["curvs"], th, bp_st["conics"], bp_st["a4s"], bp_st["a6s"], bp_st["a8s"],
                n_tab5, bp_st["stop_idx"], ft / spec.fno_anchors[zi],
                thetas, FIELD_WEIGHTS_SOLVER, SOLVER_WL_WEIGHTS, PX_SOLVER, PY_SOLVER, SOLVER_WL_MM, True, 0.96,
            )
            if np.any(ok_a):
                rms_list.append(float(np.sqrt(np.mean(dx[ok_a] ** 2 + dy[ok_a] ** 2)) * 1000.0))
        rms_um = float(np.mean(rms_list)) if rms_list else 250.0
        return {
            "stage": stage_name,
            "glass_mode": "continuous" if ctemp > 0.0 else "catalog",
            "temperature": float(ctemp),
            "rms_spot_um": round(rms_um, 2),
            "curvs": [float(v) for v in bp_st["curvs"]],
            "thicks_base": [float(v) for v in bp_st["thicks_base"]],
            "conics": [float(v) for v in bp_st["conics"]],
            "a4s": [float(v) for v in bp_st["a4s"]],
            "a6s": [float(v) for v in bp_st["a6s"]],
            "a8s": [float(v) for v in bp_st["a8s"]],
            "semi_diams": [float(v) for v in bp_st["semi_diams"]],
            "cam_gaps_mm": [[float(v) for v in row] for row in bp_st["cam_gaps_mm"]],
            "stop_idx": int(bp_st["stop_idx"]),
            "zoom_gap_indices": [int(i) for i in bp_st["zoom_gap_indices"]],
            "elements": [[int(a), int(b), int(g)] for (a, b, g) in bp_st["elements"]],
            "glass_nd_lat": [float(v) for v in bp_st["glass_nd_lat"]],
            "glass_vd_lat": [float(v) for v in bp_st["glass_vd_lat"]],
            "glass_idx": [int(v) for v in bp_st["glass_idx"]],
            "n_table_7": [[float(v) for v in row] for row in n_tab7],
            "snap_candidates": snap_cands,
        }

    # Allocate ~32 keyframes across stages cleanly
    alloc_map = {
        "continuation-0": 3, "continuation-1": 3, "continuation-2": 4,
        "continuation-3": 4, "continuation-4": 4,
        "snap-polish-0": 2, "snap-polish-1": 2, "final-polish": 6,
    }
    for entry in sink:
        st = entry["stage"]
        if "bp" in entry:
            keyframes.append(build_kf(st, entry["bp"], entry["ctemp"], entry.get("snap_candidates", [])))
        else:
            xs = entry["xs"]
            n_pick = min(len(xs), alloc_map.get(st, 3))
            if n_pick <= 0:
                continue
            idxs = sorted(set(np.linspace(0, len(xs) - 1, n_pick, dtype=int).tolist()))
            for xi in idxs:
                bp_copy = copy.deepcopy(entry["bp_in"])
                runner = ZoomProblemRunner(spec, bp_copy)
                bp_u = runner.apply_unpacked(
                    bp_copy, xs[xi], entry["gcols"], entry["opt_asph"], entry["opt_glass"], entry["ctemp"], fov_scale=entry["fov_scale"]
                )
                keyframes.append(build_kf(st, bp_u, entry["ctemp"], []))

    catalog_abbe = [
        {"name": GLASS_MAP.names[i], "catalog": GLASS_MAP.catalogs[i], "nd": float(GLASS_MAP.nds[i]), "vd": float(GLASS_MAP.vds[i])}
        for i in range(len(GLASS_MAP.names))
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"spec": spec.name, "catalog": catalog_abbe, "keyframes": keyframes}, indent=2))
    print(f"  [Trace] Exported {len(keyframes)} exact optimization keyframes -> {out_path}")


def main():
    t0 = time.time()
    jobs = [
        ("dev_24_70_f4", "Ours_EESB_LM", 1, True),
        ("dev_24_70_f4", "Abl_NoExactElim", 1, False),
        ("dev_24_70_f4", "Abl_NoSmoothBarrier", 1, False),
        ("dev_24_70_f4", "Abl_NoQRAsph", 1, False),
        ("dev_24_70_f4", "Abl_NoGlassCont", 1, False),
        ("dev_24_70_f4", "B1_MultiStart_DLS", 1, False),
        ("dev_24_70_f4", "B2_CMA_ES", 1, False),
        ("dev_24_70_f4", "B4_ZED_DE_Local", 1, False),
        ("dev_24_70_f4_compact10", "Ours_EESB_LM", 0, False),
        ("test1_24_120_f4", "Ours_EESB_LM", 0, False),
        ("test2_20_200_f35_63_compact10", "Ours_EESB_LM", 0, False),
        ("test2_20_200_f35_63", "Ours_EESB_LM", 0, False),
    ]
    print(f"[Refresh] Running {len(jobs)} parallel CPU solves on {len(jobs)} cores...")
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        outs = list(ex.map(_solve_job, jobs))
    print(f"[Refresh] All {len(outs)} solves finished in {time.time() - t0:.1f}s! Evaluating via frozen M0...")

    res_dir = ROOT / "results"
    presc_root = res_dir / "prescriptions"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load existing m1_m2_dev.json & spec_ladder.json to preserve B1/B2/B3/B4 & stressA/B!
    m1_path = res_dir / "m1_m2_dev.json"
    lad_path = res_dir / "spec_ladder.json"
    m1_map = {}
    if m1_path.exists():
        for r in json.loads(m1_path.read_text()).get("results", []):
            m1_map[r["method"]] = r
    lad_map = {}
    if lad_path.exists():
        for r in json.loads(lad_path.read_text()).get("results", []):
            lad_map[r["spec_name"]] = r

    for spec_name, method, seed, presc, info, sink in outs:
        spec = SPECS[spec_name]
        out_dir = presc_root / spec_name
        out_dir.mkdir(parents=True, exist_ok=True)
        jpath = out_dir / f"{method}_s{seed}.json"
        save_prescription_json(presc, jpath)
        if method == "Ours_EESB_LM":
            export_zemax_zmx(presc, spec, out_dir / f"{method}_s{seed}.zmx")
        if sink is not None:
            _export_video1_trace(spec, sink, res_dir / "opt_trace_dev.json")

        t_e = time.time()
        ev = evaluate_prescription(presc, spec, device=dev, run_mc_tolerance=False)
        if ev["all_gates_pass"]:
            ev = evaluate_prescription(presc, spec, device=dev, run_mc_tolerance=True, mc_samples=32)
        fg = [k for k, v in ev["gates"].items() if not v]
        ef = ev["efficacy"]; pe = ev["physical_efficiency"]; dg = ev["diagnostics"]
        rec = {
            "spec_name": spec_name, "method": method, "seed": seed, "solver": info,
            "eval_wall_s": round(time.time() - t_e, 2),
            "prescription_json": str(jpath.relative_to(ROOT)),
            "n_gates_pass": 19 - len(fg), "failed_gates": fg, **ev,
        }
        print(
            f"  {spec_name:28s} | {method:21s} | {19-len(fg):2d}/19 PASS={str(ev['all_gates_pass']):5s} | "
            f"Q10={ef['Q10_mtf_mean']:.3f} Q30={ef['Q30_mtf_mean']:.3f} Q50={ef['Q50_mtf_mean']:.3f} "
            f"cvar05={ef['Q30_cvar05']:.3f} mcQ30={ef['mc_Q30_median']} | mass={pe['bare_glass_mass_g']:6.1f}g | "
            f"rays={info['ray_intersections']/1e9:.2f}B t={info['wall_time_s']:5.1f}s | fails={dg['total_ray_fails']} missed={fg}"
        )
        if spec_name == "dev_24_70_f4":
            m1_map[method] = rec
        if method == "Ours_EESB_LM":
            lad_map[spec_name] = rec

    m1_order = ["Ours_EESB_LM", "Abl_NoExactElim", "Abl_NoSmoothBarrier", "Abl_NoQRAsph", "Abl_NoGlassCont",
                "B1_MultiStart_DLS", "B2_CMA_ES", "B3_Yang24_AdamW_Curr", "B4_ZED_DE_Local"]
    lad_order = ["dev_24_70_f4", "dev_24_70_f4_compact10", "test1_24_120_f4",
                 "test2_20_200_f35_63_compact10", "test2_20_200_f35_63",
                 "stressA_20_200_f28_56", "stressB_20_200_f20"]
    m1_path.write_text(json.dumps({"spec": "dev_24_70_f4", "results": [m1_map[k] for k in m1_order if k in m1_map]}, indent=2))
    lad_path.write_text(json.dumps({"results": [lad_map[k] for k in lad_order if k in lad_map]}, indent=2))
    print(f"\n[REFRESH DONE] Updated m1_m2_dev.json & spec_ladder.json in {time.time()-t0:.1f}s total!")


if __name__ == "__main__":
    main()
