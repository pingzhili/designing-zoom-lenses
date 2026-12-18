"""
Parallel Single-Seed Full Benchmark Suite:
  Part A: 9-method M1/M2 comparison on `dev_24_70_f4` (Ours + 4 ablations + B1/B2/B3/B4)
  Part B: Full Spec Ladder via frozen `Ours_EESB_LM` (dev_compact10, test1 24-120,
          test2 20-200 compact10, test2 20-200, stressA 20-200 f/2.8-5.6, stressB 20-200 f/2.0)

Runs all CPU solves concurrently on 14 cores while running GPU B3 simultaneously on CUDA:0,
then evaluates every lens through frozen M0 on CUDA:0 with 32-sample rigid-body MC on passing designs.
"""

from __future__ import annotations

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

import torch
from spec_ladder import SPECS
from evaluator import evaluate_prescription
from export_prescriptions import save_prescription_json, export_zemax_zmx


def _solve_cpu_job(job: tuple[str, str, int]):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    from spec_ladder import SPECS
    from solvers import (
        run_eesb_lm,
        run_b1_multistart_dls,
        run_b2_cma_es,
        run_b4_zed_de_local,
    )
    spec_name, method, seed = job
    spec = SPECS[spec_name]
    if method == "Ours_EESB_LM":
        presc, info = run_eesb_lm(spec, seed)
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
        raise ValueError(f"Unknown CPU method: {method}")
    return spec_name, method, seed, presc, info


def main():
    t0 = time.time()
    cpu_jobs = [
        # Part A: M1/M2 comparison on dev_24_70_f4 (seed 0)
        ("dev_24_70_f4", "Ours_EESB_LM", 0),
        ("dev_24_70_f4", "Abl_NoExactElim", 0),
        ("dev_24_70_f4", "Abl_NoSmoothBarrier", 0),
        ("dev_24_70_f4", "Abl_NoQRAsph", 0),
        ("dev_24_70_f4", "Abl_NoGlassCont", 0),
        ("dev_24_70_f4", "B1_MultiStart_DLS", 0),
        ("dev_24_70_f4", "B2_CMA_ES", 0),
        ("dev_24_70_f4", "B4_ZED_DE_Local", 0),
        # Part B: Full Spec Ladder via frozen Ours_EESB_LM (seed 0)
        ("dev_24_70_f4_compact10", "Ours_EESB_LM", 0),
        ("test1_24_120_f4", "Ours_EESB_LM", 0),
        ("test2_20_200_f35_63_compact10", "Ours_EESB_LM", 0),
        ("test2_20_200_f35_63", "Ours_EESB_LM", 0),
        ("stressA_20_200_f28_56", "Ours_EESB_LM", 0),
        ("stressB_20_200_f20", "Ours_EESB_LM", 0),
    ]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Suite] Launching {len(cpu_jobs)} parallel CPU solves + GPU B3_Yang24_AdamW_Curr on {dev}...")
    from solver_yang24_gpu import run_b3_yang24_adamw_curr

    with ProcessPoolExecutor(max_workers=len(cpu_jobs)) as ex:
        fut_cpu = ex.map(_solve_cpu_job, cpu_jobs)
        # Run GPU B3 right while all 14 CPU workers are crunching! (200 full 3-stage curriculum steps)
        presc_b3, info_b3 = run_b3_yang24_adamw_curr(SPECS["dev_24_70_f4"], 0, device=dev, total_steps=200)
        print(f"  [GPU B3 done in {info_b3['wall_time_s']}s, rays={info_b3['ray_intersections']/1e9:.2f}B]")
        cpu_results = list(fut_cpu)

    all_solved = cpu_results + [("dev_24_70_f4", "B3_Yang24_AdamW_Curr", 0, presc_b3, info_b3)]
    print(f"[Suite] All {len(all_solved)} solves finished in {time.time() - t0:.1f}s wall-clock! Saving all prescriptions first...")

    res_dir = ROOT / "results"
    presc_root = res_dir / "prescriptions"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Save every prescription BEFORE M0 evaluation so solves are 100% persisted!
    for spec_name, method, seed, presc, info in all_solved:
        out_dir = presc_root / spec_name
        out_dir.mkdir(parents=True, exist_ok=True)
        save_prescription_json(presc, out_dir / f"{method}_s{seed}.json")
        if method == "Ours_EESB_LM":
            export_zemax_zmx(presc, SPECS[spec_name], out_dir / f"{method}_s{seed}.zmx")

    m1_m2_records = []
    ladder_records = []

    for spec_name, method, seed, presc, info in all_solved:
        t_e = time.time()
        spec = SPECS[spec_name]
        ev = evaluate_prescription(presc, spec, device=dev, run_mc_tolerance=False)
        if ev["all_gates_pass"]:
            ev = evaluate_prescription(presc, spec, device=dev, run_mc_tolerance=True, mc_samples=32)

        jpath = presc_root / spec_name / f"{method}_s{seed}.json"
        fg = [k for k, v in ev["gates"].items() if not v]
        ef = ev["efficacy"]; pe = ev["physical_efficiency"]; dg = ev["diagnostics"]
        rec = {
            "spec_name": spec_name,
            "method": method,
            "seed": seed,
            "solver": info,
            "eval_wall_s": round(time.time() - t_e, 2),
            "prescription_json": str(jpath.relative_to(ROOT)),
            "n_gates_pass": 19 - len(fg),
            "failed_gates": fg,
            **ev,
        }
        print(
            f"  {spec_name:28s} | {method:21s} | {19-len(fg):2d}/19 PASS={str(ev['all_gates_pass']):5s} | "
            f"Q10={ef['Q10_mtf_mean']:.3f} Q30={ef['Q30_mtf_mean']:.3f} Q50={ef['Q50_mtf_mean']:.3f} "
            f"mcQ30={ef['mc_Q30_median']} | mass={pe['bare_glass_mass_g']:6.1f}g | "
            f"rays={info['ray_intersections']/1e9:.2f}B t={info['wall_time_s']:5.1f}s | fails={dg['total_ray_fails']} missed={fg}"
        )
        if spec_name == "dev_24_70_f4":
            m1_m2_records.append(rec)
        if method == "Ours_EESB_LM":
            ladder_records.append(rec)
        # Checkpoint incrementally after every evaluated lens!
        (res_dir / "m1_m2_dev.json").write_text(json.dumps({"spec": "dev_24_70_f4", "results": m1_m2_records}, indent=2))
        (res_dir / "spec_ladder.json").write_text(json.dumps({"results": ladder_records}, indent=2))

    print(f"\n[DONE] Saved m1_m2_dev.json ({len(m1_m2_records)}) & spec_ladder.json ({len(ladder_records)}) in {time.time()-t0:.1f}s total!")


if __name__ == "__main__":
    main()
