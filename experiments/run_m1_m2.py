"""Run M1/M2 in seed order and checkpoint each completed method."""

# ruff: noqa: E402
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from statistics import median

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if "NUMBA_CACHE_DIR" not in os.environ:
    _cache = tempfile.TemporaryDirectory()
    os.environ["NUMBA_CACHE_DIR"] = _cache.name

import numpy as np
import torch

import evaluator
import export_prescriptions as exports
from spec_ladder import SPECS

OURS = "Ours_EESB_LM"
B3 = "B3_Yang24_AdamW_Curr"
EESB_OPTIONS = {
    OURS: {},
    "Abl_NoExactElim": {"use_exact_elim": False},
    "Abl_NoSmoothBarrier": {"use_smooth_barrier": False},
    "Abl_NoQRAsph": {"use_qr_asph": False},
    "Abl_NoGlassCont": {"use_glass_cont": False},
}
METHODS = (*EESB_OPTIONS, "B1_MultiStart_DLS", "B2_CMA_ES", B3, "B4_ZED_DE_Local")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", choices=SPECS, default="dev_24_70_f4")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--methods", default="all", help="all or comma-separated: " + ", ".join(METHODS)
    )
    parser.add_argument("--mc-samples", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("results/m1_m2_dev.json"))
    parser.add_argument("--presc-dir", type=Path, default=Path("results/prescriptions"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.seeds, args.workers) < 1 or args.mc_samples < 0:
        parser.error("seeds and workers must be positive and mc-samples nonnegative")
    names = args.methods.strip()
    args.methods = (
        METHODS
        if names == "all"
        else tuple(dict.fromkeys(m.strip() for m in names.split(",")))
    )
    for name in args.methods:
        if name not in METHODS:
            parser.error(f"unknown method {name!r}")
    return args


def solve_cpu(method, spec, seed):
    import solvers

    if method in EESB_OPTIONS:
        return solvers.run_eesb_lm(spec, seed, **EESB_OPTIONS[method])
    if method == "B1_MultiStart_DLS":
        return solvers.run_b1_multistart_dls(spec, seed)
    if method == "B2_CMA_ES":
        return solvers.run_b2_cma_es(spec, seed, max_evals=10000)
    if method == "B4_ZED_DE_Local":
        return solvers.run_b4_zed_de_local(spec, seed)
    raise ValueError(method)


def solve_method(pool, method, spec, seeds, device):
    if method == B3:
        from solver_yang24_gpu import run_b3_yang24_adamw_curr

        for seed in seeds:
            yield run_b3_yang24_adamw_curr(spec, seed, device=device, total_steps=350)
    else:
        yield from pool.map(solve_cpu, repeat(method), repeat(spec), seeds)


def evaluate(presc, spec, device, samples):
    result = evaluator.evaluate_prescription(
        presc, spec, device=device, run_mc_tolerance=False
    )
    if result["all_gates_pass"] and samples:
        mc = evaluator.evaluate_prescription(
            presc, spec, device=device, run_mc_tolerance=True, mc_samples=samples
        )
        for key in ("mc_Q30_median", "mc_Q30_p10"):
            result["efficacy"][key] = mc["efficacy"][key]
    return result


def json_safe(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return json_safe(value.tolist())
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def q30(row):
    return row["efficacy"]["Q30_mtf_mean"]


def rank(row):
    score = q30(row)
    return (score if score is not None else -math.inf, -row["seed"])


def summarize(rows):
    rows = sorted(rows, key=lambda r: r["seed"])
    passed = [r for r in rows if r["all_gates_pass"]]

    def med(values):
        valid = [v for v in values if v is not None]
        return median(valid) if valid else None

    def efficacy(key):
        return med(r["efficacy"][key] for r in passed)

    first = passed[0]["seed"] if passed else None
    return {
        "pass_rate": len(passed) / len(rows),
        "n_pass": len(passed),
        "n_seeds": len(rows),
        "median_Q30_all": med(map(q30, rows)),
        "median_Q30_pass": med(map(q30, passed)),
        "best_Q30_pass": max(
            (q30(r) for r in passed if q30(r) is not None), default=None
        ),
        "median_Q10_pass": efficacy("Q10_mtf_mean"),
        "median_Q50_pass": efficacy("Q50_mtf_mean"),
        "median_cvar05_pass": efficacy("Q30_cvar05"),
        "median_wiener_bright_pass": efficacy("wiener_psnr_bright_db"),
        "median_mass_g_pass": med(
            r["physical_efficiency"]["bare_glass_mass_g"] for r in passed
        ),
        "median_mc_Q30_pass": efficacy("mc_Q30_median"),
        "median_ray_intersections": med(r["solver"]["ray_intersections"] for r in rows),
        "median_wall_time_s": med(r["solver"]["wall_time_s"] for r in rows),
        "total_rays_to_first_pass": (
            sum(r["solver"]["ray_intersections"] for r in rows if r["seed"] <= first)
            if passed
            else None
        ),
    }


def export_designs(directory, method, spec, rows, new):
    best = max(rows, key=rank)
    passed = [r for r in rows if r["all_gates_pass"]]
    for row in rows:
        seed = row["seed"]
        if seed in new and (row["all_gates_pass"] or row is best):
            exports.save_prescription_json(
                new[seed], directory / f"{method}_s{seed}.json"
            )
    if method == OURS and passed:
        seed = max(passed, key=rank)["seed"]
        if seed in new:
            exports.export_zemax_zmx(
                new[seed], spec, directory / f"{method}_s{seed}.zmx"
            )


def checkpoint(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def print_summary(summary):
    print(
        f"{'Method':22} {'Pass':>7} {'Rate':>7} {'Q30 all':>9} {'Q30 pass':>9} {'Best pass':>10} {'MC pass':>9} {'Rays':>12} {'Time (s)':>9}"
    )
    for name, stats in summary.items():
        count = f"{stats['n_pass']}/{stats['n_seeds']}"
        scores = [
            stats[k]
            for k in (
                "median_Q30_all",
                "median_Q30_pass",
                "best_Q30_pass",
                "median_mc_Q30_pass",
            )
        ]
        values = ["-" if v is None else f"{v:.4f}" for v in scores]
        print(
            f"{name:22} {count:>7} {stats['pass_rate']:7.1%} "
            f"{values[0]:>9} {values[1]:>9} {values[2]:>10} {values[3]:>9} "
            f"{stats['median_ray_intersections']:12.4g} {stats['median_wall_time_s']:9.2f}"
        )


def main():
    args = parse_args()
    spec = SPECS[args.spec]
    device = torch.device(args.device)
    config = {"spec": args.spec, "mc_samples": args.mc_samples, "device": str(device)}
    data = {**config, "results": [], "summary": {}}
    if args.resume and args.output.exists():
        data = json.loads(args.output.read_text())
        for key, value in config.items():
            if data[key] != value:
                raise SystemExit(
                    f"Checkpoint {key}={data[key]!r} differs from requested {value!r}"
                )

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for method in args.methods:
            rows = [r for r in data["results"] if r["method"] == method]
            done = {r["seed"] for r in rows}
            seeds = [s for s in range(args.seeds) if s not in done]
            if not seeds:
                continue
            new = {}
            solutions = solve_method(pool, method, spec, seeds, device)
            for seed, (presc, stats) in zip(seeds, solutions, strict=True):
                result = evaluate(presc, spec, device, args.mc_samples)
                row = json_safe(
                    {"method": method, "seed": seed, "solver": stats, **result}
                )
                new[seed] = presc
                rows.append(row)
                data["results"].append(row)
                print(
                    f"{method} seed={seed} pass={row['all_gates_pass']} Q30={q30(row)}",
                    flush=True,
                )
            export_designs(args.presc_dir / args.spec, method, spec, rows, new)
            data["summary"][method] = summarize(rows)
            checkpoint(args.output, data)
    print_summary(data["summary"])


if __name__ == "__main__":
    main()
