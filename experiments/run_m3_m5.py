"""Paired zoom co-design runs with optical selection frozen before image scoring."""

# ruff: noqa: E402
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if "NUMBA_CACHE_DIR" not in os.environ:
    _cache = tempfile.TemporaryDirectory()
    os.environ["NUMBA_CACHE_DIR"] = _cache.name

import numpy as np
import torch
from PIL import Image

import evaluator
import export_prescriptions as exports
from spec_ladder import SPECS

DEV = ["dev_24_70_f4_compact8", "dev_24_70_f4_compact10", "dev_24_70_f4"]
TEST = ["test1_24_120_f4", "test2_20_200_f35_63_compact10", "test2_20_200_f35_63"]
DEFAULTS = {"m3_pilot": DEV, "m4_frontier": TEST, "m5_kodak": DEV + TEST}
BASE, POLY, WIENER = BRANCHES = ("base_optical", "poly_mtf", "wiener_2d")
REGIMES = ("low", "mid", "bright")
PROBES = ("slanted_edge_mtf50_lpmm", "dead_leaves_acutance", "flat_field_noise_gain")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=DEFAULTS, default="m3_pilot")
    p.add_argument("--specs", help="Comma-separated spec ladder keys")
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--max-passing", type=int, help="Stop early within the seed budget")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--polish-steps", type=int, default=100)
    p.add_argument("--train-steps", type=int, default=800)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--presc-dir", type=Path, default=Path("results/prescriptions"))
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--save-visuals-dir", type=Path, default=Path("results/visual_samples")
    )
    p.add_argument("--mc-samples", type=int)
    p.add_argument("--seed-override", default="", help="Comma-separated spec:seed overrides (e.g. dev_24_70_f4:1)")
    p.add_argument("--reuse-polished", action="store_true", help="Load existing polished prescriptions instead of re-polishing")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    overrides = {}
    for tok in [t.strip() for t in a.seed_override.split(",") if t.strip()]:
        sp, sd = tok.split(":", 1)
        overrides[sp.strip()] = int(sd.strip())
    a.seed_override = overrides
    a.specs = (
        DEFAULTS[a.stage]
        if a.specs is None
        else [s.strip() for s in a.specs.split(",")]
    )
    if len(set(a.specs)) != len(a.specs) or set(a.specs) - SPECS.keys():
        p.error(f"Expected distinct spec names from {list(SPECS)}")
    a.output = a.output or Path("results") / f"{a.stage}.json"
    if a.mc_samples is None:
        a.mc_samples = 100 if a.stage == "m5_kodak" else 32
    if min(a.seeds, a.workers) < 1 or (a.max_passing is not None and a.max_passing < 1):
        p.error("Seed, worker and passing limits must be positive")
    if min(a.polish_steps, a.train_steps, a.mc_samples) < 0:
        p.error("Steps and MC samples must be nonnegative")
    return a


def split_images(a):
    def images(folder, count):
        paths = sorted((a.data_dir / folder).glob("*.png"))
        if len(paths) != count or len({p.resolve() for p in paths}) != count:
            raise ValueError(f"Expected {count} distinct PNGs in {a.data_dir / folder}")
        return paths

    div = images("DIV2K_valid_HR", 100)
    if a.stage == "m5_kodak":
        test = images("kodak", 24)
        if {p.resolve() for p in div}.intersection(p.resolve() for p in test):
            raise ValueError("Overlapping DIV2K and Kodak files")
        return div[:80], test
    return div[:80], div[80:]


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, data):
    with atomic(path) as tmp:
        tmp.write_text(
            json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist())
            + "\n"
        )


def load_prescription_json(path):
    if hasattr(exports, "load_prescription_json"):
        return exports.load_prescription_json(path)
    return exports.dict_to_prescription(json.loads(path.read_text()))


def lens_path(a, name, branch, seed):
    prefix = "Ours_EESB_LM" if branch == BASE else branch
    return a.presc_dir / name / f"{prefix}_s{seed}.json"


def solve_base(name, seed):
    import solvers

    return solvers.run_eesb_lm(SPECS[name], seed)[0]


def bases(a, name, rows):
    """Bound outstanding solves by the remaining passing slots, in seed order."""
    if name in a.seed_override:
        if rows:
            return
        seed = a.seed_override[name]
        path = lens_path(a, name, BASE, seed)
        if path.exists():
            lens = load_prescription_json(path)
        else:
            lens = solve_base(name, seed)
            with atomic(path) as tmp:
                exports.save_prescription_json(lens, tmp)
        yield seed, lens
        return
    remaining = (a.max_passing or a.seeds) - len(passing(rows))
    start = len(rows)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        while remaining > 0 and start < a.seeds:
            end = min(a.seeds, start + min(remaining, a.workers))
            jobs = {
                s: pool.submit(solve_base, name, s)
                for s in range(start, end)
                if not lens_path(a, name, BASE, s).exists()
            }
            for seed in range(start, end):
                path = lens_path(a, name, BASE, seed)
                if seed in jobs:
                    lens = jobs[seed].result()
                    with atomic(path) as tmp:
                        exports.save_prescription_json(lens, tmp)
                else:
                    lens = load_prescription_json(path)
                yield seed, lens
            start = end
            remaining = (a.max_passing or a.seeds) - len(passing(rows))


def passing(rows):
    return [r for r in rows if r["m0"][BASE]["all_gates_pass"]]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_diagnostics(value):
    """Failed traces can have undefined measurements. Keep them as JSON null."""
    if isinstance(value, (np.generic, np.ndarray)):
        return clean_diagnostics(value.tolist())
    if isinstance(value, dict):
        return {k: clean_diagnostics(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_diagnostics(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def optical_trial(a, name, seed, base, dev):
    from codesign_gpu import polish_diffraction_gpu

    spec = SPECS[name]

    def evaluate(lens):
        result = evaluator.evaluate_prescription(
            lens, spec, device=dev, run_mc_tolerance=False
        )
        return clean_diagnostics(result)

    scores = {BASE: evaluate(base)}
    if scores[BASE]["all_gates_pass"]:
        for branch in (POLY, WIENER):
            bpath = lens_path(a, name, branch, seed)
            if a.reuse_polished and bpath.exists():
                lens = load_prescription_json(bpath)
            else:
                torch.manual_seed(seed)
                lens, _ = polish_diffraction_gpu(
                    base,
                    spec,
                    merit=branch,
                    device=dev,
                    steps=a.polish_steps,
                    use_mixed_precision=True,
                )
                with atomic(bpath) as tmp:
                    exports.save_prescription_json(lens, tmp)
            scores[branch] = evaluate(lens)
    hashes = {b: digest(lens_path(a, name, b, seed)) for b in scores}
    return {"seed": seed, "m0": scores, "sha256": hashes}


def q30(row, branch):
    return row["m0"][branch]["efficacy"]["Q30_mtf_mean"]


def select_lenses(a, name, rows, dev):
    """Maximize feasible Q30, breaking ties by seed order. No image data here."""
    best = {}
    for b in BRANCHES:
        feasible = [r for r in rows if r["m0"][b]["all_gates_pass"]]
        if feasible:
            row = max(feasible, key=lambda r: q30(r, b))
            best[b] = row["seed"]
            if b != BASE:
                path = lens_path(a, name, b, row["seed"])
                with atomic(path.with_suffix(".zmx")) as tmp:
                    exports.export_zemax_zmx(
                        load_prescription_json(path), SPECS[name], tmp
                    )

    pairs = [
        r for r in rows if all(r["m0"][b]["all_gates_pass"] for b in (POLY, WIENER))
    ]
    pair = max(pairs, key=lambda r: min(q30(r, POLY), q30(r, WIENER)), default=None)
    selection = {
        "best_feasible_seeds": best,
        "best_pair_seed": pair and pair["seed"],
        "rule": "Highest feasible M0 Q30. Pairs maximize the lower polished Q30.",
    }
    if best:
        candidates = [
            (r, b) for r in rows for b in BRANCHES if best.get(b) == r["seed"]
        ]
        row, b = max(candidates, key=lambda rb: q30(*rb))
        selection["winner"] = {"branch": b, "seed": row["seed"]}
        if a.mc_samples:
            lens = load_prescription_json(lens_path(a, name, b, row["seed"]))
            mc = evaluator.evaluate_prescription(
                lens,
                SPECS[name],
                device=dev,
                run_mc_tolerance=True,
                mc_samples=a.mc_samples,
            )
            selection["mc"] = {
                k: v for k, v in mc["efficacy"].items() if k.startswith("mc_")
            }
    return selection


def save_visuals(folder, bank, samples, images, row, branch, samples_by_regime=None):
    def _write_one(target_dir, reg_name, reg_samples):
        for method, crops in reg_samples.items():
            for i, crop in enumerate(crops):
                x = crop.transpose(1, 2, 0).clip(0, 1)
                srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
                with atomic(target_dir / f"{method}_{i}.png") as tmp:
                    Image.fromarray(np.rint(srgb * 255).astype(np.uint8)).save(
                        tmp, format="PNG"
                    )
        m0 = row["m0"][branch]
        save_json(
            target_dir / "psf_mtf.json",
            {
                "seed": row["seed"],
                "branch": branch,
                "pixel_pitch_um": 4.4,
                "regime": reg_name,
                "images": [p.name for p in images[:2]],
                "zoom_field_indices": [[0, 0], [0, 1]],
                "psf_bank": {k: v for k, v in bank.items() if k != "extract_wall_s"},
                "mtf": m0["efficacy"],
                "zoom_states": m0["zoom_states"],
            },
        )

    _write_one(folder, "mid", samples)
    if samples_by_regime:
        for reg_name in ("low", "bright"):
            if reg_name in samples_by_regime:
                _write_one(folder / reg_name, reg_name, samples_by_regime[reg_name])


def restore(a, name, row, dev, train, test, collect):
    from codesign_gpu import extract_pixel_psf_bank, train_and_eval_restorer

    seed = row["seed"]
    results = {}
    for b in BRANCHES:
        lens = load_prescription_json(lens_path(a, name, b, seed))
        bank = extract_pixel_psf_bank(lens, SPECS[name], device=dev)
        result = train_and_eval_restorer(
            bank,
            train,
            test,
            device=dev,
            seed=1000 + seed,
            train_steps=a.train_steps,
            use_bf16=True,
            return_visual_samples=collect,
        )
        if collect:
            folder = a.save_visuals_dir / name / a.stage / f"s{seed}" / b
            vis = result.pop("visual_samples")
            vis_by_reg = result.pop("visual_samples_by_regime", None)
            save_visuals(folder, bank, vis, test, row, b, samples_by_regime=vis_by_reg)
        results[b] = result
    return results


def paired_bootstrap(deltas):
    """Resample seed-image pairs, preserving the two lenses' common observations."""
    x = np.asarray(deltas, dtype=float).ravel()
    rng = np.random.default_rng(2026)
    means = np.empty(10000)
    for start in range(0, len(means), 100):
        means[start : start + 100] = rng.choice(x, (100, x.size)).mean(axis=1)
    return {
        "n_pairs": x.size,
        "mean_db": float(x.mean()),
        "ci95_db": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def summarize(rows):
    trials = passing(rows)
    out = {
        "attempted": len(rows),
        "passing": len(trials),
        "base_pass_rate": len(trials) / len(rows) if rows else None,
    }
    if not trials:
        return out

    branches = out["branches"] = {}
    for b in BRANCHES:
        optical = [r["m0"][b] for r in trials]
        imaging = [r["restoration"][b] for r in trials]
        metrics = branches[b] = {
            "all_gates_pass_rate": np.mean([m["all_gates_pass"] for m in optical]),
            **{
                k: np.mean([m["physical_efficiency"][k] for m in optical])
                for k in ("bare_glass_mass_g", "n_elements")
            },
            **{
                k: np.mean([m["efficacy"][k] for m in optical])
                if all(m["efficacy"][k] is not None for m in optical)
                else None
                for k in ("Q30_mtf_mean", "Q30_cvar05")
            },
            **{k: np.mean([m[k] for m in imaging]) for k in PROBES},
            "regimes": {},
        }
        for regime in REGIMES:
            scores = [m["regimes"][regime] for m in imaging]
            pooled = metrics["regimes"][regime] = {
                "ssim_net_mean": np.mean([s["ssim_net_mean"] for s in scores])
            }
            for method in ("net", "wiener"):
                key = f"pooled_psnr_{method}_db"
                # Equal image counts and crop sizes. Pool MSE before converting to dB.
                pooled[key] = -10 * np.log10(
                    np.mean([10 ** (-s[key] / 10) for s in scores])
                )

    out["wiener_2d_over_poly_mtf"] = {
        k: branches[WIENER][k] / branches[POLY][k] if branches[POLY][k] else None
        for k in PROBES
    }
    paired = out["wiener_2d_minus_poly_mtf"] = {}
    for regime in REGIMES:
        paired[regime] = {}
        for method in ("net", "wiener"):
            key = f"per_img_psnr_{method}"
            c, b = [
                np.asarray(
                    [r["restoration"][branch]["regimes"][regime][key] for r in trials]
                )
                for branch in (WIENER, POLY)
            ]
            if c.shape != b.shape:
                raise ValueError("Unpaired PSNR arrays")
            paired[regime][method] = paired_bootstrap(c - b)
    return out


def scorecard(summary):
    if not summary["passing"]:
        return {"decision": "insufficient_data"}
    return {
        "decision": "unscored",
        "reason": "RESEARCH_PLAN.md specifies the comparison but no numerical decision rule.",
        "both_polished_pass_all_seeds": all(
            summary["branches"][b]["all_gates_pass_rate"] == 1 for b in (POLY, WIENER)
        ),
        "positive_ci_lower_bound": {
            reg: {method: stats["ci95_db"][0] > 0 for method, stats in methods.items()}
            for reg, methods in summary["wiener_2d_minus_poly_mtf"].items()
        },
        "probe_ratios": summary["wiener_2d_over_poly_mtf"],
    }


def print_summary(name, summary):
    print(f"\n{name}   passing bases {summary['passing']}/{summary['attempted']}")
    if not summary["passing"]:
        return
    print("branch          pass    g  elem    Q30   CVaR   MTF50   DL   gain")
    for b, m in summary["branches"].items():
        q_mean, q_tail = (
            m[k] if m[k] is not None else np.nan for k in ("Q30_mtf_mean", "Q30_cvar05")
        )
        print(
            f"{b:14} {m['all_gates_pass_rate']:5.0%} {m['bare_glass_mass_g']:4.0f} "
            f"{m['n_elements']:5.1f} {q_mean:6.3f} {q_tail:6.3f} "
            f"{m[PROBES[0]]:7.2f} {m[PROBES[1]]:5.3f} {m[PROBES[2]]:5.3f}"
        )
    print(
        "photon  branch          net dB  Wiener dB   SSIM   net delta dB [95% CI] vs poly"
    )
    for reg in REGIMES:
        delta = summary["wiener_2d_minus_poly_mtf"][reg]["net"]
        lo, hi = delta["ci95_db"]
        for b, m in summary["branches"].items():
            s = m["regimes"][reg]
            diff = (
                f"{delta['mean_db']:+.3f} [{lo:+.3f}, {hi:+.3f}]" if b == WIENER else ""
            )
            print(
                f"{reg:7} {b:14} {s['pooled_psnr_net_db']:7.3f} "
                f"{s['pooled_psnr_wiener_db']:10.3f} {s['ssim_net_mean']:6.4f}   {diff}"
            )


def main(argv=None):
    a = parse_args(argv)
    dev = torch.device(a.device)
    train, test = split_images(a)
    config = {
        k: str(v.resolve()) if isinstance(v, Path) else v
        for k, v in vars(a).items()
        if k not in ("resume", "workers", "output")
    }
    config.update(
        train=[p.name for p in train],
        evaluation=[p.name for p in test],
        image_sha256=[digest(p) for p in train + test],
        source_sha256={
            p.name: digest(p)
            for p in sorted(Path(evaluator.__file__).parent.glob("*.py"))
        },
        catalog_sha256=evaluator.load_frozen_catalog()["sha256"],
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        evaluator_sha256=evaluator.evaluator_sha256(),
        runner_sha256=digest(Path(__file__)),
    )
    state = {"config": config, "specs": {}}
    if a.resume and a.output.exists():
        state = json.loads(a.output.read_text())
        if state["config"] != config:
            raise ValueError("Incompatible checkpoint configuration or image split")

    for name in a.specs:
        spec = state["specs"].setdefault(name, {"rows": []})
        rows = spec["rows"]
        for row in rows:
            for b, expected in row["sha256"].items():
                path = lens_path(a, name, b, row["seed"])
                if digest(path) != expected:
                    raise ValueError(f"Prescription changed since checkpoint: {path}")
        if "selection" not in spec:
            for seed, base in bases(a, name, rows):
                rows.append(optical_trial(a, name, seed, base, dev))
                save_json(a.output, state)
            spec["selection"] = select_lenses(a, name, passing(rows), dev)
            save_json(a.output, state)

        for i, row in enumerate(passing(rows)):
            if "restoration" not in row:
                collect = i == 0 or row["seed"] == spec["selection"]["best_pair_seed"]
                row["restoration"] = restore(a, name, row, dev, train, test, collect)
                save_json(a.output, state)

        spec["summary"] = summarize(rows)
        if a.stage == "m3_pilot":
            state.setdefault("m3_criteria_check", {})[name] = scorecard(spec["summary"])
        save_json(a.output, state)
        print_summary(name, spec["summary"])


if __name__ == "__main__":
    main()
