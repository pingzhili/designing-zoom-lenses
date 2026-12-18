"""Warm kernel benchmarks for the 24–70 mm f/4 zoom. Run from the project root."""

# Configure BLAS and Numba before importing numerical libraries.
# ruff: noqa: E402
import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# Keep compiled solver caches outside the source tree, including in spawned workers.
if "NUMBA_CACHE_DIR" not in os.environ:
    _cache = tempfile.TemporaryDirectory()
    os.environ["NUMBA_CACHE_DIR"] = _cache.name

import numba as nb
import numpy as np
import torch

import codesign_gpu as gpu
import diff_optics
import solvers as s
from spec_ladder import SPECS
from zoom_synthesis import synthesize_spec_only

SPEC = SPECS["dev_24_70_f4"]
JACS = 20


def timed(fn, repeats, device="cpu"):
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(repeats):
        result = fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return 1000 * (perf_counter() - start) / repeats, result


def bundles(bp):
    """Five field angles and 13 pupil samples per wavelength, aimed paraxially."""
    glass = np.asarray(bp["glass_idx"])
    indices = np.ones((len(glass) + 1, 5))
    indices[1:][glass >= 0] = s.CAT_N5S[glass[glass >= 0]]
    c, k, a4, a6, a8 = (np.asarray(bp[key], np.float64)
                         for key in ("curvs", "conics", "a4s", "a6s", "a8s"))
    for f, fno, gaps in zip(SPEC.f_anchors_mm, SPEC.fno_anchors, bp["cam_gaps_mm"]):
        th = np.array(bp["thicks_base"], np.float64)
        th[list(bp["zoom_gap_indices"])] = gaps
        _, _, epl, _ = s._paraxial_nb(c, th, indices[:, 3], bp["stop_idx"])
        tan = np.repeat(s.FIELD_FRACS_SOLVER, 13) * SPEC.sensor_half_diag_mm / f
        cos = 1 / np.sqrt(1 + tan**2)
        radius = f / (2 * fno)
        x = radius * np.tile(s.PX_SOLVER, 5)
        y = radius * np.tile(s.PY_SOLVER, 5) * cos - epl * tan
        yield np.stack((x, y, tan * cos, cos)), (c, th, k, a4, a6, a8), indices


@nb.njit
def newton(x, y, m, n, surfaces, indices):
    c, th, k, a4, a6, a8 = surfaces
    z = dx = 0.0
    for i in range(len(c)):
        if n <= 0.05:
            return False, 0., 0., i
        x, y, z = x + dx * (-z / n), y + m * (-z / n), 0.
        # The ninth sag evaluation supplies the normal after eight corrections.
        for j in range(9):
            r = x*x + y*y
            disc = 1 - (1 + k[i]) * (c[i]*c[i]) * r
            root = math.sqrt(max(disc, 1e-5))
            slope = .5*c[i]/root + 2*a4[i]*r + 3*a6[i]*(r*r) + 4*a8[i]*(r*r*r)
            if j == 8:
                break
            sag = c[i]*r/(1 + root) + a4[i]*(r*r) + a6[i]*(r*r*r) + a8[i]*((r*r)**2)
            d = n - 2*slope*(x*dx + y*m)
            if abs(d) <= 1e-6:
                d = math.copysign(1e-6, d + 1e-12)
            ds = max(-50., min(50., (sag-z)/d))
            x, y, z = x + dx*ds, y + m*ds, z + n*ds
        if disc <= 1e-5 or r >= 250**2:
            return False, 0., 0., i + 1
        u, v = -2*x*slope, -2*y*slope
        length = math.sqrt(u*u + v*v + 1)
        u, v, w = u/length, v/length, 1/length
        dot = dx*u + m*v + n*w
        mu = indices[i] / indices[i+1]
        ct2 = 1 - mu*mu*max(0., 1-dot*dot)
        if ct2 <= 1e-4:
            return False, 0., 0., i + 1
        q = math.copysign(math.sqrt(ct2), dot) - mu*dot
        dx, m, n = mu*dx + q*u, mu*m + q*v, mu*n + q*w
        norm = math.sqrt(dx*dx + m*m + n*n + 1e-18)
        dx, m, n = dx/norm, m/norm, n/norm
        z -= th[i]
    return n > .05, x + dx*(-z/n), y + m*(-z/n), len(c)


@nb.njit
def trace_nb(rays, surfaces, indices, mode):
    c, th, k, a4, a6, a8 = surfaces
    nr, ns = rays.shape[1], len(surfaces[0])
    xy = np.empty((5, 2, nr))
    ok = np.ones((5, nr), np.bool_)
    scratch = np.zeros(ns)
    count = 0
    for w in range(5):
        nw = indices[:, w]
        if mode == "simd":
            xy[w, 0], xy[w, 1] = rays[0], rays[1]
            count += s._trace_wl_simd_nb(
                xy[w, 0], xy[w, 1], np.zeros(nr), np.zeros(nr), rays[2].copy(),
                rays[3].copy(), np.zeros(nr), ok[w], np.ones(nr), np.ones(nr),
                np.zeros(nr), np.zeros(nr), scratch, c, th, k, a4, a6, a8, nw)
            continue
        for i in range(nr):
            x, y, m, n = rays[0, i], rays[1, i], rays[2, i], rays[3, i]
            if mode == "newton":
                valid, xi, yi, nc = newton(x, y, m, n, surfaces, nw)
            else:
                out = s._trace_one_nb(x, y, 0., 0., m, n, c, th, k, a4, a6, a8, nw, ns, True, scratch)
                valid, xi, yi, nc = out[0], out[1], out[2], out[-1]
            ok[w, i], xy[w, 0, i], xy[w, 1, i] = valid, xi, yi
            count += nc
    return xy, ok, count


def ladder(data):
    inputs = []
    for rays, surfaces, indices in data:
        x, y, m, n = torch.from_numpy(rays).expand(5, -1, -1).unbind(1)
        zero = torch.zeros_like(x)
        inputs.append((x, y, zero, zero, m, n, *map(torch.from_numpy, surfaces),
                       torch.from_numpy(indices[..., None])))
    ms, refs = timed(lambda: [diff_optics.trace_rays_torch(*a, n_newton=8)
                              for a in inputs], 3)
    total = sum(r["valid"].numel() for r in refs) * len(data[0][1][0])
    result = {"zooms": len(data), "wavelengths": 5, "rays_per_wavelength": 65,
              "eager": {"ms_eval": ms, "ns_inter": ms*1e6/total, "intersections": total,
                        "survivors": sum(int(r["valid"].sum()) for r in refs)}}
    for mode in ("newton", "citardauq", "simd"):
        ms, outputs = timed(lambda: [trace_nb(*a, mode) for a in data], 20)
        count = common = mismatches = 0
        errors = []
        for ref, (xy, ok, nc) in zip(refs, outputs):
            valid = ref["valid"].numpy()
            mask = valid & ok
            common += int(mask.sum())
            mismatches += int((valid != ok).sum())
            count += nc
            target = np.stack((ref["x_img"].numpy(), ref["y_img"].numpy()), axis=1)
            errors.append(np.abs(xy - target).transpose(0, 2, 1)[mask])
        error = float(np.concatenate(errors).max())
        if mode == "newton" and not error < 1e-11:
            raise AssertionError(f"Newton sensor error {error} mm, {mismatches} validity mismatches")
        result[mode] = dict(ms_eval=ms, ns_inter=ms*1e6/count, intersections=count,
                            common_survivors=common, mask_mismatches=mismatches,
                            max_abs_xy_mm=error)
    return result


def solver(bp, parallel=False):
    runner = s.ZoomProblemRunner(SPEC, bp)
    x, lb, ub, gaps = runner.pack_and_bounds(bp, True, True)
    x = np.clip(x, lb + 1e-8, ub - 1e-8)
    # make_fns dispatches _eval_full_residuals_nb and _eval_jac_nb or _eval_jac_par_nb.
    res, jac = runner.make_fns(bp, gaps, lb, ub, True, True, 1., 1., 160., 260.,
                               .4, 0., .01, .30, parallel_jac=parallel)
    return runner, lambda: res(x), lambda: jac(x)


def jacobians(bp):
    runner, res, serial = solver(bp)
    other, _, parallel = solver(bp, True)
    results = {}
    for name, fn, owner, repeats in (("res", res, runner, 20), ("jac_serial", serial, runner, 3),
                                     ("jac_parallel", parallel, other, 3)):
        before = owner.ray_intersections
        ms, value = timed(fn, repeats)
        count = (owner.ray_intersections - before) // (repeats + 1)
        results[name] = dict(ms_eval=ms, intersections=count, ns_inter=ms*1e6/count)
        if name == "jac_serial":
            reference = value
    results["parallel_speedup"] = results["jac_serial"]["ms_eval"] / results["jac_parallel"]["ms_eval"]
    results["max_abs_jac_diff"] = float(np.abs(reference - value).max())
    return results


def init_worker(barrier):
    global ready
    ready = barrier
    torch.set_num_threads(1)
    nb.set_num_threads(1)


def run_seed(seed):
    _, _, jac = solver(synthesize_spec_only(SPEC, seed))
    jac()
    ready.wait(timeout=600)
    start = perf_counter()
    for _ in range(JACS):
        jac()
    return start, perf_counter()


def scaling(limit):
    ctx = mp.get_context("spawn")
    rows = []
    for workers in sorted({n for n in (1, 4, 8, 16) if n <= limit} | {limit}):
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker,
                                 initargs=(ctx.Barrier(workers),)) as pool:
            spans = list(pool.map(run_seed, range(workers)))
        wall = max(b for a, b in spans) - min(a for a, b in spans)
        rate = workers * JACS / wall
        if workers == 1:
            baseline = rate
        rows.append(dict(workers=workers, jac_per_seed=JACS, wall_s=wall,
                         jac_per_s=rate, speedup=rate/baseline))
    return rows


def diffraction(data, device):
    # Trace a dense on-axis pupil at the wide end once, outside the MDFT timing.
    _, surfaces, indices = data[0]
    c, th, k, a4, a6, a8 = (torch.as_tensor(v, device=device) for v in surfaces)
    aspheres = np.flatnonzero(np.any(np.stack(surfaces[2:]) != 0, axis=0)).tolist()
    u = torch.linspace(-1, 1, 84, device=device, dtype=torch.float64)
    y, x = (v.flatten().expand(5, -1) for v in torch.meshgrid(u, u, indexing="ij"))
    pupil = x.square() + y.square() <= 1
    radius = SPEC.f_anchors_mm[0] / (2 * SPEC.fno_anchors[0])
    xi, yi, dx, m, opl, live = gpu._trace(
        x*radius, y*radius, torch.zeros_like(x), torch.ones_like(x),
        (c, k, a4, a6, a8), th, torch.as_tensor(indices[..., None], device=device), aspheres)
    area = gpu._cell_area(*(v.view(5, 84, 84) for v in (dx, m, live & pupil))).flatten(1)
    if not (area.sum(1) > 0).all():
        raise ValueError("Empty diffraction pupil")
    wave = 2*math.pi / torch.as_tensor(s.SOLVER_WL_MM[:, None], device=device)
    grid = torch.linspace(-.03, .03, 193, dtype=torch.float64, device=device)
    args = (opl - dx*xi - m*yi, dx, m, area, wave, grid)
    full, psf = timed(lambda: gpu._mdft(*args, use_mixed_precision=False), 5, device)
    mixed, approx = timed(lambda: gpu._mdft(*args, use_mixed_precision=True), 5, device)

    def mtf30(p):
        axes = torch.stack((p.sum(-1), p.sum(-2)))
        return (axes.to(torch.complex128) @ torch.exp(-2j*math.pi*30*grid)).abs() / axes.sum(-1)

    return dict(n_grid=84, psf_size=193, wavelengths=5, complex128_ms_bundle=full,
                mixed_ms_bundle=mixed, speedup=full/mixed,
                max_abs_psf=float((psf - approx).abs().max()),
                max_abs_mtf30=float((mtf30(psf) - mtf30(approx)).abs().max()))


def training(device):
    torch.manual_seed(0)
    model = gpu.ZoomCondRestorer().to(device).train()
    raw, rgb, prior, target = [torch.rand(16, ch, 128, 128, device=device)
                               for ch in (1, 3, 3, 3)]
    cond = torch.rand(16, 4, device=device)

    def step(amp):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device, dtype=torch.bfloat16, enabled=amp):
            loss = torch.nn.functional.mse_loss(model(raw, rgb, prior, cond), target)
        loss.backward()

    result = dict(batch_size=16, patch_size=128, steps=50)
    for name, amp in (("float32", False), ("bfloat16", True)):
        if amp and device == "cuda" and not torch.cuda.is_bf16_supported():
            result.update(bfloat16=None, speedup=None, reason="CUDA BF16 unavailable")
            return result
        ms, _ = timed(lambda: step(amp), 50, device)
        result[name] = dict(ms_step=ms, patches_per_s=16000/ms)
    result["speedup"] = result["float32"]["ms_step"] / result["bfloat16"]["ms_step"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/acceleration_bench.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    hw = dict(processor=platform.processor(), machine=platform.machine(), cpu_count=os.cpu_count(),
              platform=platform.platform(), requested_device=args.device, device=device,
              numba_threads=nb.get_num_threads(), torch_threads=torch.get_num_threads(),
              openblas_threads=1, python=platform.python_version(), torch=torch.__version__,
              numba=nb.__version__, numpy=np.__version__, cuda=torch.version.cuda)
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        hw.update(gpu=props.name, vram_bytes=props.total_memory)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    ms, bp = timed(lambda: synthesize_spec_only(SPEC, 0), 3)
    data = list(bundles(bp))
    report = dict(hardware=hw, spec=SPEC.name, seed=0, synthesis_ms=ms,
                  tracing=ladder(data), solver=jacobians(bp), scaling=scaling(args.workers),
                  mdft=diffraction(data, device), training=training(device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
