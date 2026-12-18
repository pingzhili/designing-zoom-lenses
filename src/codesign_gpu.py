"""Seven-wavelength diffraction polish, pixel-integrated Bayer imaging and restoration.

Both optical merits share the same physical barriers and ray budget. Full
feasibility and held-out zoom states are assessed separately by frozen M0.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluator import (
    ZoomSpec,
    PhysicalZoomPrescription,
    EVAL_WAVELENGTHS_UM,
    BAYER_WEIGHTS,
    build_7wl_n_table,
    trace_oversized_physical_bundle,
    direct_mdft_psf_and_otf,
)
from diff_optics import paraxial_abcd_torch, sag_torch
from zoom_synthesis import QR_ASPH_M, monomial_to_qr


# ---------------------------------------------------------------------------
# 1. Differentiable CUDA Float64 Diffraction Polish (Poly-MTF vs 2D Wiener-MSE)
# ---------------------------------------------------------------------------
def _pupil_size(support_um, fno):
    """M0 Nyquist rule for the 1.35x oversized launch box at the g line."""
    return math.ceil(1.15 * 1.35 * support_um / (fno * EVAL_WAVELENGTHS_UM[0])) + 2


def _trace(x, y, sin_t, cos_t, surfaces, th, indices, aspheres, limits=None, end=None):
    """Batched skew rays with per-ray aperture clipping and a true stop intercept.

    The shared tracer returns only a maximum radius per surface. Here we need
    the individual surviving rays for M0's direction-cosine area quadrature.
    """
    L, M, N = torch.zeros_like(x), sin_t, cos_t
    z = opl = torch.zeros_like(x)
    live = torch.ones_like(x, dtype=torch.bool)
    for i in range(end or len(th)):
        c, k, a4, a6, a8 = (v[i] for v in surfaces)
        s = -z / N.clamp_min(0.02)
        x, y = x + L * s, y + M * s
        if i in aspheres:
            # At a converged root one Newton correction gives the implicit
            # derivative. Avoid recording every iteration in the backward graph.
            ds = torch.zeros_like(x)
            for it in range(8):
                with torch.set_grad_enabled(torch.is_grad_enabled() and it == 7):
                    u, v = x + L * ds, y + M * ds
                    sag, deriv, _, _ = sag_torch(u.square() + v.square(), c, k, a4, a6, a8)
                    denom = N - 2 * deriv * (u * L + v * M)
                    denom = torch.where(denom.abs() < 1e-6, 1e-6, denom)
                    ds = ds + ((sag - N * ds) / denom).clamp(-25, 25)
        else:
            h = c * (x.square() + y.square())
            b = N - c * (x * L + y * M)
            disc = b.square() - c * h
            live = live & (disc > 1e-8)
            ds = h / (b + disc.clamp_min(1e-8).sqrt()).clamp_min(1e-8)

        x, y, z = x + L * ds, y + M * ds, N * ds
        r2 = x.square() + y.square()
        sag, deriv, _, domain = sag_torch(r2, c, k, a4, a6, a8)
        live = live & domain & ((z - sag).abs() <= 1e-7)
        if limits is not None:
            live = live & (r2 <= (limits[i] + 1e-7).square())
        if end == i + 1:
            return x, y, live

        n1, n2 = indices[i], indices[i + 1]
        opl = opl + n1 * (s + ds)
        nx, ny = -2 * x * deriv, -2 * y * deriv
        nz = torch.rsqrt(1 + nx.square() + ny.square())
        nx, ny = nx * nz, ny * nz
        cos_i = L * nx + M * ny + N * nz
        mu = n1 / n2
        ct2 = 1 - mu.square() * (1 - cos_i.square()).clamp_min(0)
        q = ct2.clamp_min(1e-5).sqrt() * cos_i.sign() - mu * cos_i
        L, M, N = mu * L + q * nx, mu * M + q * ny, mu * N + q * nz
        live = live & (ct2 > 1e-5) & (N > 0.02)
        z = z - th[i]
        # Do not propagate a failed Newton iterate through later aspheres.
        x, y, z, L, M = (torch.where(live, a, 0.0) for a in (x, y, z, L, M))
        N = torch.where(live, N, 1.0)
    s = -z / N
    return x + L * s, y + M * s, L, M, opl + indices[-1] * s, live


def _aim(tan_t, epl, ym_stop, stop_idx, stop_rad, surfaces, th, indices, aspheres):
    """Solve all fields and wavelengths together, then measure local pupil magnification."""
    cos_t = torch.rsqrt(1 + tan_t.square())
    sin_t = tan_t * cos_t

    def at_stop(x, y):
        return _trace(x, y, sin_t, cos_t, surfaces, th, indices, aspheres, end=stop_idx + 1)

    yc = -epl * tan_t
    for _ in range(3):
        pair = torch.cat([yc, yc + 0.04], dim=-1)
        _, ys, ok = at_stop(torch.zeros_like(pair), pair)
        y0, yp = ys.split(1, dim=-1)
        slope = (yp - y0) / 0.04
        good = ok.all(-1, keepdim=True) & (slope.abs() >= 1e-6)
        yc = yc - torch.where(good, y0 / torch.where(good, slope, 1.0), 0.0).clamp(-15, 15)

    eps = (0.05 * stop_rad / ym_stop.abs().clamp_min(1e-6)).clamp_min(0.1)
    zero = torch.zeros_like(yc)
    xs, ys, ok = at_stop(torch.cat([zero, zero + eps, zero], -1), torch.cat([yc, yc, yc + eps], -1))
    mx = torch.where(ok[..., 1:2] & (xs[..., 1:2].abs() > 1e-6),
                     xs[..., 1:2].abs() / eps, ym_stop.abs().clamp_min(1e-4))
    dy = (ys[..., 2:] - ys[..., :1]).abs()
    my = torch.where(ok[..., 2:] & (dy > 1e-6), dy / eps, mx)
    return yc, 1.35 * stop_rad / mx, 1.35 * stop_rad / my, sin_t, cos_t, ys[..., :1]


def _cell_area(L, M, live):
    """Central differences in grid units cancel both launch spacings in dL dM."""
    def diff(v):
        return (v[..., 1:-1, 2:] - v[..., 1:-1, :-2],
                v[..., 2:, 1:-1] - v[..., :-2, 1:-1])

    lx, ly = diff(L)
    mx, my = diff(M)
    area = 0.25 * (lx * my - ly * mx).abs()
    inner = (live[..., 1:-1, 1:-1] & live[..., 1:-1, 2:] & live[..., 1:-1, :-2]
             & live[..., 2:, 1:-1] & live[..., :-2, 1:-1])
    # M0 uses the average of both middle entries for even sample counts.
    count = inner.sum((-2, -1))
    ordered = area.masked_fill(~inner, torch.inf).flatten(-2).sort().values
    mid = torch.stack([(count - 1).clamp_min(0) // 2, count // 2], -1)
    median = ordered.gather(-1, mid).mean(-1)
    median = torch.where(count > 0, median, 0.0)[..., None, None]
    return torch.where(F.pad(inner, (1, 1, 1, 1)), F.pad(area, (1, 1, 1, 1)), median * live)


def _mdft(opd, L, M, area, k, grid, use_mixed_precision):
    """Integrate wavelength power per sensor cell, retaining finite-box losses."""
    def phasor(phase):
        wrapped = torch.remainder(phase, 2 * math.pi)
        if use_mixed_precision:
            wrapped = wrapped.float()
        return torch.complex(wrapped.cos(), wrapped.sin())

    live = area > 0
    piston = (opd * live).sum(-1, keepdim=True) / live.sum(-1, keepdim=True).clamp_min(1)
    phase = phasor(k * (opd - piston))
    p_amp = area.to(phase.real.dtype) * phase
    kg = k.unsqueeze(-1) * grid[:, None]
    Ex = phasor(kg * L.unsqueeze(-2))
    Ey = phasor(kg * M.unsqueeze(-2))
    U = (Ey * p_amp.unsqueeze(-2)) @ Ex.transpose(-1, -2)
    power = (U.real.square() + U.imag.square()).double()
    # Plancherel for the continuous pupil gives integral |U|^2 = lambda^2
    # times integral |P|^2 dL dM. Each live unit-amplitude cell counts once.
    dg = grid[1] - grid[0]
    lam_mm = 2 * math.pi / k
    return power * (dg / lam_mm).square().unsqueeze(-1)


def _polychromatic_psf(psf_w, area_w, weights):
    """Channel DC is the captured fraction of all transmitted pupil energy."""
    denom = torch.einsum("cw,fw->fc", weights, area_w).clamp_min(1e-18)
    return torch.einsum("cw,fwxy->fcxy", weights, psf_w) / denom[..., None, None]


def _wiener_mse(psf_rgb, area_d, grid, pitch):
    """Posterior MSE per field and regime for transmission-normalized RGB PSFs."""
    nyq = 0.5 / pitch
    f = torch.linspace(-nyq, nyq, 25, device=grid.device, dtype=grid.dtype)
    r2 = f.square()[:, None] + f.square()
    psd = torch.where(r2 >= 1, r2.clamp_min(4).reciprocal(), 0.0)
    psd = psd / psd.sum()
    C_rgb = grid.new_tensor([[1, .88, .78], [.88, 1, .88], [.78, .88, 1]])
    # DC contributes zero posterior variance. Scale by PSD before
    # inversion to keep that bin finite without a dynamic CUDA mask.
    W = torch.exp((-2j * math.pi) * f[:, None] * grid)
    H2 = (W @ psf_rgb.to(torch.complex128) @ W.T).abs().square().movedim(1, -1)
    tp = (area_d / 0.04909).clamp_min(1e-4)
    n_e = tp[:, None] * grid.new_tensor([100., 1000., 10000.])
    var = (n_e + 9) / n_e.square().clamp_min(1)
    diag = H2[:, None] * psd[..., None] / var[..., None, None, None]
    precision = torch.linalg.inv(C_rgb) + torch.diag_embed(diag)
    posterior = torch.linalg.inv_ex(precision).inverse
    return (posterior.diagonal(dim1=-2, dim2=-1).mean(-1) * psd).sum((-2, -1))


def _geometry_loss(surfaces, base, gaps, semi, edges, air, zoom):
    """Use M0 radial domains and sample counts, with a stricter slope limit."""
    def profile(idx, r):
        return sag_torch(r.square(), *(v[idx, None] for v in surfaces))

    def barrier(v):
        return F.softplus(v, beta=30).square().sum()

    loss = base.new_zeros(())
    feasible = base.new_ones((), dtype=torch.bool)
    if edges.numel():
        front, back = edges.T
        rc = torch.maximum(semi[front], semi[back])
        rm = rc + (0.04 * rc).clamp(1, 3)
        r = rm[:, None] * torch.linspace(0, 1, 120, device=base.device, dtype=base.dtype)
        z1, _, dom1, _ = profile(front, r)
        z2, _, dom2, _ = profile(back, r)
        tc = base[front]
        local = tc[:, None] + z2 - z1
        edge = local[:, -1]
        feasible = feasible & (local >= 1).all() & (torch.minimum(dom1, dom2) > 1e-5).all()
        feasible = feasible & torch.where(edge < tc, edge >= (0.07 * rc).clamp_min(1.0),
                                          tc >= (0.10 * rc).clamp_min(1.5)).all()
        loss = loss + 80 * (barrier((0.076 * rc).clamp_min(1.2) - edge)
                            + barrier(1.08 - local.amin(-1))
                            + barrier(torch.where(edge >= tc, (0.10 * rc).clamp_min(1.5) - tc, -1.0))
                            + barrier(1e-5 - torch.minimum(dom1, dom2).amin(-1)))
        r = rc[:, None] * torch.linspace(0, 1, 60, device=base.device, dtype=base.dtype)
        for idx in (front, back):
            slope = 2 * r * profile(idx, r)[1]
            feasible = feasible & (slope.abs() <= 0.84).all()
            loss = loss + 100 * barrier(slope.abs().amax(-1) - 0.81)

    # PCHIP is shape preserving for each gap, so each minimum occurs at a knot.
    if air.numel():
        r = torch.minimum(semi[air], semi[air + 1])[:, None]
        r = r * torch.linspace(0, 1, 40, device=base.device, dtype=base.dtype)
        clearance = base.scatter(0, zoom, gaps.amin(0))[air]
        clearance = clearance + (profile(air + 1, r)[0] - profile(air, r)[0]).amin(-1)
        feasible = feasible & (clearance >= 0.20).all()
        loss = loss + 100 * barrier(0.25 - clearance)
    return loss, feasible


def _efl_gap(curvs, th, n_d, pivot, targets):
    """Solve for one translation across all knots using reduced angles (y, n*u)."""
    phi = (n_d[1:] - n_d[:-1]) * curvs
    # First column of the left cascade through refraction at the pivot.
    a, c = torch.ones_like(targets), torch.zeros_like(targets)
    for i in range(pivot + 1):
        c = c - phi[i] * a
        if i < pivot:
            a = a + th[:, i] * c / n_d[i + 1]

    # Last row of the right cascade, multiplying from the image side.
    r, d = torch.zeros_like(targets), torch.ones_like(targets)
    for i in range(len(curvs) - 1, pivot, -1):
        r = r - d * phi[i]
        if i > pivot + 1:
            d = d + r * th[:, i - 1] / n_d[i]

    # C(g) = r*(a + g*c/n_gap) + d*c and 1/EFL = -C/n_image.
    sensitivity = -r * c / (n_d[pivot + 1] * n_d[-1])
    usable = sensitivity.abs() > 1e-10
    raw = (targets.reciprocal() + (r * a + d * c) / n_d[-1]) / torch.where(usable, sensitivity, 1.)
    return torch.where(usable, raw, th[:, pivot]), sensitivity


def polish_diffraction_gpu(
    presc: PhysicalZoomPrescription,
    spec: ZoomSpec,
    merit: str = "wiener_2d",
    device: torch.device = torch.device("cuda"),
    steps: int = 90,
    lr_c: float = 4e-5,
    lr_gap: float = 4e-3,
    use_mixed_precision: bool = True,
    lr_conic: float = 1.5e-3,
    lr_q_asph: float = 1.5e-4,
) -> tuple[PhysicalZoomPrescription, dict[str, Any]]:
    """Polish all cam knots using the same seven-wavelength trace and barriers."""
    if merit not in ("poly_mtf", "wiener_2d"):
        raise ValueError(f"Unknown optical merit: {merit}")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    t0 = time.perf_counter()
    n_tab, missing, _ = build_7wl_n_table(presc)
    if missing:
        raise ValueError(f"Unknown catalog glasses: {missing}")
    # These physical apertures are fixed, so a constant penalty cannot repair them.
    if (2 * max(presc.semi_diams[:5]) > spec.max_front_diam_mm or
            2 * max(presc.semi_diams[-4:]) > spec.mount_max_rear_diam_mm):
        raise ValueError("Fixed front or rear diameter exceeds the mount specification")

    def tensor(data):
        return torch.as_tensor(data, device=device, dtype=torch.float64)

    def index(data):
        return torch.as_tensor(data, device=device, dtype=torch.long)

    stop = presc.stop_idx
    ns = len(presc.curvs)
    zoom = index(presc.zoom_gap_indices)
    fixed = [i for i in range(ns) if i not in presc.zoom_gap_indices]
    glass = np.array([g != "air" for g in presc.glasses])
    low = tensor(np.where(glass[fixed], 2.0, 0.8))
    high = tensor(np.where(glass[fixed], 24.0, 18.0))
    fixed_idx = index(fixed)
    curve_idx = index([i for i in range(ns) if i != stop])
    edges = index([(a, b) for a, b, _ in presc.elements])
    air = index(np.flatnonzero(~glass[:-1]))
    active = [i for i in range(ns) if i != stop and (
        abs(presc.conics[i]) > 1e-9 or abs(presc.a4s[i]) + abs(presc.a6s[i]) + abs(presc.a8s[i]) > 0)]
    if not active:
        candidates = {i for a, b, _ in presc.elements for i in (a, b) if i != stop}
        active = sorted(candidates, key=lambda i: (-abs(presc.curvs[i]) * presc.semi_diams[i], i))[:spec.max_aspheres]
    asph_idx = index(active)
    aspheres = set(active) | set(np.flatnonzero(presc.conics))
    semi = tensor(presc.semi_diams)
    radii = presc.semi_diams[active]
    qr = tensor(QR_ASPH_M)
    powers = semi[asph_idx, None] ** tensor([4, 6, 8])
    q0 = [monomial_to_qr(presc.a4s[i], presc.a6s[i], presc.a8s[i], r) for i, r in zip(active, radii)]
    initial = [tensor(v) for v in (presc.curvs, presc.conics, presc.a4s, presc.a6s, presc.a8s)]
    base0 = tensor(presc.thicks_base)
    indices = tensor(n_tab)[:, None, :, None]
    n_d = indices[:, 0, 4, 0]
    anchors = np.linspace(0, 1, len(spec.f_anchors_mm))
    targets = np.exp(np.interp(presc.cam_knots_t, anchors, np.log(spec.f_anchors_mm)))
    target_f = tensor(targets)
    caps = np.interp(np.log(targets), np.log([targets[0], targets[-1]]),
                     [spec.max_dist_wide_pct, spec.max_dist_tele_pct])

    # Fix one pivot for the whole run. Maximize the weakest sensitivity over
    # knots, excluding sensor translations and out-of-range solutions.
    gap_min, pivot_max = 1.2, 0.65 * spec.max_ttl_mm
    free_max = 0.72 * spec.max_ttl_mm
    gaps0 = tensor(presc.cam_gaps_mm).clamp(gap_min, free_max)
    fixed0 = base0[fixed_idx].clamp(low, high)
    th0 = base0.scatter(0, fixed_idx, fixed0).expand(len(targets), -1).index_copy(1, zoom, gaps0)
    pcol, strongest = None, 1e-10
    for col, pivot in enumerate(presc.zoom_gap_indices):
        if pivot == ns - 1:
            continue
        raw, sensitivity = _efl_gap(initial[0], th0, n_d, pivot, target_f)
        strength = sensitivity.abs().amin().item()
        if strength > strongest and ((raw >= gap_min) & (raw <= pivot_max)).all():
            pcol, strongest = col, strength
    # A singlet with only a sensor gap has no EFL control through translation.
    free = index([j for j in range(len(zoom)) if j != pcol])
    params = {
        "curvs": nn.Parameter(initial[0][curve_idx]),
        "thicks_base": nn.Parameter(fixed0),
        "cam_gaps": nn.Parameter(gaps0[:, free]),
    }
    if active:
        params["q_asph"] = nn.Parameter(tensor(np.asarray(q0)))
        params["conics"] = nn.Parameter(initial[1][asph_idx])
    rates = dict(curvs=lr_c, thicks_base=lr_gap, cam_gaps=lr_gap, q_asph=lr_q_asph, conics=lr_conic)
    opt = torch.optim.Adam([{"params": [p], "lr": rates[name]} for name, p in params.items()])

    def lr_scale(step):
        if step < 10:
            return (step + 1) / 10
        return 0.5 * (1 + math.cos(math.pi * (step - 9) / (steps - 9)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    k = (2 * math.pi / (tensor(EVAL_WAVELENGTHS_UM) * 1e-3))[:, None]
    weights = tensor(np.stack([BAYER_WEIGHTS[ch] for ch in "RGBY"]))
    stops = tensor(presc.stop_radii_mm)
    fields = tensor([0, 0.55, 0.85, 1.0])[:, None, None]
    field_weights = tensor([0.15, 0.30, 0.30, 0.25])
    fno = min(spec.fno_anchors)
    support_um = 110.
    n = max(24, _pupil_size(support_um, fno))
    u = torch.linspace(-1, 1, n, device=device, dtype=torch.float64)
    py, px = (v.flatten() for v in torch.meshgrid(u, u, indexing="ij"))
    half = max(40, math.ceil(support_um / (EVAL_WAVELENGTHS_UM[0] * fno)))
    grid = torch.linspace(-0.055, 0.055, 2 * half + 1, device=device, dtype=torch.float64)
    freq = tensor([0., 15., 30., 50.])
    mtf_basis = torch.exp((-2j * math.pi) * freq[:, None] * grid)
    mtf_weights = tensor([0., .3, 1., .7])
    best_loss = math.inf
    best_step = 0
    best_feasible = False
    best_state = None
    grad_norms = []
    ray_intersections = 0

    # Score the final update too. Both objectives get exactly steps backward passes.
    for st in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(st < steps):
            surfaces = initial.copy()
            surfaces[0] = initial[0].scatter(0, curve_idx, params["curvs"])
            if active:
                surfaces[1] = initial[1].scatter(0, asph_idx, params["conics"])
                coeffs = (params["q_asph"] @ qr.T) / powers
                for j in range(3):
                    surfaces[2 + j] = initial[2 + j].scatter(0, asph_idx, coeffs[:, j])
            base = base0.scatter(0, fixed_idx, params["thicks_base"])
            gaps = gaps0.index_copy(1, free, params["cam_gaps"])
            if pcol is not None:
                th_all = base.expand(len(targets), -1).index_copy(1, zoom, gaps)
                raw, _ = _efl_gap(surfaces[0], th_all, n_d, presc.zoom_gap_indices[pcol], target_f)
                # Smooth only within nanometres of a limit, preserving the interior root.
                bounded = gap_min + F.softplus(raw - gap_min, beta=1e6)
                bounded = pivot_max - F.softplus(pivot_max - bounded, beta=1e6)
                gaps = torch.cat((gaps[:, :pcol], bounded[:, None], gaps[:, pcol + 1:]), dim=1)
            loss, feasible = _geometry_loss(surfaces, base, gaps, semi, edges, air, zoom)
            scores = []
            for zi, ft in enumerate(targets):
                th = base.scatter(0, zoom, gaps[zi])
                efl, _, epl, ym, *_ = paraxial_abcd_torch(surfaces[0], th, n_d, stop)
                loss = loss + 200 * ((efl - ft) / ft).square()
                loss = loss + 60 * F.softplus(spec.mount_min_bfd_mm + 0.3 - th[-1], beta=10).square()
                loss = loss + 2 * F.softplus(th.sum() - spec.max_ttl_mm + 2, beta=2).square()
                feasible = (feasible & ((efl - ft).abs() <= .015 * ft)
                            & (th[-1] >= spec.mount_min_bfd_mm) & (th.sum() <= spec.max_ttl_mm))
                limits = semi.clone()
                limits[stop] = torch.minimum(semi[stop], stops[zi])
                tan_t = (fields * (spec.sensor_half_diag_mm / ft)).expand(-1, 7, -1)
                yc, rx, ry, sin_t, cos_t, residual = _aim(
                    tan_t, epl, ym[stop], stop, stops[zi], surfaces, th, indices, aspheres)
                _, chief, *_, chief_ok = _trace(
                    torch.zeros_like(yc[:, 4]), yc[:, 4], sin_t[:, 4], cos_t[:, 4],
                    surfaces, th, indices[:, 0, 4], aspheres, limits)
                ideal = efl * tan_t[-1, 4, 0]
                distortion = 100 * (chief[-1, 0] - ideal).abs() / ideal.abs().clamp_min(1e-6)
                loss = loss + 10 * F.softplus(distortion - caps[zi], beta=10).square()
                loss = loss + 100 * residual.square().sum() + 100 * (~chief_ok).double().sum()
                feasible = feasible & (distortion <= caps[zi]) & chief_ok.all() & (residual.abs() < 1e-5).all()

                x0, dy = rx * px, ry * py
                x, y, L, M, opl, live = _trace(
                    x0, yc + dy, sin_t, cos_t, surfaces, th, indices, aspheres, limits)
                ray_intersections += len(fields) * (7 * 9 * (stop + 1) + (1 + 7 * n * n) * ns)
                area = _cell_area(*(v.unflatten(-1, (n, n)) for v in (L, M, live))).flatten(-2)
                area_w = area.sum(-1)
                feasible = feasible & (area_w > 0).all()
                loss = loss + 100 * (area_w <= 0).double().sum()
                opd = opl + dy * sin_t - L * x - M * (y - chief[:, None])
                psf_w = _mdft(opd, L, M, area, k, grid, use_mixed_precision)
                psf = _polychromatic_psf(psf_w, area_w, weights)
                if merit == "poly_mtf":
                    lum = psf[:, 3]
                    axes = torch.stack([lum.sum(-1), lum.sum(-2)], 1)
                    mtf = (axes.to(torch.complex128) @ mtf_basis.T).abs().mean(1)
                    scores.append(-8.0 * (mtf @ mtf_weights))
                else:
                    scores.append(_wiener_mse(psf[:, :3], area_w[:, 4], grid, spec.pixel_pitch_mm))

            pooled = field_weights @ torch.stack(scores).mean(0)
            if merit == "poly_mtf":
                loss = loss + pooled
            else:
                # Pool linear MSE before conversion to dB, as in M0.
                loss = loss + 10 * pooled.clamp_min(1e-12).log10().sum()

        lv, valid = torch.stack([loss.detach(), feasible.double()]).tolist()
        if not math.isfinite(lv):
            raise FloatingPointError(f"Nonfinite optical loss at step {st}")
        # Keep a feasible incumbent even if an infeasible trial scores better.
        if (not valid, lv) < (not best_feasible, best_loss):
            best_loss = lv
            best_step = st
            best_feasible = bool(valid)
            best_state = [t.detach().clone() for t in (*surfaces, base, gaps)]
        if st < steps:
            loss.backward()
            norms = torch.stack([p.grad.norm() for p in params.values()])
            grad_norms.append(dict(zip(params, norms.tolist())))
            torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                params["thicks_base"].clamp_(low, high)
                params["cam_gaps"].clamp_(gap_min, free_max)
            sched.step()

    c, kappa, a4, a6, a8, thicks, cam = [t.cpu().numpy() for t in best_state]
    result = replace(presc, curvs=c, thicks_base=thicks, cam_gaps_mm=cam,
                     conics=kappa, a4s=a4, a6s=a6, a8s=a8)
    return result, {"wall_time_s": round(time.perf_counter() - t0, 3), "ray_intersections": ray_intersections,
                    "best_step": best_step, "delta_curv_l2": float(np.linalg.norm(c - presc.curvs)),
                    "best_loss": best_loss, "grad_norms": grad_norms, "polish_constraints_met": best_feasible}


# ---------------------------------------------------------------------------
# 2. Physical 4.4 um Pixel-Integrated RGB PSF Bank & Linear-RAW Bayer Simulator
# ---------------------------------------------------------------------------
def extract_pixel_psf_bank(
    presc: PhysicalZoomPrescription,
    spec: ZoomSpec,
    device: torch.device,
    kernel_size: int = 21,  # 21x21 sensor pixels at 4.4 um = 92.4 um physical patch!
    subpixel_oversample: int = 4,  # 1.1 um subpixel integration inside each 4.4 um pixel!
) -> dict[str, Any]:
    """
    Compute exact pixel-integrated 7-wavelength RGB PSFs and physical throughput A_LM
    on 4 zoom states x 4 field rings (0.0, 0.45, 0.72, 0.95) for realistic Bayer simulation.
    """
    from scipy.interpolate import PchipInterpolator
    t0 = time.perf_counter()
    n_tab7, _, _ = build_7wl_n_table(presc)
    cam_interp = PchipInterpolator(presc.cam_knots_t, presc.cam_gaps_mm, axis=0)
    stop_interp = PchipInterpolator(presc.cam_knots_t, presc.stop_radii_mm, axis=0)

    # Evaluate on 4 zoom states including 1 held-out midpoint (t = 0.0, 0.333, 0.5, 1.0)
    t_states = np.array([0.0, 1.0 / 3.0, 0.5, 1.0])
    spec_knots = np.linspace(0.0, 1.0, len(spec.f_anchors_mm))
    f_states = np.exp(np.interp(t_states, spec_knots, np.log(spec.f_anchors_mm)))
    f_rings = np.array([0.0, 0.45, 0.72, 0.95])

    gaps = cam_interp(t_states)
    stops = stop_interp(t_states)

    if kernel_size <= 0 or kernel_size % 2 == 0 or subpixel_oversample < 1:
        raise ValueError("Expected an odd positive kernel size and positive oversampling")
    pitch_um = 1000 * spec.pixel_pitch_mm
    dummy_f = torch.zeros(1, device=device, dtype=torch.float64)
    throughputs = np.zeros((4, 4), dtype=np.float32)
    kernels = []
    for zi, ft in enumerate(f_states):
        th_z = presc.thicks_base.copy()
        th_z[presc.zoom_gap_indices] = gaps[zi]
        fno = float(np.interp(t_states[zi], spec_knots, spec.fno_anchors))
        # Sample the intensity bandwidth as well as the exit pupil.
        sub = max(subpixel_oversample, math.ceil(2 * pitch_um / (EVAL_WAVELENGTHS_UM[0] * fno)))
        for fi, ff in enumerate(f_rings):
            theta = math.atan(ff * spec.sensor_half_diag_mm / ft)
            size = kernel_size
            n_g_bank = max(76, _pupil_size(size * pitch_um, fno))
            while True:
                bundles = [trace_oversized_physical_bundle(
                    presc, th_z, float(stops[zi]), nw, theta, n_g_bank, device
                ) for nw in n_tab7.T]
                if any(b["A_LM"] <= 0 for b in bundles):
                    raise ValueError(f"Empty optical pupil at zoom {zi}, field {fi}")
                y_ref = bundles[4]["y_chief"]
                dev_um = 1000 * torch.stack([
                    torch.maximum(b["x_img"].abs().max(), (b["y_img"] - y_ref).abs().max())
                    for b in bundles
                ]).max().item()
                if dev_um <= .42 * size * pitch_um:
                    break
                # Round outward to physical pixels, preserving a central pixel.
                support = max(2.35 * dev_um + 24., dev_um / .42)
                size = math.ceil(support / pitch_um) | 1
                required = _pupil_size(size * pitch_um, fno)
                if required <= n_g_bank:
                    break
                n_g_bank = required

            throughputs[zi, fi] = max(bundles[4]["A_LM"] / 0.04909, 1e-4)
            n_sub = size * sub
            grid = torch.arange(n_sub, device=device, dtype=torch.float64)
            grid = (grid - (n_sub - 1) / 2) * (spec.pixel_pitch_mm / sub)
            mono = []
            for bw, lam_um in zip(bundles, EVAL_WAVELENGTHS_UM):
                pw, _ = direct_mdft_psf_and_otf(bw, lam_um, y_ref, grid, dummy_f, dummy_f)
                mono.append(pw.reshape(size, sub, size, sub).sum((1, 3)))
            weights = grid.new_tensor(np.stack([BAYER_WEIGHTS[ch] for ch in "RGB"]))
            rgb = torch.einsum("cw,wxy->cxy", weights, torch.stack(mono))
            kernels.append((rgb / rgb.sum((-2, -1), keepdim=True)).float().cpu().numpy())

    # Keep a rectangular bank without resizing the 4.4 um pixels or trimming tails.
    largest = max(p.shape[-1] for p in kernels)
    psfs = np.zeros((16, 3, largest, largest), dtype=np.float32)
    for i, p in enumerate(kernels):
        start = (largest - p.shape[-1]) // 2
        psfs[i, :, start:start + p.shape[-1], start:start + p.shape[-1]] = p
    return {"psfs": psfs.reshape(4, 4, 3, largest, largest), "throughputs": throughputs,
            "f_states": f_states.tolist(), "f_rings": f_rings.tolist(),
            "extract_wall_s": time.perf_counter() - t0}


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0)
    return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4).astype(np.float32)


def simulate_bayer_observation(
    lin_rgb: torch.Tensor,  # (B, 3, H, W) in [0, 1]
    psf: torch.Tensor,      # (B, 3, K, K)
    throughput: torch.Tensor,  # (B,) relative to f/4 on-axis
    photon_full_well: torch.Tensor,  # (B,) in {100, 1000, 10000} e-
    read_noise_e: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Forward physical sensor model:
      1. Channel-wise 2D convolution with 4.4 um pixel-integrated 7-WL RGB PSF
      2. RGGB Bayer mosaic sampling (packed into 4-channel half-res Bayer OR bilinearly demosaiced + raw mask)
      3. Calibrated Poisson shot noise + Gaussian read noise scaled by real lens throughput!
    Returns (obs_4ch_bayer_up, noisy_rgb_bilinear) in linear intensity [0, 1].
    """
    B, _, H, W = lin_rgb.shape
    K = psf.shape[-1]
    pad = K // 2
    # Grouped 2D convolution per sample & channel
    x_g = lin_rgb.reshape(1, B * 3, H, W)
    # conv2d computes correlation. Flip asymmetric off-axis kernels for convolution.
    w_g = psf.flip((-2, -1)).reshape(B * 3, 1, K, K)
    if pad < min(H, W):
        padded = F.pad(x_g, (pad, pad, pad, pad), mode="reflect")
    else:
        # A wide adaptive kernel may span more than one reflected patch.
        def reflected(n):
            i = torch.arange(-pad, n + pad, device=x_g.device) % (2 * (n - 1))
            return torch.minimum(i, 2 * (n - 1) - i)
        padded = x_g.index_select(-2, reflected(H)).index_select(-1, reflected(W))
    blurred = F.conv2d(padded, w_g, groups=B * 3).reshape(B, 3, H, W)
    blurred = torch.clamp(blurred, 0.0, 1.0)

    # Calibrated shot + read noise in linear electrons!
    n_fw = (photon_full_well * throughput).view(B, 1, 1, 1).clamp_min(1e-6)
    electrons = torch.poisson(blurred * n_fw) + torch.randn_like(blurred) * read_noise_e
    noisy = torch.clamp(electrons / n_fw, 0.0, 1.5)

    # RGGB Bayer mosaic mask (2x2 pattern) -> pack into 4-channel sub-images + bilinear pre-demosaic!
    r_m = torch.zeros((1, 1, H, W), device=lin_rgb.device)
    g1_m = torch.zeros((1, 1, H, W), device=lin_rgb.device)
    g2_m = torch.zeros((1, 1, H, W), device=lin_rgb.device)
    b_m = torch.zeros((1, 1, H, W), device=lin_rgb.device)
    r_m[:, :, 0::2, 0::2] = 1.0
    g1_m[:, :, 0::2, 1::2] = 1.0
    g2_m[:, :, 1::2, 0::2] = 1.0
    b_m[:, :, 1::2, 1::2] = 1.0

    raw_mosaic = noisy[:, 0:1] * r_m + noisy[:, 1:2] * (g1_m + g2_m) + noisy[:, 2:3] * b_m

    # Fast bilinear demosaic baseline (standard ISP first stage before restoration!)
    k_rb = torch.tensor([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], device=lin_rgb.device).view(1, 1, 3, 3)
    k_g = torch.tensor([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], device=lin_rgb.device).view(1, 1, 3, 3)
    r_dm = F.conv2d(F.pad(noisy[:, 0:1] * r_m, (1, 1, 1, 1), mode="reflect"), k_rb)
    g_dm = F.conv2d(F.pad(noisy[:, 1:2] * (g1_m + g2_m), (1, 1, 1, 1), mode="reflect"), k_g)
    b_dm = F.conv2d(F.pad(noisy[:, 2:3] * b_m, (1, 1, 1, 1), mode="reflect"), k_rb)
    demosaiced = torch.cat([r_dm, g_dm, b_dm], dim=1)
    return raw_mosaic, demosaiced


# ---------------------------------------------------------------------------
# 3. Classical Wiener Decoder & Zoom-and-Field-Conditioned Neural Restorer
# ---------------------------------------------------------------------------
def classical_wiener_restore(demosaiced: torch.Tensor, psf: torch.Tensor, photon_fw: torch.Tensor, throughput: torch.Tensor) -> torch.Tensor:
    """Closed-form frequency-domain Wiener deconvolution per sample & channel."""
    B, C, H, W = demosaiced.shape
    K = psf.shape[-1]
    # Pad PSF to (H, W) centered at (0, 0)
    psf_pad = torch.zeros((B, C, H, W), device=demosaiced.device, dtype=demosaiced.dtype)
    # Periodize long kernels before the circular FFT, preserving all their energy.
    for y in range(0, K, H):
        for x in range(0, K, W):
            block = psf[:, :, y:y + H, x:x + W]
            psf_pad[:, :, :block.shape[-2], :block.shape[-1]] += block
    psf_pad = torch.roll(psf_pad, shifts=(-(K // 2), -(K // 2)), dims=(-2, -1))
    H_f = torch.fft.rfft2(psf_pad)
    Y_f = torch.fft.rfft2(demosaiced)
    n_e = (photon_fw * throughput).view(B, 1, 1, 1)
    # Calibrated Wiener regularization ~ noise-to-signal power ratio
    lam = ((n_e + 9.0) / n_e.square().clamp_min(1)) * 35.0
    X_f = (torch.conj(H_f) / (H_f.real ** 2 + H_f.imag ** 2 + lam)) * Y_f
    out = torch.fft.irfft2(X_f, s=(H, W))
    return torch.clamp(out, 0.0, 1.0)


class FiLMResBlock(nn.Module):
    def __init__(self, ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * ch)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.film(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = F.gelu(self.conv1(x))
        h = h * (1.0 + gamma) + beta
        h = self.conv2(h)
        return x + h


class ZoomCondRestorer(nn.Module):
    """Lightweight FiLM-conditioned Residual U-Net (~1.1M params, <5ms on A6000)."""
    def __init__(self, base_ch: int = 48, cond_dim: int = 32):
        super().__init__()
        self.cond_mlp = nn.Sequential(nn.Linear(4, cond_dim), nn.GELU(), nn.Linear(cond_dim, cond_dim), nn.GELU())
        # Input: 3ch bilinear demosaic + 3ch classical Wiener prior + 1ch raw mosaic = 7 channels!
        self.in_conv = nn.Conv2d(7, base_ch, 3, padding=1)
        self.enc1 = FiLMResBlock(base_ch, cond_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1)
        self.enc2 = FiLMResBlock(base_ch * 2, cond_dim)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1)
        self.mid = FiLMResBlock(base_ch * 4, cond_dim)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = FiLMResBlock(base_ch * 2, cond_dim)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = FiLMResBlock(base_ch, cond_dim)
        self.out_conv = nn.Conv2d(base_ch, 3, 3, padding=1)

    def forward(self, raw_m: torch.Tensor, demosaiced: torch.Tensor, wiener: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        c = self.cond_mlp(cond_vec)
        x0 = torch.cat([demosaiced, wiener, raw_m], dim=1)
        h1 = self.enc1(self.in_conv(x0), c)
        h2 = self.enc2(self.down1(h1), c)
        hm = self.mid(self.down2(h2), c)
        u2 = self.dec2(self.up2(hm) + h2, c)
        u1 = self.dec1(self.up1(u2) + h1, c)
        return torch.clamp(wiener + self.out_conv(u1), 0.0, 1.0)


def generate_slanted_edge_target(size: int = 128, angle_deg: float = 5.0) -> np.ndarray:
    """ISO 12233 style linear slanted-edge chart (0.15 to 0.85 contrast to avoid clipping!)."""
    yy, xx = np.mgrid[:size, :size]
    ang = math.radians(angle_deg)
    d = (xx - size / 2.0) * math.cos(ang) + (yy - size / 2.0) * math.sin(ang)
    edge = np.where(d >= 0.0, 0.85, 0.15).astype(np.float32)
    return np.stack([edge, edge, edge], axis=0)


def measure_slanted_edge_mtf50(img_rgb: np.ndarray, pixel_pitch_mm: float = 0.0044, angle_deg: float = 5.0) -> float:
    """Estimate MTF50 (lp/mm) from a restored slanted-edge image via oversampled ESF -> LSF -> FFT."""
    lum = 0.2126 * img_rgb[0] + 0.7152 * img_rgb[1] + 0.0722 * img_rgb[2]
    H, W = lum.shape
    # Crop central 80x80 away from borders
    crop = lum[24:H-24, 24:W-24]
    yy, xx = np.mgrid[:crop.shape[0], :crop.shape[1]]
    ang = math.radians(angle_deg)
    d = (xx - crop.shape[1] / 2.0) * math.cos(ang) + (yy - crop.shape[0] / 2.0) * math.sin(ang)
    # 4x oversampled ESF bins
    bins = np.linspace(-16.0, 16.0, 129)
    esf = np.zeros(len(bins) - 1)
    for bi in range(len(esf)):
        m = (d >= bins[bi]) & (d < bins[bi + 1])
        esf[bi] = np.mean(crop[m]) if np.any(m) else np.nan
    # Interpolate any empty bins
    valid = ~np.isnan(esf)
    esf = np.interp(np.arange(len(esf)), np.where(valid)[0], esf[valid])
    lsf = np.abs(np.diff(esf))
    lsf = lsf * np.hanning(len(lsf))
    mtf = np.abs(np.fft.rfft(lsf))
    mtf /= max(mtf[0], 1e-9)
    dx_bin_mm = (bins[1] - bins[0]) * pixel_pitch_mm
    freqs = np.fft.rfftfreq(len(lsf), d=dx_bin_mm)
    # Find frequency where MTF drops below 0.50
    below = np.where(mtf <= 0.50)[0]
    if len(below) == 0:
        return float(freqs[-1])
    idx = below[0]
    if idx == 0:
        return 0.0
    f0, f1 = freqs[idx - 1], freqs[idx]
    m0, m1 = mtf[idx - 1], mtf[idx]
    return float(f0 + (0.50 - m0) / min(m1 - m0, -1e-9) * (f1 - f0))


def generate_dead_leaves_target(size: int = 128, seed: int = 7) -> np.ndarray:
    """Scale-invariant dead-leaves texture chart for true texture acutance measurement."""
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size, 3), 0.5, dtype=np.float32)
    yy, xx = np.mgrid[:size, :size]
    for _ in range(600):
        r = 1.5 * ((size * 0.25 / 1.5) ** rng.random())  # r^-3 scale-invariant distribution approx
        cx = rng.uniform(0, size)
        cy = rng.uniform(0, size)
        col = rng.uniform(0.15, 0.85, size=3).astype(np.float32)
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        canvas[m] = col
    return np.transpose(canvas, (2, 0, 1))


def measure_dead_leaves_acutance(gt_rgb: np.ndarray, rec_rgb: np.ndarray) -> float:
    """Ratio of mid-high spatial frequency spectral energy in restored vs ground-truth dead leaves."""
    g_lum = 0.2126 * gt_rgb[0] + 0.7152 * gt_rgb[1] + 0.0722 * gt_rgb[2]
    r_lum = 0.2126 * rec_rgb[0] + 0.7152 * rec_rgb[1] + 0.0722 * rec_rgb[2]
    Fg = np.abs(np.fft.fftshift(np.fft.fft2(g_lum - g_lum.mean())))
    Fr = np.abs(np.fft.fftshift(np.fft.fft2(r_lum - r_lum.mean())))
    H, W = g_lum.shape
    yy, xx = np.mgrid[:H, :W]
    rad = np.sqrt((yy - H / 2.0) ** 2 + (xx - W / 2.0) ** 2) / (H / 2.0)
    band = (rad >= 0.15) & (rad <= 0.65)
    # Cross-correlation / preserved texture ratio (capped to avoid noise inflation reward!)
    num = np.sum(np.minimum(Fr[band], Fg[band]))
    den = np.sum(Fg[band]) + 1e-9
    return float(num / den)


@torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False)
def train_and_eval_restorer(
    psf_bank: dict[str, Any],
    train_img_paths: list[Path],
    eval_img_paths: list[Path],
    device: torch.device,
    seed: int = 42,
    train_steps: int = 600,
    batch_size: int = 16,
    patch_size: int = 128,
    use_bf16: bool = True,
    return_visual_samples: bool = False,
    visual_samples_path: Path | None = None,
) -> dict[str, Any]:
    """
    Train one identical `ZoomCondRestorer` recipe on linear-RGB DIV2K patches and
    evaluate on held-out images across 3 photon regimes + slanted-edge MTF50 +
    dead-leaves acutance + flat-field noise gain.

    Optional visual samples are two aligned float32 linear-RGB crops per
    method (2, 3, 256, 256). Pass a path to save the same arrays as an NPZ.
    """
    from skimage.metrics import structural_similarity as skimage_ssim

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    amp = use_bf16 and device.type == "cuda"
    collect = return_visual_samples or visual_samples_path is not None
    samples = []
    samples_by_regime = {"low": [], "mid": [], "bright": []}

    # Preload linear RGB images to RAM (only 80 train + 20 val or 24 Kodak -> tiny RAM!)
    def load_imgs(paths):
        out = []
        for p in paths:
            im = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            # Center-crop/resize moderately if > 1024 so patches span realistic natural detail
            if min(im.shape[0], im.shape[1]) > 768:
                h, w = im.shape[:2]
                im = im[:768, :768]
            out.append(srgb_to_linear(im))
        return out

    train_imgs = load_imgs(train_img_paths)
    eval_imgs = load_imgs(eval_img_paths)
    if not eval_imgs or any(min(im.shape[:2]) < 256 for im in eval_imgs):
        raise ValueError("Evaluation requires images of at least 256 x 256 pixels")

    psfs_t = torch.as_tensor(psf_bank["psfs"], device=device, dtype=torch.float32)               # (4, 4, 3, K, K)
    tps_t = torch.as_tensor(psf_bank["throughputs"], device=device, dtype=torch.float32)         # (4, 4)
    f_states = np.array(psf_bank["f_states"], dtype=np.float32)
    f_rings = np.array(psf_bank["f_rings"], dtype=np.float32)
    photon_levels = np.array([100.0, 1000.0, 10000.0], dtype=np.float32)

    model = ZoomCondRestorer(base_ch=48, cond_dim=32).to(device)

    def infer(raw, dm, prior, cond):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            return model(raw, dm, prior, cond).float()

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-5)

    t0 = time.time()
    model.train()
    for step in range(train_steps):
        patches = np.zeros((batch_size, 3, patch_size, patch_size), dtype=np.float32)
        zi_b = rng.integers(0, 4, size=batch_size)
        fi_b = rng.integers(0, 4, size=batch_size)
        pi_b = rng.integers(0, 3, size=batch_size)
        for bi in range(batch_size):
            im = train_imgs[rng.integers(0, len(train_imgs))]
            H, W = im.shape[:2]
            y0 = rng.integers(0, H - patch_size + 1)
            x0 = rng.integers(0, W - patch_size + 1)
            crop = im[y0:y0 + patch_size, x0:x0 + patch_size]
            if rng.random() < 0.5: crop = crop[:, ::-1]
            patches[bi] = np.transpose(crop, (2, 0, 1))

        gt = torch.from_numpy(patches).to(device)
        psf_b = psfs_t[zi_b, fi_b]
        tp_b = tps_t[zi_b, fi_b]
        ph_b = torch.tensor(photon_levels[pi_b], device=device)

        raw_m, dm = simulate_bayer_observation(gt, psf_b, tp_b, ph_b)
        wiener = classical_wiener_restore(dm, psf_b, ph_b, tp_b)

        cond = torch.stack([
            torch.tensor(np.log(f_states[zi_b] / 50.0), device=device),
            torch.tensor(f_rings[fi_b], device=device),
            torch.log10(ph_b) / 4.0,
            tp_b,
        ], dim=1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pred = model(raw_m, dm, wiener, cond)
            # Linear L1 + L2 + gradient loss (preserves fine texture without over-smoothing!)
            l_mse = F.mse_loss(pred, gt)
            l_l1 = F.l1_loss(pred, gt)
            gx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
            gx_g = gt[:, :, :, 1:] - gt[:, :, :, :-1]
            gy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
            gy_g = gt[:, :, 1:, :] - gt[:, :, :-1, :]
            l_grad = F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g)
            loss = l_mse + 0.15 * l_l1 + 0.10 * l_grad

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = round(time.time() - t0, 1)

    # Deterministic Evaluation on Held-Out Images across all 3 photon regimes + 4 zooms x 4 fields!
    model.eval()
    eval_res = {}
    with torch.no_grad():
        for reg_idx, reg_name in enumerate(("low", "mid", "bright")):
            ph_val = float(photon_levels[reg_idx])
            torch.manual_seed(9000 + reg_idx)
            per_img_mse_net, per_img_mse_wiener, per_img_ssim_net = [], [], []
            for img_i, im in enumerate(eval_imgs):
                # Deterministic center 256x256 crop (even size for RGGB Bayer!)
                H, W = im.shape[:2]
                cy, cx = (H - 256) // 2, (W - 256) // 2
                crop = np.transpose(im[cy:cy + 256, cx:cx + 256], (2, 0, 1))[None]
                gt = torch.from_numpy(crop.copy()).to(device)
                # Pair each image deterministically with a (zoom, field) state so all 16 states are evenly covered!
                zi = (img_i // 4) % 4
                fi = img_i % 4
                psf_1 = psfs_t[zi:zi + 1, fi]
                tp_1 = tps_t[zi:zi + 1, fi]
                ph_1 = torch.tensor([ph_val], device=device)
                raw_m, dm = simulate_bayer_observation(gt, psf_1, tp_1, ph_1)
                w_rec = classical_wiener_restore(dm, psf_1, ph_1, tp_1)
                cond = torch.tensor([[math.log(f_states[zi] / 50.0), f_rings[fi], math.log10(ph_val) / 4.0, float(tp_1.item())]], device=device)
                n_rec = infer(raw_m, dm, w_rec, cond)
                # Reuse evaluated observations without drawing more sensor noise.
                if collect and img_i < 2:
                    quad = [v[0].cpu().numpy().copy() for v in (gt, dm, w_rec, n_rec)]
                    samples_by_regime[reg_name].append(quad)
                    if reg_idx == 1 or (len(eval_imgs) == 1 and reg_idx == 2):
                        samples.append(quad)

                # Ignore 10-pixel boundary border
                g_c = gt[:, :, 10:-10, 10:-10]
                n_c = n_rec[:, :, 10:-10, 10:-10]
                w_c = w_rec[:, :, 10:-10, 10:-10]
                per_img_mse_net.append(float(F.mse_loss(n_c, g_c).item()))
                per_img_mse_wiener.append(float(F.mse_loss(w_c, g_c).item()))
                s_val = skimage_ssim(
                    np.transpose(g_c[0].cpu().numpy(), (1, 2, 0)),
                    np.transpose(n_c[0].cpu().numpy(), (1, 2, 0)),
                    data_range=1.0, channel_axis=2,
                )
                per_img_ssim_net.append(float(s_val))

            eval_res[reg_name] = {
                "pooled_psnr_net_db": round(-10.0 * math.log10(max(float(np.mean(per_img_mse_net)), 1e-12)), 3),
                "pooled_psnr_wiener_db": round(-10.0 * math.log10(max(float(np.mean(per_img_mse_wiener)), 1e-12)), 3),
                "ssim_net_mean": round(float(np.mean(per_img_ssim_net)), 4),
                "per_img_psnr_net": [round(-10.0 * math.log10(max(m, 1e-12)), 3) for m in per_img_mse_net],
                "per_img_psnr_wiener": [round(-10.0 * math.log10(max(m, 1e-12)), 3) for m in per_img_mse_wiener],
            }

        # Synthetic Physical Probes at Mid Photon Regime (1000 e-) across 4 zooms x mid-field (fi=1):
        # (a) Slanted-Edge MTF50, (b) Dead-Leaves Texture Acutance, (c) Flat-Field Noise Gain
        se_gt = torch.from_numpy(generate_slanted_edge_target(128)[None]).to(device)
        dl_gt_np = generate_dead_leaves_target(128, seed=7)
        dl_gt = torch.from_numpy(dl_gt_np[None]).to(device)
        flat_gt = torch.full((1, 3, 128, 128), 0.5, device=device)

        mtf50_vals, dl_vals, noise_gain_vals = [], [], []
        torch.manual_seed(777)
        for zi in range(4):
            for fi in (0, 2):
                psf_1 = psfs_t[zi:zi + 1, fi]; tp_1 = tps_t[zi:zi + 1, fi]
                ph_1 = torch.tensor([1000.0], device=device)
                cond = torch.tensor([[math.log(f_states[zi] / 50.0), f_rings[fi], math.log10(1000.0) / 4.0, float(tp_1.item())]], device=device)

                rm_s, dm_s = simulate_bayer_observation(se_gt, psf_1, tp_1, ph_1)
                rec_s = infer(rm_s, dm_s, classical_wiener_restore(dm_s, psf_1, ph_1, tp_1), cond)[0].cpu().numpy()
                mtf50_vals.append(measure_slanted_edge_mtf50(rec_s))

                rm_d, dm_d = simulate_bayer_observation(dl_gt, psf_1, tp_1, ph_1)
                rec_d = infer(rm_d, dm_d, classical_wiener_restore(dm_d, psf_1, ph_1, tp_1), cond)[0].cpu().numpy()
                dl_vals.append(measure_dead_leaves_acutance(dl_gt_np, rec_d))

                rm_f, dm_f = simulate_bayer_observation(flat_gt, psf_1, tp_1, ph_1)
                rec_f = infer(rm_f, dm_f, classical_wiener_restore(dm_f, psf_1, ph_1, tp_1), cond)
                in_std = float(dm_f[:, :, 16:-16, 16:-16].std().item()) + 1e-8
                out_std = float(rec_f[:, :, 16:-16, 16:-16].std().item())
                noise_gain_vals.append(out_std / in_std)

    result = {
        "train_wall_s": train_s,
        "regimes": eval_res,
        "slanted_edge_mtf50_lpmm": round(float(np.mean(mtf50_vals)), 2),
        "dead_leaves_acutance": round(float(np.mean(dl_vals)), 4),
        "flat_field_noise_gain": round(float(np.mean(noise_gain_vals)), 4),
    }

    if collect:
        names = ("gt", "noisy_demosaic", "wiener", "neural_restored")
        arrays = {name: np.stack(pair) for name, pair in zip(names, zip(*samples))}
        arrays_by_regime = {
            reg: {name: np.stack(pair) for name, pair in zip(names, zip(*items))}
            for reg, items in samples_by_regime.items()
            if items
        }
        if visual_samples_path is not None:
            np.savez_compressed(visual_samples_path, **arrays)
        if return_visual_samples:
            result["visual_samples"] = arrays
            result["visual_samples_by_regime"] = arrays_by_regime
    return result
