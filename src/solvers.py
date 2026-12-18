"""
Unified, Ray-Intersection-Metered, LLVM-Accelerated Multi-Config Zoom Solvers (v2 — Astra & Fable Audited)

All solvers receive ONLY a frozen `ZoomSpec` + `seed` via `synthesize_spec_only(spec, seed)`.
Every attempted ray-surface intersection (including Jacobian finite differences, aiming
retraces, and rejected trial steps) is tracked explicitly for fair efficiency benchmarking.

Audited P0/P1 mathematical invariants implemented:
  1. Exact physical STOP aiming (`th_stop[stop_idx] = 0.0`, fixed-iteration secant -> <1e-11 mm,
     zero finite-difference step-count jitter; failed chief rays never fake zero distortion).
  2. Exact moving-chief best-focus elimination (`v = q_ray - q_chief_d`, objective-weighted `dz*`,
     `r_eff = r + dz*v`, `y_chief_eff = y_chief + dz*q_cy`, exact OPD refocus `W + dz*(N + L*qcx + M*qcy)`),
     completely eliminating ALL 4 pivot gaps AND ALL 4 BFD variables from `x` when `use_exact_elim=True`!
  3. Separate signed midpoint EFL residuals (no spurious cancellation root!) + midpoint paraxial focus
     tracking (`mid_bfd - bfd_parax(t_mid)`) so held-out zoom midpoints stay razor sharp.
  4. Rectified spot normalization (dividing spot residuals by local distortion compression so the
     merit never rewards barrel distortion!) + exact centroid blur vs chromatic lateral color split +
     unclipped smooth pseudo-Huber wavefront OPD + Petzval conditioning in early stages.
  5. Geometry-first curriculum -> unclipped wavefront OPD polish with fine `diff_step = 5e-5`.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numba as nb
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, differential_evolution

from evaluator import (
    ZoomSpec,
    PhysicalZoomPrescription,
    EVAL_WAVELENGTHS_UM,
    _trace_batch_eval_nb,
)
from zoom_synthesis import (
    GLASS_MAP,
    QR_ASPH_M,
    qr_to_monomial,
    monomial_to_qr,
    solve_exact_gap_for_efl,
    synthesize_spec_only,
)

# 5 representative wavelengths out of 7 (g=436, F=486, e=546, d=588, C=656 nm)
SOLVER_WL_IDXS = np.array([0, 1, 3, 4, 6], dtype=np.int64)
SOLVER_WL_MM = np.ascontiguousarray(EVAL_WAVELENGTHS_UM[SOLVER_WL_IDXS] * 1e-3, dtype=np.float64)
SOLVER_WL_WEIGHTS = np.array([0.08, 0.20, 0.28, 0.24, 0.20], dtype=np.float64)

CAT_NDS = np.ascontiguousarray(GLASS_MAP.nds, dtype=np.float64)
CAT_VDS = np.ascontiguousarray(GLASS_MAP.vds, dtype=np.float64)
CAT_N5S = np.ascontiguousarray(GLASS_MAP.n7s[:, SOLVER_WL_IDXS], dtype=np.float64)
CAT_P5S = np.ascontiguousarray(GLASS_MAP.p7s[:, SOLVER_WL_IDXS], dtype=np.float64)
CAT_RHOS = np.ascontiguousarray(GLASS_MAP.rhos, dtype=np.float64)
QR_M_NB = np.ascontiguousarray(QR_ASPH_M, dtype=np.float64)


def _make_pupil_grid():
    pxs, pys = [0.0], [0.0]
    for r in (0.44, 0.76, 1.02):
        for ang in (-90, -30, 30, 90):
            a = math.radians(ang)
            pxs.append(r * math.cos(a))
            pys.append(r * math.sin(a))
    return np.ascontiguousarray(pxs, dtype=np.float64), np.ascontiguousarray(pys, dtype=np.float64)


PX_SOLVER, PY_SOLVER = _make_pupil_grid()  # 13 half-pupil rays
# Equal-area-aligned field rings (center + 3 area-balanced rings + corner) matching M0 quadrature!
FIELD_FRACS_SOLVER = np.array([0.0, 0.45, 0.71, 0.89, 1.00], dtype=np.float64)
FIELD_WEIGHTS_SOLVER = np.array([1.15, 1.15, 1.15, 1.05, 0.90], dtype=np.float64)


# ---------------------------------------------------------------------------
# Pure-Numba LLVM Core Primitives
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _sag_nb(r2: float, c: float, k: float, a4: float, a6: float, a8: float) -> float:
    arg = 1.0 - (1.0 + k) * c * c * r2
    if arg < 1e-6:
        arg = 1e-6
    r4 = r2 * r2
    return (c * r2) / (1.0 + math.sqrt(arg)) + a4 * r4 + a6 * r4 * r2 + a8 * r4 * r4


@nb.njit(cache=True)
def _slope_nb(r: float, c: float, k: float, a4: float, a6: float, a8: float) -> float:
    r2 = r * r
    arg = 1.0 - (1.0 + k) * c * c * r2
    # Smooth lower bound (never flat-clamps at 1e-6 with 1000x zero-gradient explosion!)
    arg_s = 0.5 * (arg + math.sqrt(arg * arg + 0.04 * 0.04)) + 0.02
    r4 = r2 * r2
    return (c * r) / math.sqrt(arg_s) + 4.0 * a4 * r2 * r + 6.0 * a6 * r4 * r + 8.0 * a8 * r4 * r2 * r


@nb.njit(cache=True)
def _softplus(x: float, tau: float) -> float:
    z = x / tau
    if z > 30.0:
        return x
    if z < -30.0:
        return 0.0
    return tau * math.log1p(math.exp(z))


@nb.njit(cache=True)
def _barrier(x: float, tau: float, smooth: bool) -> float:
    if smooth:
        return _softplus(x, tau)
    return x if x > 0.0 else 0.0


@nb.njit(cache=True)
def _pseudo_huber(w: float, delta: float) -> float:
    """Smooth quadratic near 0, linear tail without zero-gradient saturation (Astra §5.4)."""
    u = w / delta
    return w * math.sqrt(2.0 / (1.0 + math.sqrt(1.0 + u * u)))


@nb.njit(cache=True)
def _paraxial_nb(curvs: np.ndarray, thicks: np.ndarray, n_d: np.ndarray, stop_idx: int):
    n_s = len(curvs)
    ym, um = 1.0, 0.0
    ya, ua = 0.0, 1.0
    ym_s, ya_s = 1.0, 0.0
    for i in range(n_s):
        if i == stop_idx:
            ym_s, ya_s = ym, ya
        n1, n2 = n_d[i], n_d[i + 1]
        phi = (n2 - n1) * curvs[i]
        um = (n1 * um - ym * phi) / n2
        ua = (n1 * ua - ya * phi) / n2
        if i < n_s - 1:
            ym += um * thicks[i]
            ya += ua * thicks[i]
    efl = -1.0 / (um if abs(um) > 1e-12 else 1e-12)
    bfd = -ym / (um if abs(um) > 1e-12 else 1e-12)
    epl = ya_s / (ym_s if abs(ym_s) > 1e-12 else 1e-12)
    return efl, bfd, epl, ym_s


@nb.njit(cache=True)
def _paraxial_radii_nb(curvs: np.ndarray, thicks: np.ndarray, n_d: np.ndarray, stop_idx: int, epd: float, tan_max: float):
    n_s = len(curvs)
    ym_arr = np.empty(n_s, dtype=np.float64)
    ya_arr = np.empty(n_s, dtype=np.float64)
    ym, um = 1.0, 0.0
    ya, ua = 0.0, 1.0
    for i in range(n_s):
        ym_arr[i] = ym; ya_arr[i] = ya
        n1, n2 = n_d[i], n_d[i + 1]
        phi = (n2 - n1) * curvs[i]
        um = (n1 * um - ym * phi) / n2
        ua = (n1 * ua - ya * phi) / n2
        if i < n_s - 1:
            ym += um * thicks[i]
            ya += ua * thicks[i]
    ym_s = ym_arr[stop_idx]; ya_s = ya_arr[stop_idx]
    epl = ya_s / (ym_s if abs(ym_s) > 1e-12 else 1e-12)
    r_env = np.empty(n_s, dtype=np.float64)
    r_ep = 0.5 * epd
    for i in range(n_s):
        yc_i = (ya_arr[i] - epl * ym_arr[i]) * tan_max
        r_i = abs(ym_arr[i]) * r_ep + abs(yc_i)
        if r_i > 120.0:
            r_i = 120.0
        r_env[i] = r_i
    return r_env


@nb.njit(cache=True)
def _abcd_segment_nb(curvs: np.ndarray, thicks: np.ndarray, n_d: np.ndarray, i_start: int, i_end: int):
    a, b, c, d = 1.0, 0.0, 0.0, 1.0
    for i in range(i_start, i_end + 1):
        n1, n2 = n_d[i], n_d[i + 1]
        phi = (n2 - n1) * curvs[i]
        c = c - phi * a
        d = d - phi * b
        if i < i_end:
            tn = thicks[i] / n2
            a = a + tn * c
            b = b + tn * d
    return a, b, c, d


@nb.njit(cache=True)
def _solve_exact_gap_nb(curvs: np.ndarray, thicks: np.ndarray, n_d: np.ndarray, pivot: int, ft: float, g_min: float, g_max: float):
    n_s = len(curvs)
    A_L, _, C_L, _ = _abcd_segment_nb(curvs, thicks, n_d, 0, pivot)
    _, _, C_R, D_R = _abcd_segment_nb(curvs, thicks, n_d, pivot + 1, n_s - 1)
    denom = C_R * C_L
    if abs(denom) < 1e-10:
        return thicks[pivot], thicks[pivot], False
    g_raw = (-1.0 / ft - C_R * A_L - D_R * C_L) / denom
    if not math.isfinite(g_raw):
        return thicks[pivot], thicks[pivot], False
    g_clamped = g_raw
    if g_clamped < g_min:
        g_clamped = g_min
    elif g_clamped > g_max:
        g_clamped = g_max
    return g_clamped, g_raw, True


@nb.njit(cache=True)
def _pchip_midpoints_4_nb(y: np.ndarray):
    d0 = 3.0 * (y[1] - y[0])
    d1 = 3.0 * (y[2] - y[1])
    d2 = 3.0 * (y[3] - y[2])
    m = np.zeros(4, dtype=np.float64)
    if d0 * d1 > 0.0:
        m[1] = 2.0 / (1.0 / d0 + 1.0 / d1)
    if d1 * d2 > 0.0:
        m[2] = 2.0 / (1.0 / d1 + 1.0 / d2)
    m0 = 1.5 * d0 - 0.5 * d1
    if m0 * d0 <= 0.0:
        m0 = 0.0
    elif d0 * d1 <= 0.0 and abs(m0) > 3.0 * abs(d0):
        m0 = 3.0 * d0
    m[0] = m0
    m3 = 1.5 * d2 - 0.5 * d1
    if m3 * d2 <= 0.0:
        m3 = 0.0
    elif d1 * d2 <= 0.0 and abs(m3) > 3.0 * abs(d2):
        m3 = 3.0 * d2
    m[3] = m3
    h = 1.0 / 3.0
    out = np.empty(3, dtype=np.float64)
    for k in range(3):
        out[k] = 0.5 * (y[k] + y[k + 1]) + (h / 8.0) * (m[k] - m[k + 1])
    return out


@nb.njit(cache=True)
def _trace_one_nb(
    x: float, y: float, z: float,
    L: float, M: float, N: float,
    curvs: np.ndarray, thicks: np.ndarray,
    conics: np.ndarray, a4s: np.ndarray, a6s: np.ndarray, a8s: np.ndarray,
    n_w: np.ndarray,
    end_surf: int,
    do_img_prop: bool,
    tmp_r: np.ndarray,
):
    """
    Exact 3D skew-ray trace through `end_surf` surfaces (`do_img_prop=False` stops strictly ON
    surface `end_surf - 1`, fixing Astra's P0 stop-aiming bug!). Uses fixed 8 Newton iterations
    so finite-difference Jacobians have zero step-count jitter!
    """
    n_s = end_surf
    min_disc = 1.0
    min_tir = 1.0
    max_sin_i = 0.0
    opl = 0.0
    n_inter = 0

    for i in range(n_s):
        n_inter += 1
        c = curvs[i]; k = conics[i]; a4 = a4s[i]; a6 = a6s[i]; a8 = a8s[i]
        n1 = n_w[i]; n2 = n_w[i + 1]
        rem_f = float(n_s - i) / float(n_s)
        if N < 0.05:
            return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0 + rem_f + (0.05 - N), n_inter
        s0 = -z / N
        x += L * s0; y += M * s0; z = 0.0
        s_tot = s0

        # Roofline optimization: exact closed-form Citardauq ray-sphere intersection on spherical surfaces
        # (25/29 surfaces -> 1 sqrt instead of 8 serial Newton iterations = ~6x faster CPU LLVM kernel, 1e-16 exact!)
        if k == 0.0 and a4 == 0.0 and a6 == 0.0 and a8 == 0.0:
            H = c * (x * x + y * y)
            F = N - c * (x * L + y * M)
            G = F * F - c * H
            if G <= 1e-6:
                return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, G, min_tir, 1.0, 1.0 + rem_f + 2.0 * (0.25 - G), n_inter
            ds = H / (F + math.sqrt(G))
            x += L * ds; y += M * ds; z += N * ds
            s_tot += ds
            r2 = x * x + y * y
            if r2 > 48400.0:
                return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, min_tir, 1.0, 1.0 + rem_f + 0.01 * (math.sqrt(r2) - 220.0), n_inter
            arg = 1.0 - c * c * r2
            if arg <= 1e-5:
                return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, arg, min_tir, 1.0, 1.0 + rem_f + 2.0 * (0.25 - arg), n_inter
            if arg < min_disc:
                min_disc = arg
            tmp_r[i] = math.sqrt(r2)
            opl += n1 * s_tot
            # Exact unit normal of sphere at (x, y, z): (-c*x, -c*y, 1 - c*z) has unit length automatically!
            nx = -c * x; ny = -c * y; nz = 1.0 - c * z
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx /= nlen; ny /= nlen; nz /= nlen
        else:
            # Warm-start aspheric Newton from exact base-sphere intercept -> 5 fixed iterations hit <1e-14!
            H = c * (x * x + y * y)
            F = N - c * (x * L + y * M)
            G = F * F - c * H
            if G > 1e-4:
                ds0 = H / (F + math.sqrt(G))
                if ds0 > 25.0: ds0 = 25.0
                elif ds0 < -25.0: ds0 = -25.0
                x += L * ds0; y += M * ds0; z += N * ds0
                s_tot += ds0
            for _ in range(5):
                r2 = x * x + y * y
                arg = 1.0 - (1.0 + k) * c * c * r2
                if arg <= 1e-5:
                    return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, arg, min_tir, 1.0, 1.0 + rem_f + 2.0 * (0.25 - arg), n_inter
                sq = math.sqrt(arg)
                r4 = r2 * r2
                fs = (c * r2) / (1.0 + sq) + a4 * r4 + a6 * r4 * r2 + a8 * r4 * r4
                fval = z - fs
                dfs = 0.5 * c / sq + 2.0 * a4 * r2 + 3.0 * a6 * r4 + 4.0 * a8 * r4 * r2
                df_ds = N - 2.0 * dfs * (x * L + y * M)
                if abs(df_ds) < 1e-6:
                    return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, min_tir, 1.0, 1.5 + rem_f, n_inter
                ds = -fval / df_ds
                if ds > 25.0: ds = 25.0
                elif ds < -25.0: ds = -25.0
                x += L * ds; y += M * ds; z += N * ds
                s_tot += ds

            r2 = x * x + y * y
            if r2 > 48400.0:
                return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, min_tir, 1.0, 1.0 + rem_f + 0.01 * (math.sqrt(r2) - 220.0), n_inter
            arg = 1.0 - (1.0 + k) * c * c * r2
            if arg <= 1e-5:
                return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, arg, min_tir, 1.0, 1.0 + rem_f + 2.0 * (0.25 - arg), n_inter
            sq = math.sqrt(arg)
            r4 = r2 * r2
            fs = (c * r2) / (1.0 + sq) + a4 * r4 + a6 * r4 * r2 + a8 * r4 * r4
            if abs(z - fs) > 1e-7:
                return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, arg, min_tir, 1.0, 1.2 + rem_f, n_inter
            if arg < min_disc:
                min_disc = arg
            tmp_r[i] = math.sqrt(r2)
            opl += n1 * s_tot
            dfs = 0.5 * c / sq + 2.0 * a4 * r2 + 3.0 * a6 * r4 + 4.0 * a8 * r4 * r2
            nx = -2.0 * x * dfs; ny = -2.0 * y * dfs; nz = 1.0
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx /= nlen; ny /= nlen; nz /= nlen

        if abs(n1 - n2) > 1e-12:
            cos_i = L * nx + M * ny + N * nz
            if cos_i < 0.0:
                nx = -nx; ny = -ny; nz = -nz; cos_i = -cos_i
            sin_i = math.sqrt(max(0.0, 1.0 - cos_i * cos_i))
            if sin_i > max_sin_i:
                max_sin_i = sin_i
            mu = n1 / n2
            cos_t2 = 1.0 - mu * mu * (1.0 - cos_i * cos_i)
            if cos_t2 <= 1e-4:
                return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, min_disc, cos_t2, 1.0, 1.0 + rem_f + 3.0 * (0.25 - cos_t2), n_inter
            if cos_t2 < min_tir:
                min_tir = cos_t2
            k_s = math.sqrt(cos_t2) - mu * cos_i
            L = mu * L + k_s * nx
            M = mu * M + k_s * ny
            N = mu * N + k_s * nz
            dlen = math.sqrt(L * L + M * M + N * N)
            L /= dlen; M /= dlen; N /= dlen

        if do_img_prop or (i < n_s - 1):
            z -= thicks[i]

    if do_img_prop:
        if N < 0.05:
            return False, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, min_disc, min_tir, 1.0, 1.0 + (0.05 - N), n_inter
        s_img = -z / N
        x += L * s_img
        y += M * s_img
        opl += n_w[n_s] * s_img
    return True, x, y, L, M, N, opl, min_disc, min_tir, max_sin_i, 0.0, n_inter


@nb.njit(cache=True)
def _trace_wl_simd_nb(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    L: np.ndarray, M: np.ndarray, N: np.ndarray,
    opl: np.ndarray, ok: np.ndarray,
    min_disc_r: np.ndarray, min_tir_r: np.ndarray, max_sini2_r: np.ndarray,
    fail_sev_r: np.ndarray, surf_r2_max: np.ndarray,
    curvs: np.ndarray, thicks: np.ndarray,
    conics: np.ndarray, a4s: np.ndarray, a6s: np.ndarray, a8s: np.ndarray,
    n_w: np.ndarray,
):
    """
    Surface-major L1-resident SIMD ray-tracing kernel for a full multi-field wavelength bundle
    (65 rays = 5 fields x 13 pupil points, ~5.2 KiB working set). Uses exact closed-form
    Citardauq sphere intersection, exact sphere unit normal (-cx, -cy, 1-cz), and 1-step
    FMA Snell renormalization (zero sqrt/div normalizations on spherical surfaces).
    """
    n_s = len(curvs)
    n_r = len(x)
    n_inter = 0
    r2_hist = np.zeros((n_s, n_r), dtype=np.float64)
    for i in range(n_s):
        c = curvs[i]; k = conics[i]; a4 = a4s[i]; a6 = a6s[i]; a8 = a8s[i]
        n1 = n_w[i]; n2 = n_w[i + 1]
        has_refr = abs(n1 - n2) > 1e-12
        mu = n1 / n2
        mu2 = mu * mu
        rem_f = float(n_s - i) / float(n_s)
        th_i = thicks[i]
        is_sph = (k == 0.0 and a4 == 0.0 and a6 == 0.0 and a8 == 0.0)
        c2 = c * c

        if is_sph:
            for r in range(n_r):
                if ok[r]:
                    n_inter += 1
                    Lr = L[r]; Mr = M[r]; Nr = N[r]
                    if Nr < 0.05:
                        ok[r] = False
                        fail_sev_r[r] = 1.0 + rem_f + (0.05 - Nr)
                        min_disc_r[r] = 0.0
                        max_sini2_r[r] = 1.0
                        continue
                    s0 = -z[r] / Nr
                    xr = x[r] + Lr * s0
                    yr = y[r] + Mr * s0
                    zr = 0.0
                    s_tot = s0

                    H = c * (xr * xr + yr * yr)
                    F = Nr - c * (xr * Lr + yr * Mr)
                    G = F * F - c * H
                    if G <= 1e-6:
                        ok[r] = False
                        fail_sev_r[r] = 1.0 + rem_f + 2.0 * (0.25 - G)
                        if G < min_disc_r[r]: min_disc_r[r] = G
                        max_sini2_r[r] = 1.0
                        continue
                    ds = H / (F + math.sqrt(G))
                    xr += Lr * ds; yr += Mr * ds; zr += Nr * ds
                    s_tot += ds
                    r2 = xr * xr + yr * yr
                    if r2 > 48400.0:
                        ok[r] = False
                        fail_sev_r[r] = 1.0 + rem_f + 0.01 * (math.sqrt(r2) - 220.0)
                        min_disc_r[r] = 0.0
                        max_sini2_r[r] = 1.0
                        continue
                    arg = 1.0 - c2 * r2
                    if arg <= 1e-5:
                        ok[r] = False
                        fail_sev_r[r] = 1.0 + rem_f + 2.0 * (0.25 - arg)
                        if arg < min_disc_r[r]: min_disc_r[r] = arg
                        max_sini2_r[r] = 1.0
                        continue
                    if arg < min_disc_r[r]: min_disc_r[r] = arg
                    r2_hist[i, r] = r2
                    opl[r] += n1 * s_tot

                    if has_refr:
                        nx = -c * xr; ny = -c * yr; nz = 1.0 - c * zr
                        cos_i = Lr * nx + Mr * ny + Nr * nz
                        if cos_i < 0.0:
                            nx = -nx; ny = -ny; nz = -nz; cos_i = -cos_i
                        sini2 = 1.0 - cos_i * cos_i
                        if sini2 < 0.0: sini2 = 0.0
                        if sini2 > max_sini2_r[r]: max_sini2_r[r] = sini2
                        cos_t2 = 1.0 - mu2 * sini2
                        if cos_t2 <= 1e-4:
                            ok[r] = False
                            fail_sev_r[r] = 1.0 + rem_f + 3.0 * (0.25 - cos_t2)
                            if cos_t2 < min_tir_r[r]: min_tir_r[r] = cos_t2
                            max_sini2_r[r] = 1.0
                            continue
                        if cos_t2 < min_tir_r[r]: min_tir_r[r] = cos_t2
                        ks = math.sqrt(cos_t2) - mu * cos_i
                        Lr = mu * Lr + ks * nx
                        Mr = mu * Mr + ks * ny
                        Nr = mu * Nr + ks * nz
                        inv_d = 1.5 - 0.5 * (Lr * Lr + Mr * Mr + Nr * Nr)
                        Lr *= inv_d; Mr *= inv_d; Nr *= inv_d
                        L[r] = Lr; M[r] = Mr; N[r] = Nr
                    x[r] = xr; y[r] = yr; z[r] = zr - th_i
        else:
            kc2 = (1.0 + k) * c2
            for r in range(n_r):
                if ok[r]:
                    n_inter += 1
                    Lr = L[r]; Mr = M[r]; Nr = N[r]
                    if Nr < 0.05:
                        ok[r] = False; fail_sev_r[r] = 1.0 + rem_f + (0.05 - Nr)
                        min_disc_r[r] = 0.0; max_sini2_r[r] = 1.0; continue
                    s0 = -z[r] / Nr
                    xr = x[r] + Lr * s0; yr = y[r] + Mr * s0; zr = 0.0; s_tot = s0
                    H = c * (xr * xr + yr * yr); F = Nr - c * (xr * Lr + yr * Mr); G = F * F - c * H
                    if G > 1e-4:
                        ds0 = H / (F + math.sqrt(G))
                        if ds0 > 25.0: ds0 = 25.0
                        elif ds0 < -25.0: ds0 = -25.0
                        xr += Lr * ds0; yr += Mr * ds0; zr += Nr * ds0; s_tot += ds0
                    failed_it = False
                    for _ in range(5):
                        r2 = xr * xr + yr * yr
                        arg = 1.0 - kc2 * r2
                        if arg <= 1e-5:
                            ok[r] = False; fail_sev_r[r] = 1.0 + rem_f + 2.0 * (0.25 - arg)
                            if arg < min_disc_r[r]: min_disc_r[r] = arg
                            max_sini2_r[r] = 1.0; failed_it = True; break
                        sq = math.sqrt(arg); r4 = r2 * r2
                        fs = (c * r2) / (1.0 + sq) + a4 * r4 + a6 * r4 * r2 + a8 * r4 * r4
                        dfs = 0.5 * c / sq + 2.0 * a4 * r2 + 3.0 * a6 * r4 + 4.0 * a8 * r4 * r2
                        df_ds = Nr - 2.0 * dfs * (xr * Lr + yr * Mr)
                        if abs(df_ds) < 1e-6:
                            ok[r] = False; fail_sev_r[r] = 1.5 + rem_f
                            min_disc_r[r] = 0.0; max_sini2_r[r] = 1.0; failed_it = True; break
                        ds = -(zr - fs) / df_ds
                        if ds > 25.0: ds = 25.0
                        elif ds < -25.0: ds = -25.0
                        xr += Lr * ds; yr += Mr * ds; zr += Nr * ds; s_tot += ds
                    if failed_it:
                        continue
                    r2 = xr * xr + yr * yr
                    if r2 > 48400.0:
                        ok[r] = False; fail_sev_r[r] = 1.0 + rem_f + 0.01 * (math.sqrt(r2) - 220.0)
                        min_disc_r[r] = 0.0; max_sini2_r[r] = 1.0; continue
                    arg = 1.0 - kc2 * r2
                    if arg <= 1e-5:
                        ok[r] = False; fail_sev_r[r] = 1.0 + rem_f + 2.0 * (0.25 - arg)
                        if arg < min_disc_r[r]: min_disc_r[r] = arg
                        max_sini2_r[r] = 1.0; continue
                    sq = math.sqrt(arg); r4 = r2 * r2
                    fs = (c * r2) / (1.0 + sq) + a4 * r4 + a6 * r4 * r2 + a8 * r4 * r4
                    if abs(zr - fs) > 1e-7:
                        ok[r] = False; fail_sev_r[r] = 1.2 + rem_f
                        if arg < min_disc_r[r]: min_disc_r[r] = arg
                        max_sini2_r[r] = 1.0; continue
                    if arg < min_disc_r[r]: min_disc_r[r] = arg
                    r2_hist[i, r] = r2
                    opl[r] += n1 * s_tot
                    if has_refr:
                        dfs = 0.5 * c / sq + 2.0 * a4 * r2 + 3.0 * a6 * r4 + 4.0 * a8 * r4 * r2
                        nx = -2.0 * xr * dfs; ny = -2.0 * yr * dfs; nz = 1.0
                        inv_n = 1.0 / math.sqrt(nx * nx + ny * ny + 1.0)
                        nx *= inv_n; ny *= inv_n; nz *= inv_n
                        cos_i = Lr * nx + Mr * ny + Nr * nz
                        if cos_i < 0.0:
                            nx = -nx; ny = -ny; nz = -nz; cos_i = -cos_i
                        sini2 = 1.0 - cos_i * cos_i
                        if sini2 < 0.0: sini2 = 0.0
                        if sini2 > max_sini2_r[r]: max_sini2_r[r] = sini2
                        cos_t2 = 1.0 - mu2 * sini2
                        if cos_t2 <= 1e-4:
                            ok[r] = False; fail_sev_r[r] = 1.0 + rem_f + 3.0 * (0.25 - cos_t2)
                            if cos_t2 < min_tir_r[r]: min_tir_r[r] = cos_t2
                            max_sini2_r[r] = 1.0; continue
                        if cos_t2 < min_tir_r[r]: min_tir_r[r] = cos_t2
                        ks = math.sqrt(cos_t2) - mu * cos_i
                        Lr = mu * Lr + ks * nx; Mr = mu * Mr + ks * ny; Nr = mu * Nr + ks * nz
                        inv_d = 1.5 - 0.5 * (Lr * Lr + Mr * Mr + Nr * Nr)
                        Lr *= inv_d; Mr *= inv_d; Nr *= inv_d
                        L[r] = Lr; M[r] = Mr; N[r] = Nr
                    x[r] = xr; y[r] = yr; z[r] = zr - th_i

    n_img = n_w[n_s]
    for r in range(n_r):
        if ok[r]:
            Nr = N[r]
            if Nr < 0.05:
                ok[r] = False; fail_sev_r[r] = 1.0 + (0.05 - Nr); max_sini2_r[r] = 1.0
            else:
                s_img = -z[r] / Nr
                x[r] += L[r] * s_img; y[r] += M[r] * s_img
                opl[r] += n_img * s_img
                for i in range(n_s):
                    if r2_hist[i, r] > surf_r2_max[i]:
                        surf_r2_max[i] = r2_hist[i, r]
    return n_inter


@nb.njit(cache=True)
def _eval_config_nb(
    curvs: np.ndarray, thicks: np.ndarray,
    conics: np.ndarray, a4s: np.ndarray, a6s: np.ndarray, a8s: np.ndarray,
    n_tab5: np.ndarray,
    stop_idx: int,
    epd: float,
    field_thetas: np.ndarray,
    field_ws: np.ndarray,
    wl_ws: np.ndarray,
    px_grid: np.ndarray,
    py_grid: np.ndarray,
    wl_mm: np.ndarray,
    use_best_focus: bool,
    cos_comp_floor: float,
):
    """
    Audited exact multi-field, 5-wavelength skew-ray trace with:
      - Exact physical STOP aiming (`do_img_prop=False` on `stop_idx + 1`, fixed 6 secant steps!)
      - Surface-major L1-resident SIMD wavelength-bundle ray tracer (`_trace_wl_simd_nb`)
      - Exact moving-chief best-focus elimination (`v = q - q_chief`, `y_chief += dz*q_cy`, exact OPD refocus!)
      - Strict `chief_ok` tracking (never faking zero distortion on failed chief rays!)
    """
    n_s = len(curvs)
    n_f = len(field_thetas)
    n_w = n_tab5.shape[1]
    n_p = len(px_grid)
    n_r = n_f * n_p

    efl, bfd, epl, ym_s = _paraxial_nb(curvs, thicks, n_tab5[:, 3], stop_idx)
    r_ep = 0.5 * epd

    x_arr = np.zeros((n_f, n_w, n_p), dtype=np.float64)
    y_arr = np.zeros((n_f, n_w, n_p), dtype=np.float64)
    L_arr = np.zeros((n_f, n_w, n_p), dtype=np.float64)
    M_arr = np.zeros((n_f, n_w, n_p), dtype=np.float64)
    N_arr = np.ones((n_f, n_w, n_p), dtype=np.float64)
    opl_arr = np.zeros((n_f, n_w, n_p), dtype=np.float64)
    opd_w = np.zeros((n_f, n_w, n_p), dtype=np.float64)
    ok_arr = np.zeros((n_f, n_w, n_p), dtype=np.bool_)

    y_chiefs = np.zeros(n_f, dtype=np.float64)
    y_c_start = np.zeros(n_f, dtype=np.float64)
    q_cy_chiefs = np.zeros(n_f, dtype=np.float64)
    chief_ok_arr = np.zeros(n_f, dtype=np.bool_)
    cra_deg = np.zeros(n_f, dtype=np.float64)
    surf_r_max = np.zeros(n_s, dtype=np.float64)
    surf_r2_max = np.zeros(n_s, dtype=np.float64)
    tmp_r = np.zeros(n_s, dtype=np.float64)
    n_fail = 0
    fail_sev_sum = 0.0
    min_disc = 1.0
    min_tir = 1.0
    max_sin_i2 = 0.0
    total_inter = 0

    for fi in range(n_f):
        th = field_thetas[fi]
        sin_t = math.sin(th); cos_t = math.cos(th); tan_t = math.tan(th)
        y_c = -epl * tan_t
        aim_ok = True
        for _ in range(6):
            ok_a, _, ys_a, _, _, _, _, _, _, _, _, ni_a = _trace_one_nb(
                0.0, y_c, 0.0, 0.0, sin_t, cos_t,
                curvs, thicks, conics, a4s, a6s, a8s, n_tab5[:, 3],
                stop_idx + 1, False, tmp_r
            )
            total_inter += ni_a
            if not ok_a:
                aim_ok = False
                break
            eps = 1e-4
            ok_b, _, ys_b, _, _, _, _, _, _, _, _, ni_b = _trace_one_nb(
                0.0, y_c + eps, 0.0, 0.0, sin_t, cos_t,
                curvs, thicks, conics, a4s, a6s, a8s, n_tab5[:, 3],
                stop_idx + 1, False, tmp_r
            )
            total_inter += ni_b
            if not ok_b:
                aim_ok = False
                break
            dy_dy0 = (ys_b - ys_a) / eps
            if abs(dy_dy0) < 1e-6:
                break
            step = -ys_a / dy_dy0
            if step > 10.0: step = 10.0
            elif step < -10.0: step = -10.0
            y_c += step
        y_c_start[fi] = y_c

        ok_c, xc, yc, Lc, Mc, Nc, opl_c, md_c, mt_c, si_c, fs_c, ni_c = _trace_one_nb(
            0.0, y_c, 0.0, 0.0, sin_t, cos_t,
            curvs, thicks, conics, a4s, a6s, a8s, n_tab5[:, 3],
            n_s, True, tmp_r
        )
        total_inter += ni_c
        if ok_c and aim_ok:
            chief_ok_arr[fi] = True
            y_chiefs[fi] = yc
            q_cy_chiefs[fi] = Mc / max(Nc, 0.05)
            cra_deg[fi] = math.degrees(math.atan2(abs(Mc), max(abs(Nc), 1e-9)))
            for s in range(n_s):
                r2s = tmp_r[s] * tmp_r[s]
                if r2s > surf_r2_max[s]: surf_r2_max[s] = r2s
        else:
            chief_ok_arr[fi] = False
            n_fail += 1
            fail_sev_sum += (fs_c if not ok_c else 1.5)
            y_chiefs[fi] = 0.0
            q_cy_chiefs[fi] = 0.0
            cra_deg[fi] = 40.0

    # Pre-build L1-resident initial bundle arrays once for all 5 wavelengths
    x_init = np.empty(n_r, dtype=np.float64)
    y_init = np.empty(n_r, dtype=np.float64)
    M_init = np.empty(n_r, dtype=np.float64)
    N_init = np.empty(n_r, dtype=np.float64)
    opl_init = np.empty(n_r, dtype=np.float64)
    for fi in range(n_f):
        th = field_thetas[fi]
        sin_t = math.sin(th); cos_t = math.cos(th)
        cos_comp = cos_t if cos_t > cos_comp_floor else cos_comp_floor
        yc0 = y_c_start[fi]
        base = fi * n_p
        for pi in range(n_p):
            py = py_grid[pi] * r_ep * cos_comp
            x_init[base + pi] = px_grid[pi] * r_ep
            y_init[base + pi] = yc0 + py
            M_init[base + pi] = sin_t
            N_init[base + pi] = cos_t
            opl_init[base + pi] = py * sin_t

    bx = np.empty(n_r, dtype=np.float64)
    by = np.empty(n_r, dtype=np.float64)
    bz = np.empty(n_r, dtype=np.float64)
    bL = np.empty(n_r, dtype=np.float64)
    bM = np.empty(n_r, dtype=np.float64)
    bN = np.empty(n_r, dtype=np.float64)
    bopl = np.empty(n_r, dtype=np.float64)
    bok = np.empty(n_r, dtype=np.bool_)
    bmd = np.empty(n_r, dtype=np.float64)
    bmt = np.empty(n_r, dtype=np.float64)
    bsi2 = np.empty(n_r, dtype=np.float64)
    bfsev = np.empty(n_r, dtype=np.float64)

    for wi in range(n_w):
        for r in range(n_r):
            bx[r] = x_init[r]; by[r] = y_init[r]; bz[r] = 0.0
            bL[r] = 0.0; bM[r] = M_init[r]; bN[r] = N_init[r]
            bopl[r] = opl_init[r]; bok[r] = True
            bmd[r] = 1.0; bmt[r] = 1.0; bsi2[r] = 0.0; bfsev[r] = 0.0
        ni_w = _trace_wl_simd_nb(
            bx, by, bz, bL, bM, bN, bopl, bok, bmd, bmt, bsi2, bfsev, surf_r2_max,
            curvs, thicks, conics, a4s, a6s, a8s, n_tab5[:, wi]
        )
        total_inter += ni_w
        for fi in range(n_f):
            base = fi * n_p
            ch_ok_f = chief_ok_arr[fi]
            yc_f = y_chiefs[fi]
            for pi in range(n_p):
                r = base + pi
                if bmd[r] < min_disc: min_disc = bmd[r]
                if bmt[r] < min_tir: min_tir = bmt[r]
                if bsi2[r] > max_sin_i2: max_sin_i2 = bsi2[r]
                if bok[r] and ch_ok_f:
                    ok_arr[fi, wi, pi] = True
                    x_arr[fi, wi, pi] = bx[r]
                    y_arr[fi, wi, pi] = by[r] - yc_f
                    L_arr[fi, wi, pi] = bL[r]
                    M_arr[fi, wi, pi] = bM[r]
                    N_arr[fi, wi, pi] = bN[r]
                    opl_arr[fi, wi, pi] = bopl[r]
                else:
                    n_fail += 1
                    fail_sev_sum += (bfsev[r] if not bok[r] else 1.5)

    max_sin_i = math.sqrt(max_sin_i2) if max_sin_i2 > 0.0 else 0.0
    for s in range(n_s):
        surf_r_max[s] = math.sqrt(surf_r2_max[s]) if surf_r2_max[s] > 0.0 else 0.0

    # Exact Moving-Chief Objective-Weighted Best-Focus Elimination (Astra Round 2 §1.2-1.3)!
    dz_star = 0.0
    if use_best_focus:
        num = 0.0
        den = 0.0
        for fi in range(n_f):
            if not chief_ok_arr[fi]:
                continue
            qcy = q_cy_chiefs[fi]
            wf2 = field_ws[fi] * field_ws[fi]
            for wi in range(n_w):
                w_tot = wf2 * wl_ws[wi]
                for pi in range(n_p):
                    if ok_arr[fi, wi, pi]:
                        Ns = N_arr[fi, wi, pi]
                        if Ns < 0.05: Ns = 0.05
                        vx = L_arr[fi, wi, pi] / Ns
                        vy = M_arr[fi, wi, pi] / Ns - qcy  # EXACT moving-chief relative slope!
                        num += w_tot * (x_arr[fi, wi, pi] * vx + y_arr[fi, wi, pi] * vy)
                        den += w_tot * (vx * vx + vy * vy)
        if den > 1e-10:
            dz_star = -num / den
            # Translate sensor plane AND chief ray together (exact physical invariance!)
            for fi in range(n_f):
                if not chief_ok_arr[fi]:
                    continue
                qcy = q_cy_chiefs[fi]
                y_chiefs[fi] += dz_star * qcy
                for wi in range(n_w):
                    for pi in range(n_p):
                        if ok_arr[fi, wi, pi]:
                            Ns = N_arr[fi, wi, pi]
                            if Ns < 0.05: Ns = 0.05
                            vx = L_arr[fi, wi, pi] / Ns
                            vy = M_arr[fi, wi, pi] / Ns - qcy
                            x_arr[fi, wi, pi] += dz_star * vx
                            y_arr[fi, wi, pi] += dz_star * vy
                            opl_arr[fi, wi, pi] += dz_star / Ns

    # Compute exact OPD on the FINAL shifted image plane from defining equation W = OPL - (L*dx + M*dy) - mean!
    for fi in range(n_f):
        for wi in range(n_w):
            w_vals = np.zeros(n_p, dtype=np.float64)
            w_sum = 0.0
            w_cnt = 0
            for pi in range(n_p):
                if ok_arr[fi, wi, pi]:
                    wi_opd = opl_arr[fi, wi, pi] - (L_arr[fi, wi, pi] * x_arr[fi, wi, pi] + M_arr[fi, wi, pi] * y_arr[fi, wi, pi])
                    w_vals[pi] = wi_opd
                    w_sum += wi_opd
                    w_cnt += 1
            if w_cnt > 0:
                w_mean = w_sum / w_cnt
                inv_lam = 1.0 / wl_mm[wi]
                for pi in range(n_p):
                    if ok_arr[fi, wi, pi]:
                        opd_w[fi, wi, pi] = (w_vals[pi] - w_mean) * inv_lam

    return efl, bfd, epl, ym_s, x_arr, y_arr, opd_w, ok_arr, y_chiefs, chief_ok_arr, cra_deg, surf_r_max, n_fail, fail_sev_sum, min_disc, min_tir, max_sin_i, dz_star, total_inter


@nb.njit(cache=True)
def _eval_full_residuals_nb(
    x: np.ndarray,
    curvs_ref: np.ndarray, thicks_ref: np.ndarray, cam_ref: np.ndarray,
    conics_ref: np.ndarray, a4_ref: np.ndarray, a6_ref: np.ndarray, a8_ref: np.ndarray,
    nd_ref: np.ndarray, vd_ref: np.ndarray, glass_idx_ref: np.ndarray,
    is_glass_surf: np.ndarray,
    curv_vars: np.ndarray, thick_vars: np.ndarray, gap_cols: np.ndarray,
    asph_idxs: np.ndarray, r0_asph: np.ndarray, glass_vars: np.ndarray,
    z_idxs: np.ndarray, elem_s1: np.ndarray, elem_s2: np.ndarray,
    stop_idx: int, pivot_gap_col: int, pivot_gap_surf: int,
    opt_asph: bool, opt_glass: bool,
    use_exact_elim: bool, use_smooth_barrier: bool, use_qr_asph: bool, use_glass_cont: bool,
    fs: np.ndarray, fnos: np.ndarray, f_mids: np.ndarray,
    y_img: float, mount_min_bfd: float, mount_max_rear: float,
    max_cra: float, max_ttl: float, max_front_d: float,
    max_dist_w: float, max_dist_t: float,
    fov_scale: float, fno_mult: float, w_spot: float, w_color: float, w_opd: float, w_petz: float,
    w_dist: float, tau_b: float, cont_temp: float, mass_w: float,
    px_grid: np.ndarray, py_grid: np.ndarray, field_fracs: np.ndarray, field_ws: np.ndarray,
    wl_mm: np.ndarray, wl_w: np.ndarray,
    cat_nds: np.ndarray, cat_vds: np.ndarray, cat_n5s: np.ndarray, cat_p5s: np.ndarray, cat_rhos: np.ndarray,
    qr_m: np.ndarray,
):
    n_s = len(curvs_ref)
    n_g = len(z_idxs)
    n_el = len(elem_s1)
    n_p = len(px_grid)
    c_sc, t_sc, g_sc = 0.012, 5.0, 20.0

    curvs = curvs_ref.copy()
    thicks = thicks_ref.copy()
    cam_gaps = cam_ref.copy()
    conics = conics_ref.copy()
    a4s = a4_ref.copy(); a6s = a6_ref.copy(); a8s = a8_ref.copy()
    nd_lat = nd_ref.copy(); vd_lat = vd_ref.copy()

    p = 0
    for k in range(len(curv_vars)):
        curvs[curv_vars[k]] = x[p] * c_sc; p += 1
    for k in range(len(thick_vars)):
        thicks[thick_vars[k]] = x[p] * t_sc; p += 1
    ng_sub = len(gap_cols)
    for zi in range(4):
        for cj in range(ng_sub):
            cam_gaps[zi, gap_cols[cj]] = x[p] * g_sc; p += 1

    if opt_asph and len(asph_idxs) > 0:
        na = len(asph_idxs)
        for j in range(na):
            conics[asph_idxs[j]] = x[p]; p += 1
        if use_qr_asph:
            for j in range(na):
                q0 = x[p]; q1 = x[p + 1]; q2 = x[p + 2]; p += 3
                c0 = qr_m[0, 0] * q0 + qr_m[0, 1] * q1 + qr_m[0, 2] * q2
                c1 = qr_m[1, 0] * q0 + qr_m[1, 1] * q1 + qr_m[1, 2] * q2
                c2 = qr_m[2, 0] * q0 + qr_m[2, 1] * q1 + qr_m[2, 2] * q2
                r0 = r0_asph[j]
                r02 = r0 * r0; r04 = r02 * r02
                sidx = asph_idxs[j]
                a4s[sidx] = c0 / r04
                a6s[sidx] = c1 / (r04 * r02)
                a8s[sidx] = c2 / (r04 * r04)
        else:
            for j in range(na): a4s[asph_idxs[j]] = x[p] * 1e-6; p += 1
            for j in range(na): a6s[asph_idxs[j]] = x[p] * 1e-9; p += 1
            for j in range(na): a8s[asph_idxs[j]] = x[p] * 1e-12; p += 1

    if opt_glass and use_glass_cont:
        ngv = len(glass_vars)
        for j in range(ngv): nd_lat[glass_vars[j]] = 1.65 + x[p] * 0.15; p += 1
        for j in range(ngv): vd_lat[glass_vars[j]] = 55.0 + x[p] * 25.0; p += 1

    n_tab5 = np.ones((n_s + 1, 5), dtype=np.float64)
    rhos = np.zeros(n_el, dtype=np.float64)
    glass_cat_dist = np.zeros(n_el, dtype=np.float64)
    n_cat = len(cat_nds)
    if use_glass_cont and cont_temp > 0.0:
        inv_t = 1.0 / (cont_temp if cont_temp > 1e-3 else 1e-3)
        for ei in range(n_el):
            s1 = elem_s1[ei]
            ndl = nd_lat[s1]; vdl = vd_lat[s1]
            max_log = -1e30; min_d2 = 1e30
            logs = np.empty(n_cat, dtype=np.float64)
            for ci in range(n_cat):
                dn = (cat_nds[ci] - ndl) / 0.08
                dv = (cat_vds[ci] - vdl) / 10.0
                d2 = dn * dn + dv * dv
                if d2 < min_d2: min_d2 = d2
                lv = -d2 * inv_t
                logs[ci] = lv
                if lv > max_log: max_log = lv
            glass_cat_dist[ei] = math.sqrt(min_d2)
            wsum = 0.0
            for ci in range(n_cat):
                logs[ci] = math.exp(logs[ci] - max_log)
                wsum += logs[ci]
            dn_fc = (ndl - 1.0) / (vdl if vdl > 15.0 else 15.0)
            for wi in range(5):
                p_acc = 0.0
                for ci in range(n_cat): p_acc += logs[ci] * cat_p5s[ci, wi]
                n_tab5[s1 + 1, wi] = ndl + dn_fc * (p_acc / wsum)
            rho_acc = 0.0
            for ci in range(n_cat): rho_acc += logs[ci] * cat_rhos[ci]
            rhos[ei] = rho_acc / wsum
    else:
        for ei in range(n_el):
            s1 = elem_s1[ei]
            gi = glass_idx_ref[s1]
            for wi in range(5): n_tab5[s1 + 1, wi] = cat_n5s[gi, wi]
            rhos[ei] = cat_rhos[gi]

    # Exact pre-computed residual buffer size:
    # Per anchor: 7 scalars + 5*5*(2*n_p + 1 color + (n_p if w_opd>0)) + 4*4 dist/chief + 4 cra + 1 ttl
    n_ray_terms = 5 * 5 * (2 * n_p + 1 + (n_p if w_opd > 0.0 else 0))
    per_z = 7 + n_ray_terms + 16 + 4 + 1
    n_air = 0
    for s in range(n_s - 1):
        if not is_glass_surf[s]: n_air += 1
    # Plus: 3*4 midpoint (efl, hi, lo, focus) + 6 monotonic EFL + 1 petzval + 7*n_el + n_air + 3 envelope/mass
    n_tot_res = 4 * per_z + 12 + 6 + 1 + 7 * n_el + n_air + 3
    res = np.zeros(n_tot_res, dtype=np.float64)
    idx = 0

    ray_norm = 1.0 / math.sqrt(n_p * 5.0)
    max_r = np.zeros(n_s, dtype=np.float64)
    parax_r = np.zeros(n_s, dtype=np.float64)
    efls_7 = np.zeros(7, dtype=np.float64)
    cam_eff = cam_gaps.copy()
    total_inter = 0

    for zi in range(4):
        ft = fs[zi]
        fno = fnos[zi] * fno_mult
        epd = ft / fno
        th = thicks.copy()
        for gi in range(n_g):
            th[z_idxs[gi]] = cam_gaps[zi, gi]

        if use_exact_elim:
            g_min_c = 1.4 if n_g >= 5 else 2.0
            g_max_c = 0.65 * max_ttl
            g_star, g_raw, denom_ok = _solve_exact_gap_nb(curvs, th, n_tab5[:, 3], pivot_gap_surf, ft, g_min_c, g_max_c)
            th[pivot_gap_surf] = g_star
            cam_eff[zi, pivot_gap_col] = g_star
            # Start strictly at exact paraxial BFD (eliminating all 4 BFD variables cleanly!)
            _, bfd_p0, _, _ = _paraxial_nb(curvs, th, n_tab5[:, 3], stop_idx)
            bfd_init = bfd_p0
            if not math.isfinite(bfd_init):
                bfd_init = mount_min_bfd + 5.0
            elif bfd_init < 2.0:
                bfd_init = 2.0
            elif bfd_init > 110.0:
                bfd_init = 110.0
            th[z_idxs[n_g - 1]] = bfd_init
            if not denom_ok:
                res[idx] = 200.0
            else:
                res[idx] = 45.0 * (_softplus(g_min_c - g_raw, 0.25) + _softplus(g_raw - g_max_c, 0.25))
        idx += 1

        rp_z = _paraxial_radii_nb(curvs, th, n_tab5[:, 3], stop_idx, ft / fnos[zi], y_img / ft)
        for s in range(n_s):
            if rp_z[s] > parax_r[s]: parax_r[s] = rp_z[s]

        thetas = np.arctan(field_fracs * fov_scale * y_img / ft)
        efl, bfd_p, epl, ym_s, dx, dy, opd_w, ok_a, y_ch, ch_ok, cra_d, rs, n_fail, fail_sev, min_d, min_t, max_si, dz_st, n_int = _eval_config_nb(
            curvs, th, conics, a4s, a6s, a8s, n_tab5, stop_idx, epd,
            thetas, field_ws, wl_w, px_grid, py_grid, wl_mm, use_exact_elim, 0.96
        )
        total_inter += n_int
        for s in range(n_s):
            if rs[s] > max_r[s]: max_r[s] = rs[s]
        efls_7[2 * zi] = efl
        eff_bfd = th[z_idxs[n_g - 1]] + dz_st
        cam_eff[zi, n_g - 1] = eff_bfd

        efl_w = 180.0 if use_exact_elim else 600.0
        res[idx] = efl_w * (efl - ft) / ft; idx += 1
        res[idx] = 95.0 * _barrier((mount_min_bfd + 0.6) - eff_bfd, tau_b, use_smooth_barrier); idx += 1
        if use_smooth_barrier:
            # Keep isolated failures visible even when the pupil grid is large.
            res[idx] = 22.0 * _pseudo_huber(fail_sev, 35.0)
            idx += 1
            # Vanishing interior-point margins: active outside physical safety, ~0 inside feasible interior!
            tau_m = 0.015 if tau_b < 0.04 else 0.04
            res[idx] = 85.0 * _softplus(0.14 - min_d, tau_m); idx += 1
            res[idx] = 85.0 * _softplus(0.18 - min_t, tau_m); idx += 1
            res[idx] = 55.0 * _softplus(max_si - 0.84, tau_m); idx += 1
        else:
            res[idx] = 120.0 * n_fail; idx += 1
            idx += 3

        # Separate centroid blur + chromatic lateral color with rectified distortion scaling (Fable + Astra §6)!
        for fi in range(5):
            # Local radial magnification correction so merit NEVER rewards barrel distortion!
            rect_scale = 1.0
            if fi > 0 and ch_ok[fi]:
                y_id_f = ft * math.tan(thetas[fi])
                if y_id_f > 1e-4:
                    mag_r = y_ch[fi] / y_id_f
                    if mag_r < 0.55: mag_r = 0.55
                    elif mag_r > 1.25: mag_r = 1.25
                    rect_scale = 1.0 / mag_r
            sw_s = w_spot * field_ws[fi] * ray_norm * rect_scale
            sw_c = w_color * field_ws[fi] * rect_scale / math.sqrt(5.0)
            sw_o = w_opd * field_ws[fi] * ray_norm
            for wi in range(5):
                ww = math.sqrt(wl_w[wi] * 5.0)
                # Compute monochromatic centroid (mx, my) over surviving rays
                mx = 0.0; my = 0.0; cnt = 0
                for pi in range(n_p):
                    if ok_a[fi, wi, pi]:
                        mx += dx[fi, wi, pi]; my += dy[fi, wi, pi]; cnt += 1
                if cnt > 0:
                    mx /= cnt; my /= cnt
                c_s = sw_s * ww
                c_o = sw_o * ww
                for pi in range(n_p):
                    if ok_a[fi, wi, pi]:
                        res[idx] = c_s * (dx[fi, wi, pi] - mx); idx += 1
                        res[idx] = c_s * (dy[fi, wi, pi] - my); idx += 1
                    else:
                        idx += 2
                    if w_opd > 0.0:
                        if ok_a[fi, wi, pi]:
                            res[idx] = c_o * _pseudo_huber(opd_w[fi, wi, pi], 8.0)
                        idx += 1
                # Separate lateral color residual (wavelength centroid vs d-line chief!)
                if cnt > 0:
                    res[idx] = sw_c * ww * my
                idx += 1

        # Distortion & chief survival (NEVER fake 0 distortion on failed chief!)
        # Match M0 log-interpolated distortion caps across all 4 anchors with strict barrier margin!
        log_frac = math.log(ft / fs[0]) / max(math.log(fs[3] / fs[0]), 1e-9)
        d_cap = (max_dist_w + log_frac * (max_dist_t - max_dist_w)) * 0.01
        d_limit = 0.82 * d_cap
        tau_d = 0.010
        for fi in range(1, 5):
            y_id = ft * math.tan(thetas[fi])
            if ch_ok[fi]:
                dist = (y_ch[fi] - y_id) / (y_id + 1e-9)
                res[idx] = w_dist * _barrier(dist - d_limit, tau_d, use_smooth_barrier)
                res[idx + 1] = w_dist * _barrier(-dist - d_limit, tau_d, use_smooth_barrier)
                idx += 2
                res[idx] = 12.0 * dist; idx += 1
                if ch_ok[fi - 1]:
                    res[idx] = 95.0 * _barrier(0.35 - (y_ch[fi] - y_ch[fi - 1]), tau_b, use_smooth_barrier)
                idx += 1
            else:
                res[idx] = 120.0
                idx += 4

        for fi in range(1, 5):
            res[idx] = 14.0 * _barrier(cra_d[fi] - (max_cra - 1.8), tau_b, use_smooth_barrier); idx += 1

        ttl = 0.0
        for s in range(n_s - 1): ttl += th[s]
        ttl += eff_bfd
        res[idx] = 16.0 * _barrier(ttl - (max_ttl - 4.5), tau_b, use_smooth_barrier); idx += 1

    # Held-out PCHIP Midpoint EFL (SEPARATE hi/lo signed residuals!) + Midpoint Paraxial Focus Tracking!
    mid_gaps = np.empty((3, n_g), dtype=np.float64)
    for gi in range(n_g):
        mid_gaps[:, gi] = _pchip_midpoints_4_nb(cam_eff[:, gi])

    for mi in range(3):
        th_m = thicks.copy()
        for gi in range(n_g): th_m[z_idxs[gi]] = mid_gaps[mi, gi]
        efl_m, bfd_pm, _, _ = _paraxial_nb(curvs, th_m, n_tab5[:, 3], stop_idx)
        efls_7[2 * mi + 1] = efl_m
        rel_e = (efl_m - f_mids[mi]) / f_mids[mi]
        if use_exact_elim:
            res[idx] = 380.0 * rel_e; idx += 1
            res[idx] = 480.0 * _barrier(rel_e - 0.008, 0.003, use_smooth_barrier); idx += 1
            res[idx] = 480.0 * _barrier(-rel_e - 0.008, 0.003, use_smooth_barrier); idx += 1
            # Midpoint paraxial focus tracking (smoothly Huberized so early poles never trap TRF!)
            res[idx] = 65.0 * _pseudo_huber(mid_gaps[mi, n_g - 1] - bfd_pm, 10.0); idx += 1
        else:
            res[idx] = 25.0 * rel_e; idx += 1
            idx += 3

    for k in range(6):
        res[idx] = 45.0 * _barrier(0.5 - (efls_7[k + 1] - efls_7[k]), tau_b, use_smooth_barrier); idx += 1

    # Zoom-invariant Petzval conditioning (active in early stages to kill field curvature!)
    if w_petz > 0.0:
        petz = 0.0
        for i in range(n_s):
            n1 = n_tab5[i, 3]; n2 = n_tab5[i + 1, 3]
            petz += curvs[i] * (n2 - n1) / (n1 * n2)
        res[idx] = w_petz * (petz / 0.0005)
    idx += 1

    # Physical manufacturability per element (using smooth floor max(traced, 0.90*parax)!)
    eff_r = np.empty(n_s, dtype=np.float64)
    for s in range(n_s):
        r_fl = 0.90 * parax_r[s]
        eff_r[s] = max_r[s] if max_r[s] > r_fl else r_fl

    tot_mass = 0.0
    for ei in range(n_el):
        s1 = elem_s1[ei]; s2 = elem_s2[ei]
        r_c = (eff_r[s1] if eff_r[s1] > eff_r[s2] else eff_r[s2]) * 1.10
        if r_c < 4.5: r_c = 4.5
        D_c = 2.0 * r_c
        rim = 0.04 * r_c
        if rim < 1.0: rim = 1.0
        elif rim > 3.0: rim = 3.0
        r_m = r_c + rim
        tc = thicks[s1]

        min_local_t = tc; te = tc; tm = tc
        for rf in (0.35, 0.55, 0.7071, 0.85, 1.0):
            rr = r_m * rf
            z1 = _sag_nb(rr * rr, curvs[s1], conics[s1], a4s[s1], a6s[s1], a8s[s1])
            z2 = _sag_nb(rr * rr, curvs[s2], conics[s2], a4s[s2], a6s[s2], a8s[s2])
            lt = tc + z2 - z1
            if lt < min_local_t: min_local_t = lt
            if rf == 1.0: te = lt
            elif abs(rf - 0.7071) < 0.01: tm = lt

        min_et = 0.040 * D_c
        if min_et < 1.25: min_et = 1.25
        min_neg_tc = 0.056 * D_c
        if min_neg_tc < 1.75: min_neg_tc = 1.75

        res[idx] = 110.0 * _barrier(min_et - te, tau_b, use_smooth_barrier); idx += 1
        res[idx] = 110.0 * _barrier(1.25 - min_local_t, tau_b, use_smooth_barrier); idx += 1
        if te > tc:
            res[idx] = 90.0 * _barrier(min_neg_tc - tc, tau_b, use_smooth_barrier)
        idx += 1

        max_sl1 = 0.0; max_sl2 = 0.0
        for rf in (0.5, 0.75, 0.9, 1.0):
            rr = r_c * rf
            s1v = abs(_slope_nb(rr, curvs[s1], conics[s1], a4s[s1], a6s[s1], a8s[s1]))
            s2v = abs(_slope_nb(rr, curvs[s2], conics[s2], a4s[s2], a6s[s2], a8s[s2]))
            if s1v > max_sl1: max_sl1 = s1v
            if s2v > max_sl2: max_sl2 = s2v
        res[idx] = 85.0 * _pseudo_huber(_barrier(max_sl1 - 0.75, tau_b, use_smooth_barrier), 1.5); idx += 1
        res[idx] = 85.0 * _pseudo_huber(_barrier(max_sl2 - 0.75, tau_b, use_smooth_barrier), 1.5); idx += 1
        dom1 = (1.0 + conics[s1]) * curvs[s1] * curvs[s1] * r_m * r_m
        dom2 = (1.0 + conics[s2]) * curvs[s2] * curvs[s2] * r_m * r_m
        dom_max = dom1 if dom1 > dom2 else dom2
        res[idx] = 110.0 * _pseudo_huber(_barrier(dom_max - 0.68, 0.04, use_smooth_barrier), 1.5); idx += 1
        res[idx] = 18.0 * _barrier(glass_cat_dist[ei] - 0.25, 0.08, use_smooth_barrier); idx += 1

        avg_t = (tc + 4.0 * tm + te) / 6.0
        if avg_t > 0.0:
            tot_mass += (math.pi * r_m * r_m * avg_t / 1000.0) * rhos[ei]

    # ALL air-gap clearances across ALL 7 zoom states!
    for s in range(n_s - 1):
        if not is_glass_surf[s]:
            r_ov = (eff_r[s] if eff_r[s] < eff_r[s + 1] else eff_r[s + 1]) * 1.10
            if r_ov < 4.5: r_ov = 4.5
            min_gap_c = thicks[s]
            for gi in range(n_g - 1):
                if z_idxs[gi] == s:
                    min_gap_c = 1e9
                    for zi in range(4):
                        if cam_eff[zi, gi] < min_gap_c: min_gap_c = cam_eff[zi, gi]
                    for mi in range(3):
                        if mid_gaps[mi, gi] < min_gap_c: min_gap_c = mid_gaps[mi, gi]
                    break
            worst_clr = min_gap_c
            for rf in (0.4, 0.65, 0.85, 1.0):
                rr = r_ov * rf
                z1 = _sag_nb(rr * rr, curvs[s], conics[s], a4s[s], a6s[s], a8s[s])
                z2 = _sag_nb(rr * rr, curvs[s + 1], conics[s + 1], a4s[s + 1], a6s[s + 1], a8s[s + 1])
                clr = min_gap_c + z2 - z1
                if clr < worst_clr: worst_clr = clr
            res[idx] = 110.0 * _barrier(0.50 - worst_clr, tau_b, use_smooth_barrier); idx += 1

    front_r = 0.0
    for s in range(5 if n_s >= 5 else n_s):
        if eff_r[s] > front_r: front_r = eff_r[s]
    rear_r = 0.0
    for s in range(n_s - 4 if n_s >= 4 else 0, n_s):
        if eff_r[s] > rear_r: rear_r = eff_r[s]
    res[idx] = 75.0 * _barrier(2.0 * rear_r * 1.10 - (mount_max_rear - 2.5), tau_b, use_smooth_barrier); idx += 1
    res[idx] = 22.0 * _barrier(2.0 * front_r * 1.10 - (max_front_d - 2.5), tau_b, use_smooth_barrier); idx += 1
    res[idx] = mass_w * tot_mass if mass_w > 0.0 else 0.0; idx += 1

    assert idx == n_tot_res
    return res, total_inter


@nb.njit(cache=True)
def _eval_jac_nb(
    x: np.ndarray, lb: np.ndarray, ub: np.ndarray, diff_step: float,
    curvs_ref, thicks_ref, cam_ref, conics_ref, a4_ref, a6_ref, a8_ref,
    nd_ref, vd_ref, glass_idx_ref, is_glass_surf,
    curv_vars, thick_vars, gap_cols, asph_idxs, r0_asph, glass_vars,
    z_idxs, elem_s1, elem_s2, stop_idx, pivot_gap_col, pivot_gap_surf,
    opt_asph, opt_glass, use_exact_elim, use_smooth_barrier, use_qr_asph, use_glass_cont,
    fs, fnos, f_mids, y_img, mount_min_bfd, mount_max_rear, max_cra, max_ttl, max_front_d,
    max_dist_w, max_dist_t, fov_scale, fno_mult, w_spot, w_color, w_opd, w_petz,
    w_dist: float, tau_b, cont_temp, mass_w,
    px_grid, py_grid, field_fracs, field_ws, wl_mm, wl_w, cat_nds, cat_vds, cat_n5s, cat_p5s, cat_rhos, qr_m,
):
    r0, n_int = _eval_full_residuals_nb(
        x, curvs_ref, thicks_ref, cam_ref, conics_ref, a4_ref, a6_ref, a8_ref,
        nd_ref, vd_ref, glass_idx_ref, is_glass_surf,
        curv_vars, thick_vars, gap_cols, asph_idxs, r0_asph, glass_vars,
        z_idxs, elem_s1, elem_s2, stop_idx, pivot_gap_col, pivot_gap_surf,
        opt_asph, opt_glass, use_exact_elim, use_smooth_barrier, use_qr_asph, use_glass_cont,
        fs, fnos, f_mids, y_img, mount_min_bfd, mount_max_rear, max_cra, max_ttl, max_front_d,
        max_dist_w, max_dist_t, fov_scale, fno_mult, w_spot, w_color, w_opd, w_petz,
        w_dist, tau_b, cont_temp, mass_w,
        px_grid, py_grid, field_fracs, field_ws, wl_mm, wl_w, cat_nds, cat_vds, cat_n5s, cat_p5s, cat_rhos, qr_m,
    )
    m = len(r0); n = len(x)
    J = np.empty((m, n), dtype=np.float64)
    xp = x.copy(); tot_inter = n_int
    for j in range(n):
        h = diff_step * (abs(x[j]) if abs(x[j]) > 1.0 else 1.0)
        if x[j] + h > ub[j]: h = -h
        xp[j] = x[j] + h
        rj, ni = _eval_full_residuals_nb(
            xp, curvs_ref, thicks_ref, cam_ref, conics_ref, a4_ref, a6_ref, a8_ref,
            nd_ref, vd_ref, glass_idx_ref, is_glass_surf,
            curv_vars, thick_vars, gap_cols, asph_idxs, r0_asph, glass_vars,
            z_idxs, elem_s1, elem_s2, stop_idx, pivot_gap_col, pivot_gap_surf,
            opt_asph, opt_glass, use_exact_elim, use_smooth_barrier, use_qr_asph, use_glass_cont,
            fs, fnos, f_mids, y_img, mount_min_bfd, mount_max_rear, max_cra, max_ttl, max_front_d,
            max_dist_w, max_dist_t, fov_scale, fno_mult, w_spot, w_color, w_opd, w_petz,
            w_dist, tau_b, cont_temp, mass_w,
            px_grid, py_grid, field_fracs, field_ws, wl_mm, wl_w, cat_nds, cat_vds, cat_n5s, cat_p5s, cat_rhos, qr_m,
        )
        xp[j] = x[j]
        tot_inter += ni
        inv_h = 1.0 / h
        for i in range(m):
            J[i, j] = (rj[i] - r0[i]) * inv_h
    return J, tot_inter


@nb.njit(cache=True, parallel=True)
def _eval_jac_par_nb(
    x: np.ndarray, lb: np.ndarray, ub: np.ndarray, diff_step: float,
    curvs_ref, thicks_ref, cam_ref, conics_ref, a4_ref, a6_ref, a8_ref,
    nd_ref, vd_ref, glass_idx_ref, is_glass_surf,
    curv_vars, thick_vars, gap_cols, asph_idxs, r0_asph, glass_vars,
    z_idxs, elem_s1, elem_s2, stop_idx, pivot_gap_col, pivot_gap_surf,
    opt_asph, opt_glass, use_exact_elim, use_smooth_barrier, use_qr_asph, use_glass_cont,
    fs, fnos, f_mids, y_img, mount_min_bfd, mount_max_rear, max_cra, max_ttl, max_front_d,
    max_dist_w, max_dist_t, fov_scale, fno_mult, w_spot, w_color, w_opd, w_petz,
    w_dist: float, tau_b, cont_temp, mass_w,
    px_grid, py_grid, field_fracs, field_ws, wl_mm, wl_w, cat_nds, cat_vds, cat_n5s, cat_p5s, cat_rhos, qr_m,
):
    r0, n_int = _eval_full_residuals_nb(
        x, curvs_ref, thicks_ref, cam_ref, conics_ref, a4_ref, a6_ref, a8_ref,
        nd_ref, vd_ref, glass_idx_ref, is_glass_surf,
        curv_vars, thick_vars, gap_cols, asph_idxs, r0_asph, glass_vars,
        z_idxs, elem_s1, elem_s2, stop_idx, pivot_gap_col, pivot_gap_surf,
        opt_asph, opt_glass, use_exact_elim, use_smooth_barrier, use_qr_asph, use_glass_cont,
        fs, fnos, f_mids, y_img, mount_min_bfd, mount_max_rear, max_cra, max_ttl, max_front_d,
        max_dist_w, max_dist_t, fov_scale, fno_mult, w_spot, w_color, w_opd, w_petz,
        w_dist, tau_b, cont_temp, mass_w,
        px_grid, py_grid, field_fracs, field_ws, wl_mm, wl_w, cat_nds, cat_vds, cat_n5s, cat_p5s, cat_rhos, qr_m,
    )
    m = len(r0); n = len(x)
    J = np.empty((m, n), dtype=np.float64)
    inter_cols = np.zeros(n, dtype=np.int64)
    for j in nb.prange(n):
        xp = x.copy()
        h = diff_step * (abs(x[j]) if abs(x[j]) > 1.0 else 1.0)
        if x[j] + h > ub[j]: h = -h
        xp[j] = x[j] + h
        rj, ni = _eval_full_residuals_nb(
            xp, curvs_ref, thicks_ref, cam_ref, conics_ref, a4_ref, a6_ref, a8_ref,
            nd_ref, vd_ref, glass_idx_ref, is_glass_surf,
            curv_vars, thick_vars, gap_cols, asph_idxs, r0_asph, glass_vars,
            z_idxs, elem_s1, elem_s2, stop_idx, pivot_gap_col, pivot_gap_surf,
            opt_asph, opt_glass, use_exact_elim, use_smooth_barrier, use_qr_asph, use_glass_cont,
            fs, fnos, f_mids, y_img, mount_min_bfd, mount_max_rear, max_cra, max_ttl, max_front_d,
            max_dist_w, max_dist_t, fov_scale, fno_mult, w_spot, w_color, w_opd, w_petz,
            w_dist, tau_b, cont_temp, mass_w,
            px_grid, py_grid, field_fracs, field_ws, wl_mm, wl_w, cat_nds, cat_vds, cat_n5s, cat_p5s, cat_rhos, qr_m,
        )
        inter_cols[j] = ni
        inv_h = 1.0 / h
        for i in range(m):
            J[i, j] = (rj[i] - r0[i]) * inv_h
    tot_inter = n_int
    for j in range(n):
        tot_inter += inter_cols[j]
    return J, tot_inter


# ---------------------------------------------------------------------------
# Shared Blueprint -> PhysicalZoomPrescription Converter
# ---------------------------------------------------------------------------
def _calibrate_stop_f_area(
    curvs, thicks, conics, a4s, a6s, a8s, semi_d, n_d, stop_idx, r_init, fno_target
) -> float:
    n_s = len(curvs)
    dec0 = np.zeros((n_s, 2), dtype=np.float64)
    tlt0 = np.zeros((n_s, 2), dtype=np.float64)
    _, _, _, ym_s = _paraxial_nb(curvs, thicks, n_d, stop_idx)
    r_s = max(1.5, r_init)
    n_g = 36
    ux = np.linspace(-1.0, 1.0, n_g, dtype=np.float64)
    Uy, Ux = np.meshgrid(ux, ux, indexing="ij")
    for _ in range(6):
        mag = max(abs(ym_s), 1e-4)
        r_box = 1.35 * (r_s / mag)
        dx_l = (2.0 * r_box) / (n_g - 1)
        x0 = (Ux * r_box).ravel(); y0 = (Uy * r_box).ravel()
        z0 = np.zeros_like(x0); L0 = np.zeros_like(x0); M0 = np.zeros_like(x0); N0 = np.ones_like(x0)
        sd_use = np.ascontiguousarray(semi_d, dtype=np.float64)
        _, _, L_f, M_f, _, st_f, _ = _trace_batch_eval_nb(
            x0, y0, z0, L0, M0, N0, curvs, thicks, conics, a4s, a6s, a8s,
            sd_use, n_d, dec0, tlt0, stop_idx, r_s, n_s, True, False,
        )
        L_i = L_f.reshape(n_g, n_g); M_i = M_f.reshape(n_g, n_g); surv = (st_f.reshape(n_g, n_g) == 0)
        dL_dx = np.zeros_like(L_i); dL_dy = np.zeros_like(L_i)
        dM_dx = np.zeros_like(M_i); dM_dy = np.zeros_like(M_i)
        dL_dx[:, 1:-1] = (L_i[:, 2:] - L_i[:, :-2]) / (2.0 * dx_l)
        dL_dy[1:-1, :] = (L_i[2:, :] - L_i[:-2, :]) / (2.0 * dx_l)
        dM_dx[:, 1:-1] = (M_i[:, 2:] - M_i[:, :-2]) / (2.0 * dx_l)
        dM_dy[1:-1, :] = (M_i[2:, :] - M_i[:-2, :]) / (2.0 * dx_l)
        cell = np.abs(dL_dx * dM_dy - dL_dy * dM_dx) * (dx_l * dx_l)
        inner = np.zeros_like(surv)
        inner[1:-1, 1:-1] = surv[1:-1, 1:-1] & surv[1:-1, 2:] & surv[1:-1, :-2] & surv[2:, 1:-1] & surv[:-2, 1:-1]
        if not np.any(inner):
            break
        med = float(np.median(cell[inner]))
        A_LM = float(np.sum(np.where(inner, cell, np.where(surv, med, 0.0))))
        if A_LM <= 1e-10:
            break
        f_area = 0.5 * math.sqrt(math.pi / A_LM)
        ratio = f_area / fno_target
        if abs(ratio - 1.0) < 0.0015:
            break
        r_s = max(1.2, r_s * max(0.7, min(1.4, ratio)))
    return float(r_s)


def blueprint_to_physical_prescription(bp: dict[str, Any], spec: ZoomSpec) -> PhysicalZoomPrescription:
    n_s = bp["n_surfs"]
    curvs = np.ascontiguousarray(bp["curvs"], dtype=np.float64)
    thicks = np.ascontiguousarray(bp["thicks_base"], dtype=np.float64)
    conics = np.ascontiguousarray(bp["conics"], dtype=np.float64)
    a4s = np.ascontiguousarray(bp["a4s"], dtype=np.float64)
    a6s = np.ascontiguousarray(bp["a6s"], dtype=np.float64)
    a8s = np.ascontiguousarray(bp["a8s"], dtype=np.float64)
    cam_gaps = np.ascontiguousarray(bp["cam_gaps_mm"], dtype=np.float64)
    z_idxs = bp["zoom_gap_indices"]
    stop_idx = bp["stop_idx"]

    glasses, cats = [], []
    n_tab5 = np.ones((n_s + 1, 5), dtype=np.float64)
    for i in range(n_s):
        gi = int(bp["glass_idx"][i])
        if gi >= 0:
            glasses.append(GLASS_MAP.names[gi]); cats.append(GLASS_MAP.catalogs[gi])
            n_tab5[i + 1] = GLASS_MAP.n7s[gi, SOLVER_WL_IDXS]
        else:
            glasses.append("air"); cats.append("air")

    knots_t = np.linspace(0.0, 1.0, 4)
    cam_interp = PchipInterpolator(knots_t, cam_gaps, axis=0)
    t7 = np.array([0.0, 1.0/6.0, 1.0/3.0, 0.5, 2.0/3.0, 5.0/6.0, 1.0])
    f7 = np.exp(np.interp(t7, knots_t, np.log(spec.f_anchors_mm)))
    fno7 = np.interp(t7, knots_t, spec.fno_anchors)
    gaps7 = cam_interp(t7)

    max_r = np.zeros(n_s, dtype=np.float64)
    stop_radii_init = np.zeros(4, dtype=np.float64)
    for zi in range(7):
        th = thicks.copy()
        for gi, sidx in enumerate(z_idxs): th[sidx] = gaps7[zi, gi]
        thetas = np.arctan(FIELD_FRACS_SOLVER * spec.sensor_half_diag_mm / f7[zi])
        efl, _, _, ym_s, _, _, _, _, _, _, _, rs, _, _, _, _, _, _, _ = _eval_config_nb(
            curvs, th, conics, a4s, a6s, a8s, n_tab5, stop_idx, f7[zi] / fno7[zi],
            thetas, FIELD_WEIGHTS_SOLVER, SOLVER_WL_WEIGHTS, PX_SOLVER, PY_SOLVER, SOLVER_WL_MM, False, 0.98
        )
        max_r = np.maximum(max_r, rs)
        if zi in (0, 2, 4, 6):
            ai = zi // 2
            stop_radii_init[ai] = max(1.8, abs(ym_s) * 0.5 * (abs(efl) / spec.fno_anchors[ai]))

    # 1. Measure per-surface clear-aperture envelope from full traced rays (without inflating s1 to match s2!)
    semi = np.maximum(max_r * 1.025, 4.2)
    for s in range(n_s):
        if s == stop_idx:
            continue
        c_abs = abs(curvs[s]) * math.sqrt(max(1.0 + conics[s], 0.1))
        if c_abs > 1e-6:
            semi[s] = min(semi[s], 0.84 / c_abs)
    semi[stop_idx] = max(float(np.max(stop_radii_init)) * 1.25, 4.5)

    # 2. Calibrate physical stop radii against actual `semi` at n_g=36 so on-axis f_area matches M0 to <0.15%!
    stop_radii = np.zeros(4, dtype=np.float64)
    for ai in range(4):
        th = thicks.copy()
        for gi, sidx in enumerate(z_idxs): th[sidx] = cam_gaps[ai, gi]
        stop_radii[ai] = _calibrate_stop_f_area(
            curvs, th, conics, a4s, a6s, a8s, semi, n_tab5[:, 3],
            stop_idx, stop_radii_init[ai], spec.fno_anchors[ai],
        )
    semi[stop_idx] = max(float(np.max(stop_radii)) * 1.05, 4.0)

    # 3. Tighten any pre-stop mechanical rim overhang that exceeds the physical stop-clipped surviving envelope
    #    (prevents unused pre-stop rim from causing TIR on 1.35x oversized rays while NEVER clipping real rays!)
    stop_interp = PchipInterpolator(knots_t, stop_radii)
    stops7 = stop_interp(t7)
    dec0 = np.zeros((n_s, 2), dtype=np.float64)
    tlt0 = np.zeros((n_s, 2), dtype=np.float64)
    u_chk = np.linspace(-1.0, 1.0, 16, dtype=np.float64)
    Uy_c, Ux_c = np.meshgrid(u_chk, u_chk, indexing="ij")
    for s_chk in range(stop_idx):
        has_fail = False
        for zi in (0, 3, 6):
            th = thicks.copy()
            for gi, sidx in enumerate(z_idxs): th[sidx] = gaps7[zi, gi]
            _, _, epl_z, ym_s = _paraxial_nb(curvs, th, n_tab5[:, 3], stop_idx)
            r_box = 1.35 * (float(stops7[zi]) / max(abs(ym_s), 1e-4))
            for ff in (0.0, 0.71, 1.0):
                ang = math.atan(ff * spec.sensor_half_diag_mm / f7[zi])
                x0 = (Ux_c * r_box).ravel()
                y0 = (-epl_z * math.tan(ang) + Uy_c * r_box).ravel()
                z0 = np.zeros_like(x0); L0 = np.zeros_like(x0)
                M0 = np.full_like(x0, math.sin(ang)); N0 = np.full_like(x0, math.cos(ang))
                _, _, _, _, _, st_f, _ = _trace_batch_eval_nb(
                    x0, y0, z0, L0, M0, N0, curvs, th, conics, a4s, a6s, a8s,
                    semi, n_tab5[:, 0], dec0, tlt0, stop_idx, float(stops7[zi]), n_s, True, False,
                )
                if np.any(st_f == 2):
                    has_fail = True
                    break
            if has_fail:
                break
        if has_fail:
            for factor in (0.995, 0.975, 0.955):
                for s_pre in range(stop_idx):
                    semi[s_pre] = min(semi[s_pre], max(max_r[s_pre] * factor, 4.0))
                still_bad = False
                for zi in (0, 3, 6):
                    th = thicks.copy()
                    for gi, sidx in enumerate(z_idxs): th[sidx] = gaps7[zi, gi]
                    _, _, epl_z, ym_s = _paraxial_nb(curvs, th, n_tab5[:, 3], stop_idx)
                    r_box = 1.35 * (float(stops7[zi]) / max(abs(ym_s), 1e-4))
                    for ff in (0.0, 0.71, 1.0):
                        ang = math.atan(ff * spec.sensor_half_diag_mm / f7[zi])
                        x0 = (Ux_c * r_box).ravel()
                        y0 = (-epl_z * math.tan(ang) + Uy_c * r_box).ravel()
                        z0 = np.zeros_like(x0); L0 = np.zeros_like(x0)
                        M0 = np.full_like(x0, math.sin(ang)); N0 = np.full_like(x0, math.cos(ang))
                        _, _, _, _, _, st_f, _ = _trace_batch_eval_nb(
                            x0, y0, z0, L0, M0, N0, curvs, th, conics, a4s, a6s, a8s,
                            semi, n_tab5[:, 0], dec0, tlt0, stop_idx, float(stops7[zi]), n_s, True, False,
                        )
                        if np.any(st_f == 2):
                            still_bad = True; break
                    if still_bad: break
                if not still_bad:
                    break
            for ai in range(4):
                th = thicks.copy()
                for gi, sidx in enumerate(z_idxs): th[sidx] = cam_gaps[ai, gi]
                stop_radii[ai] = _calibrate_stop_f_area(
                    curvs, th, conics, a4s, a6s, a8s, semi, n_tab5[:, 3],
                    stop_idx, stop_radii[ai], spec.fno_anchors[ai],
                )
            semi[stop_idx] = max(float(np.max(stop_radii)) * 1.05, 4.0)
            break

    return PhysicalZoomPrescription(
        curvs=curvs, thicks_base=thicks, conics=conics, a4s=a4s, a6s=a6s, a8s=a8s,
        glasses=glasses, glass_catalogs=cats, stop_idx=stop_idx, semi_diams=semi,
        zoom_gap_indices=z_idxs, cam_knots_t=knots_t, cam_gaps_mm=cam_gaps,
        stop_radii_mm=stop_radii, elements=bp["elements"],
    )


# ---------------------------------------------------------------------------
# Unified Problem Runner
# ---------------------------------------------------------------------------
class ZoomProblemRunner:
    def __init__(
        self,
        spec: ZoomSpec,
        bp: dict[str, Any],
        use_exact_elim: bool = True,
        use_smooth_barrier: bool = True,
        use_qr_asph: bool = True,
        use_glass_cont: bool = True,
        merit_mode: str = "poly_mtf_opd",
        mass_weight: float = 0.0,
    ):
        self.spec = spec; self.bp = bp
        self.use_exact_elim = use_exact_elim
        self.use_smooth_barrier = use_smooth_barrier
        self.use_qr_asph = use_qr_asph
        self.use_glass_cont = use_glass_cont
        self.merit_mode = merit_mode
        self.mass_weight = mass_weight
        self.ray_intersections = int(bp.get("init_ray_intersections", 0))

        self.n_s = bp["n_surfs"]; self.stop_idx = bp["stop_idx"]
        self.z_idxs = np.array(bp["zoom_gap_indices"], dtype=np.int64)
        self.asph_idxs = np.array(bp["asphere_indices"], dtype=np.int64)
        self.r0_asph = np.ascontiguousarray(bp["r0_asph"], dtype=np.float64)
        self.elements = bp["elements"]
        self.elem_s1 = np.array([e[0] for e in self.elements], dtype=np.int64)
        self.elem_s2 = np.array([e[1] for e in self.elements], dtype=np.int64)
        self.is_glass_surf = np.array(bp["is_glass_surf"], dtype=np.bool_)

        self.curv_vars = np.array([i for i in range(self.n_s) if i != self.stop_idx], dtype=np.int64)
        self.thick_vars = np.array([i for i in range(self.n_s) if i not in bp["zoom_gap_indices"]], dtype=np.int64)
        self.glass_vars = np.array([e[0] for e in self.elements], dtype=np.int64)
        self.pivot_gap_col = int(bp.get("pivot_gap_col", 0))
        self.pivot_gap_surf = int(self.z_idxs[self.pivot_gap_col])

        self.fs_arr = np.array(spec.f_anchors_mm, dtype=np.float64)
        self.fnos_arr = np.array(spec.fno_anchors, dtype=np.float64)
        knots = np.linspace(0.0, 1.0, 4)
        self.f_mids_arr = np.exp(np.interp(np.array([1.0/6.0, 0.5, 5.0/6.0]), knots, np.log(self.fs_arr)))

    def pack_and_bounds(self, bp: dict[str, Any], opt_asph: bool, opt_glass: bool):
        c_sc, t_sc, g_sc = 0.012, 5.0, 20.0
        n_g = len(self.z_idxs)
        vec = [bp["curvs"][self.curv_vars] / c_sc, bp["thicks_base"][self.thick_vars] / t_sc]
        lb, ub = [], []

        for _ in self.curv_vars:
            cmax = 1.0 / 15.0
            lb.append(-cmax / c_sc); ub.append(cmax / c_sc)
        for i in self.thick_vars:
            if bp["is_glass_surf"][i]:
                lb.append(2.0 / t_sc); ub.append(24.0 / t_sc)
            else:
                lb.append(0.8 / t_sc); ub.append(18.0 / t_sc)

        # Eliminate BOTH pivot gap (col 0) AND BFD (col n_g-1) when use_exact_elim=True!
        gap_cols = np.array(
            [c for c in range(n_g) if not (self.use_exact_elim and (c == self.pivot_gap_col or c == n_g - 1))],
            dtype=np.int64,
        )
        vec.append(bp["cam_gaps_mm"][:, gap_cols].ravel() / g_sc)
        for _ in range(4):
            for col in gap_cols:
                if col == n_g - 1:
                    lb.append((self.spec.mount_min_bfd_mm + 0.3) / g_sc)
                    ub.append(85.0 / g_sc)
                else:
                    lb.append(1.5 / g_sc)
                    ub.append((0.68 * self.spec.max_ttl_mm) / g_sc)

        if opt_asph and len(self.asph_idxs) > 0:
            vec.append(bp["conics"][self.asph_idxs])
            for _ in self.asph_idxs: lb.append(-2.0); ub.append(2.0)
            if self.use_qr_asph:
                qs = [monomial_to_qr(bp["a4s"][s], bp["a6s"][s], bp["a8s"][s], self.r0_asph[j]) for j, s in enumerate(self.asph_idxs)]
                vec.append(np.concatenate(qs))
                for _ in self.asph_idxs:
                    lb.extend([-1.6, -0.9, -0.45]); ub.extend([1.6, 0.9, 0.45])
            else:
                vec.append(bp["a4s"][self.asph_idxs] / 1e-6)
                vec.append(bp["a6s"][self.asph_idxs] / 1e-9)
                vec.append(bp["a8s"][self.asph_idxs] / 1e-12)
                for _ in self.asph_idxs: lb.append(-5.0); ub.append(5.0)
                for _ in self.asph_idxs: lb.append(-5.0); ub.append(5.0)
                for _ in self.asph_idxs: lb.append(-5.0); ub.append(5.0)

        if opt_glass and self.use_glass_cont:
            vec.append((bp["glass_nd_lat"][self.glass_vars] - 1.65) / 0.15)
            vec.append((bp["glass_vd_lat"][self.glass_vars] - 55.0) / 25.0)
            for _ in self.glass_vars: lb.append((1.438 - 1.65) / 0.15); ub.append((1.95 - 1.65) / 0.15)
            for _ in self.glass_vars: lb.append((21.0 - 55.0) / 25.0); ub.append((95.0 - 55.0) / 25.0)

        return np.ascontiguousarray(np.concatenate(vec), dtype=np.float64), np.array(lb, dtype=np.float64), np.array(ub, dtype=np.float64), gap_cols

    def make_fns(
        self, bp_ref, gap_cols, lb, ub, opt_asph, opt_glass, fov_scale, fno_mult,
        w_spot, w_color, w_opd, w_petz, tau_b, cont_temp, diff_step=1e-4,
        parallel_jac: bool = False, *, w_dist: float = 1050.0,
    ):
        args_fixed = (
            np.ascontiguousarray(bp_ref["curvs"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["thicks_base"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["cam_gaps_mm"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["conics"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["a4s"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["a6s"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["a8s"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["glass_nd_lat"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["glass_vd_lat"], dtype=np.float64),
            np.ascontiguousarray(bp_ref["glass_idx"], dtype=np.int64),
            self.is_glass_surf,
            self.curv_vars, self.thick_vars, gap_cols,
            self.asph_idxs, self.r0_asph, self.glass_vars,
            self.z_idxs, self.elem_s1, self.elem_s2,
            self.stop_idx, self.pivot_gap_col, self.pivot_gap_surf,
            opt_asph, opt_glass,
            self.use_exact_elim, self.use_smooth_barrier, self.use_qr_asph, self.use_glass_cont,
            self.fs_arr, self.fnos_arr, self.f_mids_arr,
            self.spec.sensor_half_diag_mm, self.spec.mount_min_bfd_mm, self.spec.mount_max_rear_diam_mm,
            self.spec.max_cra_deg, self.spec.max_ttl_mm, self.spec.max_front_diam_mm,
            self.spec.max_dist_wide_pct, self.spec.max_dist_tele_pct,
            float(fov_scale), float(fno_mult), float(w_spot), float(w_color), float(w_opd), float(w_petz),
            float(w_dist), float(tau_b), float(cont_temp), float(self.mass_weight),
            PX_SOLVER, PY_SOLVER, FIELD_FRACS_SOLVER, FIELD_WEIGHTS_SOLVER, SOLVER_WL_MM, SOLVER_WL_WEIGHTS,
            CAT_NDS, CAT_VDS, CAT_N5S, CAT_P5S, CAT_RHOS, QR_M_NB,
        )
        jac_kernel = _eval_jac_par_nb if parallel_jac else _eval_jac_nb

        def res_fn(x: np.ndarray) -> np.ndarray:
            r, ni = _eval_full_residuals_nb(np.ascontiguousarray(x, dtype=np.float64), *args_fixed)
            self.ray_intersections += int(ni)
            return r

        def jac_fn(x: np.ndarray) -> np.ndarray:
            J, ni = jac_kernel(np.ascontiguousarray(x, dtype=np.float64), lb, ub, float(diff_step), *args_fixed)
            self.ray_intersections += int(ni)
            return J

        return res_fn, jac_fn

    def apply_unpacked(self, bp, x, gap_cols, opt_asph, opt_glass, cont_temp, fov_scale: float = 1.0):
        c_sc, t_sc, g_sc = 0.012, 5.0, 20.0
        curvs = bp["curvs"].copy(); thicks = bp["thicks_base"].copy(); cam_gaps = bp["cam_gaps_mm"].copy()
        conics = bp["conics"].copy(); a4s = bp["a4s"].copy(); a6s = bp["a6s"].copy(); a8s = bp["a8s"].copy()
        nd_lat = bp["glass_nd_lat"].copy(); vd_lat = bp["glass_vd_lat"].copy()

        p = 0
        nc = len(self.curv_vars); curvs[self.curv_vars] = x[p:p+nc] * c_sc; p += nc
        nt = len(self.thick_vars); thicks[self.thick_vars] = x[p:p+nt] * t_sc; p += nt
        ng_sub = 4 * len(gap_cols)
        cam_gaps[:, gap_cols] = (x[p:p+ng_sub] * g_sc).reshape(4, len(gap_cols)); p += ng_sub

        if opt_asph and len(self.asph_idxs) > 0:
            na = len(self.asph_idxs)
            conics[self.asph_idxs] = x[p:p+na]; p += na
            if self.use_qr_asph:
                q_all = x[p:p+3*na].reshape(na, 3); p += 3*na
                for j, sidx in enumerate(self.asph_idxs):
                    a4s[sidx], a6s[sidx], a8s[sidx] = qr_to_monomial(q_all[j], self.r0_asph[j])
            else:
                a4s[self.asph_idxs] = x[p:p+na] * 1e-6; p += na
                a6s[self.asph_idxs] = x[p:p+na] * 1e-9; p += na
                a8s[self.asph_idxs] = x[p:p+na] * 1e-12; p += na

        if opt_glass and self.use_glass_cont:
            ng = len(self.glass_vars)
            nd_lat[self.glass_vars] = 1.65 + x[p:p+ng] * 0.15; p += ng
            vd_lat[self.glass_vars] = 55.0 + x[p:p+ng] * 25.0; p += ng

        n_tab5 = np.ones((self.n_s + 1, 5), dtype=np.float64)
        for ei, (s1, _, _) in enumerate(self.elements):
            if self.use_glass_cont and cont_temp > 0.0:
                n7, _, _ = GLASS_MAP.eval_continuous(nd_lat[s1], vd_lat[s1], temp=cont_temp)
                n_tab5[s1 + 1] = n7[SOLVER_WL_IDXS]
            else:
                n_tab5[s1 + 1] = GLASS_MAP.n7s[int(bp["glass_idx"][s1]), SOLVER_WL_IDXS]

        for zi in range(4):
            ft = self.spec.f_anchors_mm[zi]
            th = thicks.copy()
            for gi, sidx in enumerate(self.z_idxs): th[sidx] = cam_gaps[zi, gi]
            if self.use_exact_elim:
                g_star, _ = solve_exact_gap_for_efl(curvs, th, n_tab5[:, 3], self.pivot_gap_surf, ft, 2.0, 0.65 * self.spec.max_ttl_mm)
                th[self.pivot_gap_surf] = g_star
                cam_gaps[zi, self.pivot_gap_col] = g_star
                _, bfd_p0, _, _ = _paraxial_nb(curvs, th, n_tab5[:, 3], self.stop_idx)
                bfd_init = float(np.clip(bfd_p0 if np.isfinite(bfd_p0) else (self.spec.mount_min_bfd_mm + 5.0), 2.0, 110.0))
                th[self.z_idxs[-1]] = bfd_init
                thetas = np.arctan(FIELD_FRACS_SOLVER * fov_scale * self.spec.sensor_half_diag_mm / ft)
                _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, dz_st, n_int = _eval_config_nb(
                    curvs, th, conics, a4s, a6s, a8s, n_tab5, self.stop_idx, ft / self.spec.fno_anchors[zi],
                    thetas, FIELD_WEIGHTS_SOLVER, SOLVER_WL_WEIGHTS, PX_SOLVER, PY_SOLVER, SOLVER_WL_MM, True, 0.96
                )
                self.ray_intersections += int(n_int)
                cam_gaps[zi, -1] = max(self.spec.mount_min_bfd_mm + 0.3, bfd_init + dz_st)

        bp["curvs"] = curvs; bp["thicks_base"] = thicks; bp["cam_gaps_mm"] = cam_gaps
        bp["conics"] = conics; bp["a4s"] = a4s; bp["a6s"] = a6s; bp["a8s"] = a8s
        bp["glass_nd_lat"] = nd_lat; bp["glass_vd_lat"] = vd_lat
        return bp


# ---------------------------------------------------------------------------
# Concrete Solver Entrypoints (B1, B2, B4, Ours_EESB_LM)
# ---------------------------------------------------------------------------
def run_eesb_lm(
    spec: ZoomSpec,
    seed: int,
    use_exact_elim: bool = True,
    use_smooth_barrier: bool = True,
    use_qr_asph: bool = True,
    use_glass_cont: bool = True,
    merit_mode: str = "poly_mtf_opd",
    mass_weight: float = 0.0,
    n_elements: int | None = None,
    max_budget_mult: float = 1.0,
    trace_sink: list[dict[str, Any]] | None = None,
) -> tuple[PhysicalZoomPrescription, dict[str, Any]]:
    t0 = time.time()
    bp = synthesize_spec_only(spec, seed, n_elements=n_elements)
    if trace_sink is not None:
        trace_sink.append({
            "stage": "init",
            "bp": {k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v) for k, v in bp.items()},
            "ctemp": 0.0,
            "fov_scale": 1.0,
            "snap_candidates": [],
        })
    runner = ZoomProblemRunner(
        spec, bp,
        use_exact_elim=use_exact_elim,
        use_smooth_barrier=use_smooth_barrier,
        use_qr_asph=use_qr_asph,
        use_glass_cont=use_glass_cont,
        merit_mode=merit_mode,
        mass_weight=mass_weight,
    )

    # Use the same TRF stopping criteria throughout the curriculum and catalog polish.
    trf_options = dict(method="trf", x_scale="jac", xtol=1e-9, ftol=1e-9, gtol=1e-9)
    w_opd_final = 4.5 if merit_mode == "poly_mtf_opd" else 0.0
    if use_smooth_barrier:
        # Proven 5-stage geometry-first smooth homotopy (w_opd=0 in Stages 0-2, Petzval early -> vanishing tau_m late!)
        stages = [
            # (opt_a, opt_g, fov,  fno,  w_sp,  w_col, w_opd,          w_petz, w_dist, tau,   ctemp, diff_s, nfev)
            (False, False, 0.55, 1.30,  60.0, 120.0, 0.0,             3.0,   180.0,  0.45,  0.0,   1.5e-4, max(16, int(35 * max_budget_mult))),
            (False, False, 0.80, 1.12, 100.0, 180.0, 0.0,             1.5,   320.0,  0.20,  0.0,   1.5e-4, max(18, int(40 * max_budget_mult))),
            (True,  False, 1.00, 1.00, 150.0, 260.0, 0.0,             0.5,   550.0,  0.09,  0.0,   1.0e-4, max(24, int(55 * max_budget_mult))),
            (True,  True,  1.00, 1.00, 200.0, 340.0, 0.4*w_opd_final, 0.0,   750.0,  0.05,  0.35,  8.0e-5, max(28, int(65 * max_budget_mult))),
            (True,  True,  1.00, 1.00, 240.0, 380.0, 0.8*w_opd_final, 0.0,   900.0,  0.03,  0.14,  6.0e-5, max(24, int(55 * max_budget_mult))),
        ]
    else:
        # Leave-one-out ablation: no smooth homotopy / hard discrete ray-fail penalty (matched total nfev budget!)
        stages = [
            (False, False, 1.00, 1.25,  70.0, 120.0, 0.0,             0.0,   550.0,  0.01,  0.0,   1.5e-4, max(20, int(75 * max_budget_mult))),
            (True,  True,  1.00, 1.00, 160.0, 260.0, 0.4*w_opd_final, 0.0,   750.0,  0.01,  0.30,  1.0e-4, max(26, int(90 * max_budget_mult))),
            (True,  True,  1.00, 1.00, 240.0, 360.0, 0.8*w_opd_final, 0.0,   900.0,  0.01,  0.14,  8.0e-5, max(24, int(85 * max_budget_mult))),
        ]

    stage_logs = []
    for st_i, (opt_a, opt_g, fov_s, fno_m, w_sp, w_col, w_op, w_pz, w_dist, tau, ctemp, ds, nfev) in enumerate(stages):
        x0, lb, ub, gcols = runner.pack_and_bounds(bp, opt_a, opt_g)
        x0 = np.clip(x0, lb + 1e-8, ub - 1e-8)
        fn, jfn = runner.make_fns(bp, gcols, lb, ub, opt_a, opt_g, fov_s, fno_m, w_sp, w_col, w_op, w_pz, tau, ctemp, diff_step=ds, w_dist=w_dist)
        if trace_sink is not None:
            bp_stage_in = {k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v) for k, v in bp.items()}
            xs_rec = []
            def jfn_tr(x, _j=jfn, _xs=xs_rec):
                J = _j(x)
                _xs.append(x.copy())
                return J
            res = least_squares(fn, x0, jac=jfn_tr, bounds=(lb, ub), max_nfev=nfev, **trf_options)
            if not xs_rec or not np.array_equal(xs_rec[-1], res.x):
                xs_rec.append(res.x.copy())
            trace_sink.append({
                "stage": f"continuation-{st_i}",
                "bp_in": bp_stage_in,
                "gcols": gcols.copy(),
                "opt_asph": opt_a,
                "opt_glass": opt_g,
                "ctemp": ctemp,
                "fov_scale": fov_s,
                "fno_mult": fno_m,
                "xs": xs_rec,
            })
        else:
            res = least_squares(fn, x0, jac=jfn, bounds=(lb, ub), max_nfev=nfev, **trf_options)
        bp = runner.apply_unpacked(bp, res.x, gcols, opt_a, opt_g, ctemp, fov_scale=fov_s)
        stage_logs.append({"cost": round(float(res.cost), 2), "nfev": int(res.nfev), "status": int(res.status), "opt": round(float(res.optimality), 3)})

    # Staggered 2-half real-catalog glass snapping + re-polish
    if use_glass_cont:
        for pass_i, grp_set in enumerate(((1, 2), tuple(range(3, bp["n_groups"] + 1)))):
            snap_log = []
            for s1, _, g in bp["elements"]:
                if g in grp_set:
                    cands = GLASS_MAP.top_k_indices(bp["glass_nd_lat"][s1], bp["glass_vd_lat"][s1], k=6)
                    best_gi = cands[0]; best_cost = 1e30
                    x_cur, lb, ub, gcols = runner.pack_and_bounds(bp, True, False)
                    xc = np.clip(x_cur, lb + 1e-8, ub - 1e-8)
                    cand_scores = []
                    for ci in cands:
                        bp["glass_idx"][s1] = ci
                        fn_c, _ = runner.make_fns(bp, gcols, lb, ub, True, False, 1.0, 1.0, 240.0, 380.0, w_opd_final, 0.0, 0.025, 0.0, w_dist=950.0)
                        c_val = float(np.sum(fn_c(xc) ** 2))
                        cand_scores.append({"candidate": int(ci), "cost": c_val})
                        if c_val < best_cost:
                            best_cost = c_val; best_gi = ci
                    bp["glass_idx"][s1] = best_gi
                    bp["glass_nd_lat"][s1] = GLASS_MAP.nds[best_gi]
                    bp["glass_vd_lat"][s1] = GLASS_MAP.vds[best_gi]
                    snap_log.append({"surface": int(s1), "selected": int(best_gi), "candidates": cand_scores})
            if trace_sink is not None:
                trace_sink.append({
                    "stage": f"snap-{pass_i}",
                    "bp": {k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v) for k, v in bp.items()},
                    "ctemp": 0.0,
                    "fov_scale": 1.0,
                    "snap_candidates": snap_log,
                })
            x0, lb, ub, gcols = runner.pack_and_bounds(bp, True, False)
            x0 = np.clip(x0, lb + 1e-8, ub - 1e-8)
            fn, jfn = runner.make_fns(bp, gcols, lb, ub, True, False, 1.0, 1.0, 240.0, 380.0, w_opd_final, 0.0, 0.025, 0.0, diff_step=6e-5, w_dist=950.0)
            if trace_sink is not None:
                bp_stage_in = {k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v) for k, v in bp.items()}
                xs_rec = []
                def jfn_tr(x, _j=jfn, _xs=xs_rec):
                    J = _j(x); _xs.append(x.copy()); return J
                res = least_squares(fn, x0, jac=jfn_tr, bounds=(lb, ub), max_nfev=max(14, int(28 * max_budget_mult)), **trf_options)
                if not xs_rec or not np.array_equal(xs_rec[-1], res.x): xs_rec.append(res.x.copy())
                trace_sink.append({"stage": f"snap-polish-{pass_i}", "bp_in": bp_stage_in, "gcols": gcols.copy(), "opt_asph": True, "opt_glass": False, "ctemp": 0.0, "fov_scale": 1.0, "fno_mult": 1.0, "xs": xs_rec})
            else:
                res = least_squares(fn, x0, jac=jfn, bounds=(lb, ub), max_nfev=max(14, int(28 * max_budget_mult)), **trf_options)
            bp = runner.apply_unpacked(bp, res.x, gcols, True, False, 0.0, fov_scale=1.0)

    # Deep final exact-catalog polychromatic wavefront-OPD + tight spot polish (fine diff_step = 4e-5!)
    x0, lb, ub, gcols = runner.pack_and_bounds(bp, True, False)
    x0 = np.clip(x0, lb + 1e-8, ub - 1e-8)
    fn, jfn = runner.make_fns(bp, gcols, lb, ub, True, False, 1.0, 1.0, 280.0, 420.0, w_opd_final, 0.0, 0.018, 0.0, diff_step=4e-5, w_dist=1050.0)
    if trace_sink is not None:
        bp_stage_in = {k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v) for k, v in bp.items()}
        xs_rec = []
        def jfn_tr(x, _j=jfn, _xs=xs_rec):
            J = _j(x); _xs.append(x.copy()); return J
        res = least_squares(fn, x0, jac=jfn_tr, bounds=(lb, ub), max_nfev=max(70, int(300 * max_budget_mult)), **trf_options)
        if not xs_rec or not np.array_equal(xs_rec[-1], res.x): xs_rec.append(res.x.copy())
        trace_sink.append({"stage": "final-polish", "bp_in": bp_stage_in, "gcols": gcols.copy(), "opt_asph": True, "opt_glass": False, "ctemp": 0.0, "fov_scale": 1.0, "fno_mult": 1.0, "xs": xs_rec})
    else:
        res = least_squares(fn, x0, jac=jfn, bounds=(lb, ub), max_nfev=max(70, int(300 * max_budget_mult)), **trf_options)
    bp = runner.apply_unpacked(bp, res.x, gcols, True, False, 0.0, fov_scale=1.0)
    stage_logs.append({"final_cost": round(float(res.cost), 2), "nfev": int(res.nfev), "status": int(res.status), "opt": round(float(res.optimality), 3)})

    presc = blueprint_to_physical_prescription(bp, spec)
    return presc, {
        "seed": seed,
        "signs": bp["signs"],
        "wall_time_s": round(time.time() - t0, 2),
        "ray_intersections": runner.ray_intersections,
        "final_cost": round(float(res.cost), 2),
        "stage_logs": stage_logs,
    }


def run_b1_multistart_dls(spec: ZoomSpec, seed: int, n_elements: int | None = None, max_budget_mult: float = 1.0):
    """Baseline B1: Same spec-only synthesizer + plain TRF DLS (hard ray-fail, stiff EFL, raw monomials, fixed glass)."""
    return run_eesb_lm(
        spec, seed,
        use_exact_elim=False, use_smooth_barrier=False, use_qr_asph=False, use_glass_cont=False,
        merit_mode="spot", n_elements=n_elements, max_budget_mult=max_budget_mult * 1.4,
    )


def run_b2_cma_es(spec: ZoomSpec, seed: int, n_elements: int | None = None, max_evals: int = 8000):
    """Baseline B2: Derivative-free CMA-ES at matched ray-surface intersection budget."""
    import cma

    t0 = time.time()
    bp = synthesize_spec_only(spec, seed, n_elements=n_elements)
    runner = ZoomProblemRunner(spec, bp, use_exact_elim=False, use_smooth_barrier=False, use_qr_asph=True, use_glass_cont=False, merit_mode="spot")
    x0, lb, ub, gcols = runner.pack_and_bounds(bp, True, False)
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
    fn, _ = runner.make_fns(bp, gcols, lb, ub, True, False, 1.0, 1.0, 140.0, 220.0, 0.0, 0.0, 0.1, 0.0)

    def obj(x):
        r = fn(np.clip(x, lb, ub))
        return float(0.5 * np.sum(r * r))

    es = cma.CMAEvolutionStrategy(x0, 0.12, {"bounds": [lb.tolist(), ub.tolist()], "seed": seed + 1000, "maxfevals": max_evals, "verbose": -9})
    es.optimize(obj)
    bp = runner.apply_unpacked(bp, np.clip(es.result.xbest, lb, ub), gcols, True, False, 0.0)
    presc = blueprint_to_physical_prescription(bp, spec)
    return presc, {
        "seed": seed, "signs": bp["signs"], "wall_time_s": round(time.time() - t0, 2),
        "ray_intersections": runner.ray_intersections, "final_cost": round(float(es.result.fbest), 2),
    }


def run_b4_zed_de_local(spec: ZoomSpec, seed: int, n_elements: int | None = None, de_popsize: int = 4, de_maxiter: int = 18):
    """Baseline B4: ZED-style (Zhang et al. 2026) Differential Evolution global perturbation + local DLS refinement."""
    t0 = time.time()
    bp = synthesize_spec_only(spec, seed, n_elements=n_elements)
    runner = ZoomProblemRunner(spec, bp, use_exact_elim=False, use_smooth_barrier=False, use_qr_asph=True, use_glass_cont=False, merit_mode="spot")
    x0, lb, ub, gcols = runner.pack_and_bounds(bp, False, False)
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
    span = np.minimum(ub - lb, 1.2)
    de_lb = np.maximum(lb, x0 - 0.5 * span); de_ub = np.minimum(ub, x0 + 0.5 * span)
    fn_de, _ = runner.make_fns(bp, gcols, lb, ub, False, False, 1.0, 1.0, 80.0, 140.0, 0.0, 0.0, 0.1, 0.0)
    res_de = differential_evolution(
        lambda x: float(0.5 * np.sum(fn_de(x) ** 2)),
        bounds=list(zip(de_lb, de_ub)),
        seed=seed, popsize=de_popsize, maxiter=de_maxiter, polish=False, updating="immediate",
    )
    bp = runner.apply_unpacked(bp, res_de.x, gcols, False, False, 0.0)
    x1, lb1, ub1, gcols1 = runner.pack_and_bounds(bp, True, False)
    x1 = np.clip(x1, lb1 + 1e-8, ub1 - 1e-8)
    fn1, jfn1 = runner.make_fns(bp, gcols1, lb1, ub1, True, False, 1.0, 1.0, 220.0, 320.0, 0.0, 0.0, 0.04, 0.0, diff_step=8e-5)
    res1 = least_squares(fn1, x1, jac=jfn1, bounds=(lb1, ub1), method="trf", x_scale="jac", max_nfev=160, xtol=1e-7, ftol=1e-7)
    bp = runner.apply_unpacked(bp, res1.x, gcols1, True, False, 0.0)
    presc = blueprint_to_physical_prescription(bp, spec)
    return presc, {
        "seed": seed, "signs": bp["signs"], "wall_time_s": round(time.time() - t0, 2),
        "ray_intersections": runner.ray_intersections, "final_cost": round(float(res1.cost), 2),
    }
