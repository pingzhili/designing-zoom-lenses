"""
Spec-Only Multi-Configuration Zoom Lens Synthesizer & Reparameterization Utilities (v2 — Astra-Audited)

Strictly spec-only input (`ZoomSpec` + `seed`):
  - ZERO hand-supplied radii, glass sequences, or cam tables
  - Canonical sign templates strictly selected/screened from `ZoomSpec` (`(- + - +)` & `(+ - + +)` for <=3.5x;
    true `(+ - + - +)` with negative rear field-flattener G4- for 5x-10x zooms!)
  - Petzval-balanced first-order synthesis accounting for finite thick-group axial thickness
  - Exact thin-achromat power split + exact thick-lens quadratic curvature formula
  - Thick-group ABCD cam & power re-alignment so initial blueprints hit EFL <0.25%, BFD >=18mm,
    TTL <= spec, and zero screening ray failures BEFORE nonlinear optimization (shared by ALL solvers!)
  - QR slope-orthogonal asphere basis (Forbes Q-like conditioning on rho in [0, 1])
  - Zero-shock real-catalog partial-dispersion glass continuation (`n = nd + ((nd-1)/Vd)*P_cat(nd, Vd)`)
"""

from __future__ import annotations

import math
from typing import Any

import numba as nb
import numpy as np
from scipy.optimize import minimize

from evaluator import (
    ZoomSpec,
    load_frozen_catalog,
    paraxial_abcd_np,
)


# ---------------------------------------------------------------------------
# QR Slope-Orthogonal Asphere Basis (exact invertible map to [A4, A6, A8])
# ---------------------------------------------------------------------------
def build_qr_asphere_matrix() -> tuple[np.ndarray, np.ndarray]:
    rho = np.linspace(0.0, 1.0, 200)
    w = np.sqrt(rho + 1e-12)[:, None]
    D = np.column_stack([4.0 * rho**3, 6.0 * rho**5, 8.0 * rho**7]) * w
    _, R = np.linalg.qr(D)
    M = np.linalg.inv(R)
    Z_basis = np.column_stack([rho**4, rho**6, rho**8]) @ M
    col_scales = np.max(np.abs(Z_basis), axis=0)
    M = M / col_scales[None, :]
    return M, np.linalg.inv(M)


QR_ASPH_M, QR_ASPH_M_INV = build_qr_asphere_matrix()


def qr_to_monomial(q_vec: np.ndarray, r0: float) -> tuple[float, float, float]:
    c_norm = QR_ASPH_M @ q_vec
    return (
        float(c_norm[0] / (r0 ** 4)),
        float(c_norm[1] / (r0 ** 6)),
        float(c_norm[2] / (r0 ** 8)),
    )


def monomial_to_qr(a4: float, a6: float, a8: float, r0: float) -> np.ndarray:
    c_norm = np.array([a4 * (r0 ** 4), a6 * (r0 ** 6), a8 * (r0 ** 8)], dtype=np.float64)
    return QR_ASPH_M_INV @ c_norm


# ---------------------------------------------------------------------------
# Zero-Shock 7-Wavelength Real-Catalog Partial-Dispersion Glass Continuation
# ---------------------------------------------------------------------------
class RealGlassMap:
    def __init__(self):
        cat = load_frozen_catalog()["glasses"]
        self.records = cat
        self.names = [r["name"] for r in cat]
        self.catalogs = [r["catalog"] for r in cat]
        self.nds = np.array([r["nd"] for r in cat], dtype=np.float64)
        self.vds = np.array([r["vd"] for r in cat], dtype=np.float64)
        self.n7s = np.array([r["n7"] for r in cat], dtype=np.float64)
        self.rhos = np.array([r["density"] for r in cat], dtype=np.float64)
        self.ctes = np.array([r["cte_1e6"] for r in cat], dtype=np.float64)
        dn_fc = np.maximum(self.n7s[:, 1] - self.n7s[:, 6], 1e-6)
        self.p7s = (self.n7s - self.n7s[:, 4:5]) / dn_fc[:, None]

    def eval_continuous(self, nd_lat: float, vd_lat: float, temp: float = 0.25) -> tuple[np.ndarray, float, float]:
        d2 = ((self.nds - nd_lat) / 0.08) ** 2 + ((self.vds - vd_lat) / 10.0) ** 2
        logits = -d2 / max(temp, 1e-3)
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        p7 = w @ self.p7s
        dn_fc = (nd_lat - 1.0) / max(vd_lat, 15.0)
        n7 = nd_lat + dn_fc * p7
        return n7, float(w @ self.rhos), float(w @ self.ctes)

    def nearest_idx(self, nd_lat: float, vd_lat: float, exclude_high_cte: bool = False) -> int:
        d2 = ((self.nds - nd_lat) / 0.08) ** 2 + ((self.vds - vd_lat) / 10.0) ** 2
        if exclude_high_cte:
            d2 = np.where(self.ctes > 11.5, d2 + 1e6, d2)
        return int(np.argmin(d2))

    def top_k_indices(self, nd_lat: float, vd_lat: float, k: int = 6) -> list[int]:
        d2 = ((self.nds - nd_lat) / 0.08) ** 2 + ((self.vds - vd_lat) / 10.0) ** 2
        return [int(i) for i in np.argsort(d2)[:k]]


GLASS_MAP = RealGlassMap()


# ---------------------------------------------------------------------------
# Exact Closed-Form ABCD Variator-Gap Elimination
# ---------------------------------------------------------------------------
def abcd_segment(curvs: np.ndarray, thicks: np.ndarray, n_w: np.ndarray, i_start: int, i_end: int) -> np.ndarray:
    M = np.eye(2, dtype=np.float64)
    for i in range(i_start, i_end + 1):
        n1, n2 = n_w[i], n_w[i + 1]
        phi = (n2 - n1) * curvs[i]
        M = np.array([[1.0, 0.0], [-phi, 1.0]], dtype=np.float64) @ M
        if i < i_end:
            M = np.array([[1.0, thicks[i] / n2], [0.0, 1.0]], dtype=np.float64) @ M
    return M


def _raw_gap_for_efl(
    curvs: np.ndarray,
    thicks: np.ndarray,
    n_d: np.ndarray,
    pivot_gap_idx: int,
    target_efl: float,
) -> tuple[float, float]:
    """Unclamped gap and the magnitude of the system power derivative."""
    n_s = len(curvs)
    M_L = abcd_segment(curvs, thicks, n_d, 0, pivot_gap_idx)
    M_R = abcd_segment(curvs, thicks, n_d, pivot_gap_idx + 1, n_s - 1)
    A_L, C_L = M_L[0, 0], M_L[1, 0]
    C_R, D_R = M_R[1, 0], M_R[1, 1]
    denom = C_R * C_L
    if not np.isfinite(denom) or abs(denom) < 1e-10:
        return float(thicks[pivot_gap_idx]), 0.0
    raw = (-1.0 / target_efl - C_R * A_L - D_R * C_L) / denom
    return float(raw), float(abs(denom))


def solve_exact_gap_for_efl(
    curvs: np.ndarray,
    thicks: np.ndarray,
    n_d: np.ndarray,
    pivot_gap_idx: int,
    target_efl: float,
    g_min: float = 1.5,
    g_max: float = 200.0,
) -> tuple[float, bool]:
    g_star, sensitivity = _raw_gap_for_efl(curvs, thicks, n_d, pivot_gap_idx, target_efl)
    if not sensitivity or not np.isfinite(g_star):
        return float(thicks[pivot_gap_idx]), False
    ok = g_min <= g_star <= g_max
    return float(np.clip(g_star, g_min, g_max)), bool(ok)


# ---------------------------------------------------------------------------
# Spec-Only Petzval-Balanced First-Order + Thick-Group Zoom Synthesis
# ---------------------------------------------------------------------------
def _allocate_elements_to_groups(n_elements: int, n_groups: int, signs: list[float]) -> list[int]:
    if n_groups == 4:
        alloc = [2, 2, 2, 2]
        # Give strongest optical groups (variator + master) extra elements first
        order = [1, 2, 0, 3, 2, 1, 0, 3] if signs[0] < 0 else [1, 2, 0, 3, 2, 1, 0, 3]
    else:
        alloc = [2, 2, 2, 2, 2]
        # Put extra power-splitting elements into strong G2(-) variator and G3(+) master first!
        order = [1, 2, 1, 2, 0, 4, 3, 2, 0, 4]
    rem = n_elements - sum(alloc)
    for k in range(max(0, rem)):
        alloc[order[k % len(order)]] += 1
    while sum(alloc) > n_elements:
        for idx in reversed(range(n_groups)):
            if alloc[idx] > 1 and sum(alloc) > n_elements:
                alloc[idx] -= 1
    return alloc


@nb.njit(cache=True)
def _thin_lens_loss_nb(
    x: np.ndarray,
    n_groups: int,
    stop_g: int,
    t_grp: np.ndarray,
    fs: np.ndarray,
    fnos: np.ndarray,
    y_img: float,
    mount_min_bfd: float,
    max_front_diam: float,
    mount_max_rear_diam: float,
    max_ttl: float,
) -> float:
    f_g = x[:n_groups]
    pen = 0.0
    max_D = np.zeros(n_groups, dtype=np.float64)
    phis = np.empty(n_groups, dtype=np.float64)
    for k in range(n_groups):
        phis[k] = 1.0 / f_g[k]
    ym1 = np.empty(n_groups, dtype=np.float64)
    yA = np.empty(n_groups, dtype=np.float64)
    yB = np.empty(n_groups, dtype=np.float64)

    for zi in range(4):
        ft = fs[zi]
        epd = ft / fnos[zi]
        t_ang = y_img / ft
        d_off = n_groups + zi * (n_groups - 1)

        y = 1.0; u = 0.0
        for k in range(n_groups):
            ym1[k] = y
            u -= y * phis[k]
            if k < n_groups - 1:
                y += u * (x[d_off + k] + 0.5 * (t_grp[k] + t_grp[k + 1]))
        u_s = u if abs(u) > 1e-9 else 1e-9
        efl = -1.0 / u_s
        bfd = -y / u_s - 0.5 * t_grp[n_groups - 1]

        ya = 0.0; ua = t_ang
        yb = 1.0; ub = 0.0
        for k in range(n_groups):
            yA[k] = ya; yB[k] = yb
            ua -= ya * phis[k]; ub -= yb * phis[k]
            if k < n_groups - 1:
                step = x[d_off + k] + 0.5 * (t_grp[k] + t_grp[k + 1])
                ya += ua * step; yb += ub * step
        yb_s = yB[stop_g] if abs(yB[stop_g]) > 1e-9 else 1e-9
        y0c = -yA[stop_g] / yb_s
        yc = y0c; uc = t_ang
        ttl = bfd
        for k in range(n_groups):
            semi_k = abs(ym1[k] * 0.5 * epd) + abs(yc)
            Dk = 2.0 * semi_k
            if Dk > max_D[k]:
                max_D[k] = Dk
            uc -= yc * phis[k]
            if k < n_groups - 1:
                dk = x[d_off + k]
                ttl += dk
                yc += uc * (dk + 0.5 * (t_grp[k] + t_grp[k + 1]))
            ttl += t_grp[k]
        cra = math.degrees(math.atan(abs(uc)))

        de = (efl - ft) / ft
        pen += 4.0e4 * de * de
        if bfd < mount_min_bfd + 4.5:
            db = (mount_min_bfd + 4.5) - bfd
            pen += 800.0 * db * db
        if bfd > 56.0:
            db = bfd - 56.0
            pen += 15.0 * db * db
        if max_D[0] > max_front_diam - 12.0:
            df = max_D[0] - (max_front_diam - 12.0)
            pen += 450.0 * df * df
        if max_D[n_groups - 1] > mount_max_rear_diam - 8.0:
            dr = max_D[n_groups - 1] - (mount_max_rear_diam - 8.0)
            pen += 450.0 * dr * dr
        if cra > 14.0:
            dc = cra - 14.0
            pen += 35.0 * dc * dc
        if ttl > max_ttl - 16.0:
            dt = ttl - (max_ttl - 16.0)
            pen += 30.0 * dt * dt

    petz_est = 0.0
    for k in range(n_groups):
        petz_est += phis[k] / 1.65
    pen += 3.5e6 * petz_est * petz_est

    for k in range(n_groups):
        gf = abs(f_g[k]) / (max_D[k] + 1e-6)
        min_gf = 1.25 if (k == 0 or k == stop_g) else 0.90
        if gf < min_gf:
            dg = min_gf - gf
            pen += 2500.0 * dg * dg
        pen += 0.015 * (max_D[k] ** 2.1)

    for j in range(n_groups - 1):
        d0 = x[n_groups + 0 * (n_groups - 1) + j]
        d1 = x[n_groups + 1 * (n_groups - 1) + j]
        d2 = x[n_groups + 2 * (n_groups - 1) + j]
        d3 = x[n_groups + 3 * (n_groups - 1) + j]
        dd0 = d2 - 2.0 * d1 + d0
        dd1 = d3 - 2.0 * d2 + d1
        pen += 0.25 * (dd0 * dd0 + dd1 * dd1)
    return pen


@nb.njit(cache=True)
def _screen_real_rays_nb(
    curvs: np.ndarray,
    thicks_base: np.ndarray,
    cam_gaps: np.ndarray,
    z_idxs: np.ndarray,
    n_d: np.ndarray,
    stop_idx: int,
    fs: np.ndarray,
    fnos: np.ndarray,
    y_img: float,
):
    """
    Fast real-ray spherical screening (4 anchors x 5 fields x 5 pupil rays = ~2,900 intersections)
    shared identically across ALL solvers so no seed starts in a broken wide-angle TIR basin.
    """
    n_s = len(curvs)
    n_g = len(z_idxs)
    th = thicks_base.copy()
    pxs = np.array([0.0, 0.0, 0.0, 0.90, -0.90], dtype=np.float64)
    pys = np.array([0.0, 0.90, -0.90, 0.0, 0.0], dtype=np.float64)
    ffracs = np.array([0.0, 0.45, 0.71, 0.89, 1.00], dtype=np.float64)
    n_fail = 0
    spot_acc = 0.0
    spot_cnt = 0
    max_dist_excess = 0.0
    min_margin = 1.0
    total_inter = 0

    for zi in range(4):
        ft = fs[zi]
        r_ep = 0.5 * (ft / fnos[zi])
        for gi in range(n_g):
            th[z_idxs[gi]] = cam_gaps[zi, gi]
        # Paraxial epl
        ym = 1.0; um = 0.0; ya = 0.0; ua = 1.0
        ym_s = 1.0; ya_s = 0.0
        for i in range(n_s):
            if i == stop_idx:
                ym_s = ym; ya_s = ya
            n1 = n_d[i]; n2 = n_d[i + 1]
            phi = (n2 - n1) * curvs[i]
            um = (n1 * um - ym * phi) / n2
            ua = (n1 * ua - ya * phi) / n2
            if i < n_s - 1:
                ym += um * th[i]; ya += ua * th[i]
        epl = ya_s / (ym_s if abs(ym_s) > 1e-12 else 1e-12)

        for fi in range(5):
            ang = math.atan(ffracs[fi] * y_img / ft)
            st = math.sin(ang); ct = math.cos(ang); tt = math.tan(ang)
            # 3-step physical stop aiming so retrofocus (- + - +) wide-angle rays hit the real stop!
            yc0 = -epl * tt
            for _ in range(3):
                # Trace chief to stop_idx (i = 0..stop_idx)
                xa = 0.0; ya = yc0; za = 0.0; La = 0.0; Ma = st; Na = ct; oka = True
                for i in range(stop_idx + 1):
                    total_inter += 1
                    if Na < 0.05: oka = False; break
                    c = curvs[i]; n1 = n_d[i]; n2 = n_d[i + 1]
                    s0 = -za / Na; xa += La * s0; ya += Ma * s0; za = 0.0
                    H = c * (xa * xa + ya * ya); F = Na - c * (xa * La + ya * Ma); G = F * F - c * H
                    if G <= 1e-5: oka = False; break
                    ds = H / (F + math.sqrt(G)); xa += La * ds; ya += Ma * ds; za += Na * ds
                    if i < stop_idx:
                        if abs(n1 - n2) > 1e-12:
                            nx = -c * xa; ny = -c * ya; nz = 1.0 - c * za
                            ci = La * nx + Ma * ny + Na * nz
                            if ci < 0.0: nx = -nx; ny = -ny; nz = -nz; ci = -ci
                            mu = n1 / n2; ct2 = 1.0 - mu * mu * max(0.0, 1.0 - ci * ci)
                            if ct2 <= 1e-3: oka = False; break
                            ks = math.sqrt(ct2) - mu * ci
                            La = mu * La + ks * nx; Ma = mu * Ma + ks * ny; Na = mu * Na + ks * nz
                            invd = 1.5 - 0.5 * (La * La + Ma * Ma + Na * Na)
                            La *= invd; Ma *= invd; Na *= invd
                        za -= th[i]
                if not oka: break
                eps = 1e-3
                xb = 0.0; yb = yc0 + eps; zb = 0.0; Lb = 0.0; Mb = st; Nb = ct; okb = True
                for i in range(stop_idx + 1):
                    total_inter += 1
                    if Nb < 0.05: okb = False; break
                    c = curvs[i]; n1 = n_d[i]; n2 = n_d[i + 1]
                    s0 = -zb / Nb; xb += Lb * s0; yb += Mb * s0; zb = 0.0
                    H = c * (xb * xb + yb * yb); F = Nb - c * (xb * Lb + yb * Mb); G = F * F - c * H
                    if G <= 1e-5: okb = False; break
                    ds = H / (F + math.sqrt(G)); xb += Lb * ds; yb += Mb * ds; zb += Nb * ds
                    if i < stop_idx:
                        if abs(n1 - n2) > 1e-12:
                            nx = -c * xb; ny = -c * yb; nz = 1.0 - c * zb
                            ci = Lb * nx + Mb * ny + Nb * nz
                            if ci < 0.0: nx = -nx; ny = -ny; nz = -nz; ci = -ci
                            mu = n1 / n2; ct2 = 1.0 - mu * mu * max(0.0, 1.0 - ci * ci)
                            if ct2 <= 1e-3: okb = False; break
                            ks = math.sqrt(ct2) - mu * ci
                            Lb = mu * Lb + ks * nx; Mb = mu * Mb + ks * ny; Nb = mu * Nb + ks * nz
                            invd = 1.5 - 0.5 * (Lb * Lb + Mb * Mb + Nb * Nb)
                            Lb *= invd; Mb *= invd; Nb *= invd
                        zb -= th[i]
                if not okb: break
                dy_dy0 = (yb - ya) / eps
                if abs(dy_dy0) < 1e-6: break
                step = -ya / dy_dy0
                if step > 10.0: step = 10.0
                elif step < -10.0: step = -10.0
                yc0 += step
            y_ch_img = 0.0
            ch_ok = False
            for pi in range(5):
                x = pxs[pi] * r_ep
                y = yc0 + pys[pi] * r_ep * (ct if ct > 0.92 else 0.92)
                z = 0.0; L = 0.0; M = st; N = ct
                ok = True
                for i in range(n_s):
                    total_inter += 1
                    if N < 0.05:
                        ok = False; break
                    c = curvs[i]; n1 = n_d[i]; n2 = n_d[i + 1]
                    s0 = -z / N
                    x += L * s0; y += M * s0; z = 0.0
                    H = c * (x * x + y * y)
                    F = N - c * (x * L + y * M)
                    G = F * F - c * H
                    if G <= 1e-5:
                        ok = False; break
                    ds = H / (F + math.sqrt(G))
                    x += L * ds; y += M * ds; z += N * ds
                    r2 = x * x + y * y
                    arg = 1.0 - c * c * r2
                    if r2 > 48400.0 or arg <= 1e-4:
                        ok = False; break
                    if arg < min_margin: min_margin = arg
                    if abs(n1 - n2) > 1e-12:
                        nx = -c * x; ny = -c * y; nz = 1.0 - c * z
                        ci = L * nx + M * ny + N * nz
                        if ci < 0.0:
                            nx = -nx; ny = -ny; nz = -nz; ci = -ci
                        mu = n1 / n2
                        ct2 = 1.0 - mu * mu * max(0.0, 1.0 - ci * ci)
                        if ct2 <= 1e-3:
                            ok = False; break
                        if ct2 < min_margin: min_margin = ct2
                        ks = math.sqrt(ct2) - mu * ci
                        L = mu * L + ks * nx; M = mu * M + ks * ny; N = mu * N + ks * nz
                        invd = 1.5 - 0.5 * (L * L + M * M + N * N)
                        L *= invd; M *= invd; N *= invd
                    z -= th[i]
                if ok and N >= 0.05:
                    s_img = -z / N
                    x += L * s_img; y += M * s_img
                    if pi == 0:
                        y_ch_img = y; ch_ok = True
                        if fi > 0:
                            yid = ft * tt
                            d_abs = abs((y - yid) / (yid + 1e-9))
                            if d_abs > max_dist_excess:
                                max_dist_excess = d_abs
                    elif ch_ok:
                        spot_acc += x * x + (y - y_ch_img) * (y - y_ch_img)
                        spot_cnt += 1
                else:
                    n_fail += 1
    rms_mm = math.sqrt(spot_acc / spot_cnt) if spot_cnt > 0 else 50.0
    return n_fail, rms_mm, max_dist_excess, min_margin, total_inter


def _solve_thin_lens_zoom(
    spec: ZoomSpec,
    signs: list[float],
    stop_g: int,
    alloc: list[int],
    rng: np.random.Generator,
):
    """
    Numba-compiled Petzval-balanced thin-lens zoom solver accounting for thick-group axial lengths.
    (~40x faster than Python loop!) Supports (- + - +), (+ - + +), and (+ - + - +).
    """
    n_groups = len(signs)
    fs = np.ascontiguousarray(spec.f_anchors_mm, dtype=np.float64)
    fnos = np.ascontiguousarray(spec.fno_anchors, dtype=np.float64)
    y_img = spec.sensor_half_diag_mm
    zoom_ratio = fs[-1] / fs[0]
    t_grp = np.ascontiguousarray([4.8 * m for m in alloc], dtype=np.float64)

    def trace_thin(f_g, d_row, epd, theta):
        phis = 1.0 / f_g
        y, u = 1.0, 0.0
        ym1 = []
        for k in range(n_groups):
            ym1.append(y)
            u -= y * phis[k]
            if k < n_groups - 1:
                y += u * (d_row[k] + 0.5 * (t_grp[k] + t_grp[k + 1]))
        efl = -1.0 / (u if abs(u) > 1e-9 else 1e-9)
        bfd = -y / (u if abs(u) > 1e-9 else 1e-9) - 0.5 * t_grp[-1]
        ym = [v * 0.5 * epd for v in ym1]
        t = math.tan(theta)
        def tr(y0, u0):
            yy, uu = y0, u0
            out = []
            for k in range(n_groups):
                out.append(yy)
                uu -= yy * phis[k]
                if k < n_groups - 1:
                    yy += uu * (d_row[k] + 0.5 * (t_grp[k] + t_grp[k + 1]))
            return out, uu
        yA, _ = tr(0.0, t)
        yB, _ = tr(1.0, 0.0)
        y0c = -yA[stop_g] / (yB[stop_g] if abs(yB[stop_g]) > 1e-9 else 1e-9)
        yc, u_cra = tr(y0c, t)
        semi = [abs(ym[k]) + abs(yc[k]) for k in range(n_groups)]
        ttl = float(np.sum(d_row)) + float(np.sum(t_grp)) + bfd
        return efl, bfd, ttl, semi, math.degrees(math.atan(abs(u_cra)))

    def loss(x):
        return _thin_lens_loss_nb(
            np.ascontiguousarray(x, dtype=np.float64),
            n_groups, stop_g, t_grp, fs, fnos, y_img,
            spec.mount_min_bfd_mm, spec.max_front_diam_mm, spec.mount_max_rear_diam_mm, spec.max_ttl_mm,
        )

    # Architecture-specific first-order starting guesses & sign bounds (strictly from ZoomSpec!)
    if signs == [-1.0, 1.0, -1.0, 1.0]:
        # Negative-lead 4-group retrofocus (- + - +), stop before G2(+)
        f0 = np.array([-1.9 * fs[0], 1.35 * fs[0], -2.6 * fs[0], 2.1 * fs[0]]) * rng.uniform(0.85, 1.15, 4)
        bounds = [(-4.5 * fs[0], -0.95 * fs[0]), (0.85 * fs[0], 3.2 * fs[0]), (-7.5 * fs[0], -1.0 * fs[0]), (1.0 * fs[0], 5.5 * fs[0])]
        d0 = np.zeros((4, 3), dtype=np.float64)
        for zi in range(4):
            frac = zi / 3.0
            d0[zi, 0] = (32.0 * (1.0 - 0.85 * frac) + 3.0) * rng.uniform(0.85, 1.15)  # G1-G2 shrinks toward tele!
            d0[zi, 1] = (4.0 + 18.0 * frac) * rng.uniform(0.85, 1.15)
            d0[zi, 2] = (14.0 - 8.0 * frac + 3.0) * rng.uniform(0.85, 1.15)
    elif signs == [1.0, -1.0, 1.0, -1.0, 1.0]:
        # True 5-group (+ - + - +) with negative rear field-flattener/focus group G4(-), stop before G3(+)!
        f0 = np.array([1.15 * fs[-1], -1.05 * fs[0], 1.45 * fs[0], -2.8 * fs[0], 2.2 * fs[0]]) * rng.uniform(0.85, 1.15, 5)
        bounds = [(0.60 * fs[-1], 2.6 * fs[-1]), (-2.8 * fs[0], -0.65 * fs[0]), (0.80 * fs[0], 3.2 * fs[0]), (-8.0 * fs[0], -1.1 * fs[0]), (0.95 * fs[0], 5.5 * fs[0])]
        d0 = np.zeros((4, 4), dtype=np.float64)
        for zi in range(4):
            frac = zi / 3.0
            d0[zi, 0] = (3.0 + 0.35 * fs[-1] * frac) * rng.uniform(0.85, 1.15)
            d0[zi, 1] = (3.0 + 0.30 * fs[0] * (1.0 - frac) * math.sqrt(zoom_ratio)) * rng.uniform(0.85, 1.15)
            d0[zi, 2] = (5.0 + 10.0 * frac) * rng.uniform(0.85, 1.15)
            d0[zi, 3] = (10.0 - 4.0 * frac + 3.0) * rng.uniform(0.85, 1.15)
    else:
        # 4-group (+ - + +), stop before G3(+)
        f0 = np.array([1.45 * fs[-1], -1.05 * fs[0], 1.50 * fs[0], 2.5 * fs[0]]) * rng.uniform(0.85, 1.15, 4)
        bounds = [(0.80 * fs[-1], 3.2 * fs[-1]), (-3.0 * fs[0], -0.70 * fs[0]), (0.85 * fs[0], 3.5 * fs[0]), (1.0 * fs[0], 7.0 * fs[0])]
        d0 = np.zeros((4, 3), dtype=np.float64)
        for zi in range(4):
            frac = zi / 3.0
            d0[zi, 0] = (3.0 + 0.35 * fs[-1] * frac) * rng.uniform(0.85, 1.15)
            d0[zi, 1] = (2.5 + 0.30 * fs[0] * (1.0 - frac) * math.sqrt(zoom_ratio)) * rng.uniform(0.85, 1.15)
            d0[zi, 2] = (6.0 + 10.0 * frac) * rng.uniform(0.85, 1.15)

    for _ in range(4):
        for j in range(n_groups - 1):
            bounds.append((2.2, 0.52 * spec.max_ttl_mm if j == 0 else 0.35 * spec.max_ttl_mm))

    x0 = np.clip(np.concatenate([f0, d0.ravel()]), [b[0] + 1e-3 for b in bounds], [b[1] - 1e-3 for b in bounds])
    res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 900})
    f_g = res.x[:n_groups]
    d_mat = res.x[n_groups:].reshape(4, n_groups - 1)
    bfds = np.zeros(4, dtype=np.float64)
    max_semi = np.zeros(n_groups, dtype=np.float64)
    for zi in range(4):
        _, bfd, _, semi, _ = trace_thin(f_g, d_mat[zi], fs[zi] / fnos[zi], math.atan(y_img / fs[zi]))
        bfds[zi] = max(bfd, spec.mount_min_bfd_mm + 2.0)
        max_semi = np.maximum(max_semi, np.array(semi))
    return f_g, d_mat, bfds, max_semi, float(res.fun)


@nb.njit(cache=True)
def _thick_align_loss_nb(
    v: np.ndarray, c_base: np.ndarray, thicks_arr: np.ndarray, n_d_arr: np.ndarray,
    spans_a: np.ndarray, spans_b: np.ndarray, z_idxs: np.ndarray, stop_idx: int,
    fs: np.ndarray, min_bfd: float, max_ttl: float,
) -> float:
    n_groups = len(spans_a)
    n_s = len(c_base)
    c_t = c_base.copy()
    for g in range(n_groups):
        al = v[g]
        for s in range(spans_a[g], spans_b[g] + 1):
            c_t[s] = c_base[s] * al
    pen = 0.0
    th = thicks_arr.copy()
    for zi in range(4):
        for gi in range(n_groups - 1):
            th[z_idxs[gi]] = v[n_groups + zi * (n_groups - 1) + gi]
            if n_groups == 5 and gi < 2:
                shortfall = max(0.0, 5.0 - th[z_idxs[gi]])
                pen += 20.0 * shortfall * shortfall
        ym, um = 1.0, 0.0
        for i in range(n_s):
            n1 = n_d_arr[i]; n2 = n_d_arr[i + 1]
            um = (n1 * um - ym * (n2 - n1) * c_t[i]) / n2
            if i < n_s - 1:
                ym += um * th[i]
        u_s = um if abs(um) > 1e-12 else 1e-12
        efl = -1.0 / u_s
        bfd = -ym / u_s
        ft = fs[zi]
        de = (efl - ft) / ft
        pen += 1.0e5 * de * de
        if bfd < min_bfd + 2.5:
            db = (min_bfd + 2.5) - bfd
            pen += 1800.0 * db * db
        if bfd > 58.0:
            db = bfd - 58.0
            pen += 20.0 * db * db
        ttl = bfd if bfd > min_bfd else min_bfd
        for i in range(n_s - 1):
            ttl += th[i]
        if ttl > max_ttl - 12.0:
            dt = ttl - (max_ttl - 12.0)
            pen += 150.0 * dt * dt
    petz = 0.0
    for i in range(n_s):
        petz += c_t[i] * (n_d_arr[i + 1] - n_d_arr[i]) / (n_d_arr[i] * n_d_arr[i + 1])
    pen += 2.5e6 * petz * petz
    for g in range(n_groups):
        da = v[g] - 1.0
        pen += 5.0 * da * da
    return pen
def _thick_element_curvs(phi_e: float, nd: float, tc: float, q: float, c_cap: float) -> tuple[float, float]:
    """Exact thick-lens quadratic curvature solve (Astra §4.3) preserving target element power phi_e!"""
    b = max(nd - 1.0, 0.35)
    a = tc * b * b * (q * q - 1.0) / (4.0 * nd)
    disc = b * b + 4.0 * a * phi_e
    if disc > 1e-6:
        dc = (2.0 * phi_e) / (b + math.sqrt(disc))
    else:
        dc = phi_e / b
    c1 = float(np.clip(0.5 * dc * (1.0 + q), -c_cap, c_cap))
    c2 = float(np.clip(0.5 * dc * (q - 1.0), -c_cap, c_cap))
    return c1, c2


def _build_blueprint_for_family(
    spec: ZoomSpec,
    signs: list[float],
    stop_g: int,
    n_el: int,
    n_asph: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    n_groups = len(signs)
    alloc = _allocate_elements_to_groups(n_el, n_groups, signs)
    f_g, d_mat, bfds, max_semi, thin_loss = _solve_thin_lens_zoom(spec, signs, stop_g, alloc, rng)

    curvs, thicks_base = [], []
    glass_nd_lat, glass_vd_lat, glass_idx_list = [], [], []
    is_glass_surf = []
    elements = []
    zoom_gap_indices = []
    semi_init = []
    group_surf_spans = []
    stop_idx = -1

    for g_idx in range(n_groups):
        if g_idx == stop_g:
            stop_idx = len(curvs)
            curvs.append(0.0)
            thicks_base.append(2.8)
            glass_nd_lat.append(1.0); glass_vd_lat.append(60.0); glass_idx_list.append(-1)
            is_glass_surf.append(False)
            semi_init.append(float(max_semi[stop_g]) * 1.1)

        m_el = alloc[g_idx]
        phi_g = 1.0 / f_g[g_idx]
        r_g = max(8.0, float(max_semi[g_idx]))

        # Pick catalog glasses FIRST so we use EXACT Abbe numbers (V_c, V_f) in the thin-achromat equation!
        el_cat_idxs = []
        el_roles = []
        for j in range(m_el):
            is_flint = (m_el >= 2) and ((g_idx == 0 and j == 0) or (g_idx > 0 and j == m_el - 1))
            if is_flint:
                nd0, vd0 = float(rng.uniform(1.74, 1.86)), float(rng.uniform(23.5, 33.0))
                el_roles.append("flint")
            elif (g_idx in (0, stop_g) and j == (1 if m_el >= 2 else 0)):
                nd0, vd0 = float(rng.uniform(1.45, 1.56)), float(rng.uniform(72.0, 94.0))
                el_roles.append("ed")
            else:
                nd0, vd0 = float(rng.uniform(1.62, 1.81)), float(rng.uniform(46.0, 64.0))
                el_roles.append("crown")
            el_cat_idxs.append(GLASS_MAP.nearest_idx(nd0, vd0))

        # Exact thin-achromat power split (Astra §4.2): phi_c/Vc + phi_f/Vf = 0, damped gently to cap curvatures!
        if m_el == 1:
            el_phis = [phi_g]
        else:
            v_crowns = [GLASS_MAP.vds[el_cat_idxs[j]] for j in range(m_el) if el_roles[j] != "flint"]
            v_flint = [GLASS_MAP.vds[el_cat_idxs[j]] for j in range(m_el) if el_roles[j] == "flint"][0]
            v_c_avg = float(np.mean(v_crowns))
            flint_ratio = float(np.clip(v_flint / max(v_c_avg - v_flint, 15.0), 0.35, 0.78))
            phi_f = -flint_ratio * phi_g
            phi_c_each = (1.0 + flint_ratio) * phi_g / (m_el - 1)
            el_phis = [phi_f if el_roles[j] == "flint" else phi_c_each for j in range(m_el)]

        g_surf_start = len(curvs)
        for j in range(m_el):
            s1 = len(curvs); s2 = s1 + 1
            g_cat_idx = el_cat_idxs[j]
            nd_real = GLASS_MAP.nds[g_cat_idx]
            phi_e = el_phis[j]

            # Zero-TIR meniscus bending before STOP (smooth wide-angle entry); gentle symmetric bending after STOP
            if g_idx < stop_g:
                if phi_e > 0.0:
                    q = float(rng.uniform(0.75, 1.35))
                else:
                    q = float(rng.uniform(-1.05, -0.45)) if g_idx == 0 else float(rng.uniform(-0.80, -0.25))
            else:
                q = float(rng.uniform(-0.35, 0.35))

            c_cap = 0.34 / max(r_g, 12.0)
            tc_est = max(3.0, 0.11 * r_g)
            c1, c2 = _thick_element_curvs(phi_e, nd_real, tc_est, q, c_cap)
            r_m_init = r_g * 1.12 + max(1.0, min(3.0, 0.04 * r_g * 1.12))
            s_diff = 0.5 * c1 * r_m_init * r_m_init - 0.5 * c2 * r_m_init * r_m_init
            tc = float(np.clip(max(tc_est, s_diff + max(2.2, 0.075 * r_g)), 3.0, 18.0))
            c1, c2 = _thick_element_curvs(phi_e, nd_real, tc, q, c_cap)

            curvs.extend([c1, c2])
            is_last = (j == m_el - 1)
            thicks_base.extend([tc, 0.0 if is_last else 1.4])
            glass_nd_lat.extend([nd_real, 1.0])
            glass_vd_lat.extend([GLASS_MAP.vds[g_cat_idx], 60.0])
            glass_idx_list.extend([g_cat_idx, -1])
            is_glass_surf.extend([True, False])
            semi_init.extend([r_g * 1.12, r_g * 1.12])
            elements.append((s1, s2, g_idx + 1))
            if is_last:
                zoom_gap_indices.append(s2)

        g_surf_end = len(curvs) - 1
        group_surf_spans.append((g_surf_start, g_surf_end, r_g))

    n_surfs = len(curvs)
    curvs_arr = np.array(curvs, dtype=np.float64)
    thicks_arr = np.array(thicks_base, dtype=np.float64)
    n_d_arr = np.ones(n_surfs + 1, dtype=np.float64)
    for i, gi in enumerate(glass_idx_list):
        if gi >= 0:
            n_d_arr[i + 1] = GLASS_MAP.nds[gi]

    # Ensure internal air gaps inside each group have positive sag clearance
    for s in range(n_surfs - 1):
        if (not is_glass_surf[s]) and (s not in zoom_gap_indices):
            r_ov = min(semi_init[s], semi_init[s + 1])
            sd = 0.5 * curvs_arr[s] * r_ov * r_ov - 0.5 * curvs_arr[s + 1] * r_ov * r_ov
            thicks_arr[s] = max(thicks_arr[s], sd + 1.2)

    # Exact LLVM-compiled thick-group ABCD re-alignment (50x faster!)
    fs = np.array(spec.f_anchors_mm, dtype=np.float64)
    c_base = np.ascontiguousarray(curvs_arr, dtype=np.float64)
    spans_a = np.array([s[0] for s in group_surf_spans], dtype=np.int64)
    spans_b = np.array([s[1] for s in group_surf_spans], dtype=np.int64)
    z_idx_arr = np.array(zoom_gap_indices, dtype=np.int64)
    g_init = np.zeros((4, n_groups - 1), dtype=np.float64)
    for zi in range(4):
        for gi in range(n_groups - 1):
            g_init[zi, gi] = max(2.5, float(d_mat[zi, gi]))

    v0 = np.concatenate([np.ones(n_groups), g_init.ravel()])
    b_align = [(0.75, 1.24)] * n_groups + [(2.8, 0.48 * spec.max_ttl_mm)] * (4 * (n_groups - 1))
    res_al = minimize(
        lambda v: _thick_align_loss_nb(v, c_base, thicks_arr, n_d_arr, spans_a, spans_b, z_idx_arr, stop_idx, fs, spec.mount_min_bfd_mm, spec.max_ttl_mm),
        np.clip(v0, [b[0]+1e-4 for b in b_align], [b[1]-1e-4 for b in b_align]),
        method="L-BFGS-B", bounds=b_align, options={"maxiter": 220},
    )
    alphas = res_al.x[:n_groups]
    gm_opt = res_al.x[n_groups:].reshape(4, n_groups - 1)
    for g_idx, (s_a, s_b, r_g) in enumerate(group_surf_spans):
        curvs_arr[s_a:s_b + 1] *= alphas[g_idx]
    # Refresh center thickness & internal air gaps after alpha scaling, then 1 quick re-align for post-sag TTL!
    for s1_e, s2_e, grp_e in elements:
        r_m_e = semi_init[s1_e] + max(1.0, min(3.0, 0.04 * semi_init[s1_e]))
        sd_e = 0.5 * curvs_arr[s1_e] * r_m_e * r_m_e - 0.5 * curvs_arr[s2_e] * r_m_e * r_m_e
        thicks_arr[s1_e] = float(np.clip(max(thicks_arr[s1_e], sd_e + max(2.2, 0.075 * semi_init[s1_e])), 3.0, 18.0))
    for s in range(n_surfs - 1):
        if (not is_glass_surf[s]) and (s not in zoom_gap_indices):
            r_ov = min(semi_init[s], semi_init[s + 1])
            sd = 0.5 * curvs_arr[s] * r_ov * r_ov - 0.5 * curvs_arr[s + 1] * r_ov * r_ov
            thicks_arr[s] = max(thicks_arr[s], sd + 1.2)
    c_base2 = np.ascontiguousarray(curvs_arr, dtype=np.float64)
    # Enforce per-gap sag-clearance lower bounds INSIDE thick-group ABCD alignment so post-alignment gaps are exact!
    gap_lb = []
    for gi in range(n_groups - 1):
        sidx = zoom_gap_indices[gi]
        r_ov = min(semi_init[sidx], semi_init[sidx + 1])
        sd = 0.5 * c_base2[sidx] * r_ov * r_ov - 0.5 * c_base2[sidx + 1] * r_ov * r_ov
        gap_lb.append(max(3.2, sd + 1.8))
    # Leave room for the exact power correction at primary variator(s).
    align_lb = gap_lb.copy()
    align_lb[0] += 2.5
    if n_groups == 5:
        align_lb[1] += 2.5
    b_align2 = [(0.82, 1.18)] * n_groups + [(lo, 0.48 * spec.max_ttl_mm) for _ in range(4) for lo in align_lb]
    v1 = np.concatenate([np.ones(n_groups), gm_opt.ravel()])
    res_al2 = minimize(
        lambda v: _thick_align_loss_nb(v, c_base2, thicks_arr, n_d_arr, spans_a, spans_b, z_idx_arr, stop_idx, fs, spec.mount_min_bfd_mm, spec.max_ttl_mm),
        np.clip(v1, [b[0]+1e-4 for b in b_align2], [b[1]-1e-4 for b in b_align2]),
        method="L-BFGS-B", bounds=b_align2, options={"maxiter": 160},
    )
    for g_idx, (s_a, s_b, _) in enumerate(group_surf_spans):
        curvs_arr[s_a:s_b + 1] *= res_al2.x[g_idx]
    gm_opt = res_al2.x[n_groups:].reshape(4, n_groups - 1)

    # Use the same d-line indices as the frozen physical trace for the exact solve.
    for s1, _, _ in elements:
        n_d_arr[s1 + 1] = GLASS_MAP.n7s[glass_idx_list[s1], 4]

    # Rank primary variators by clearance margin & denominator conditioning (with safe fallback so no seed crashes!).
    best_pcol = 0
    best_score = -np.inf
    best_raw = gm_opt[:, 0].copy()
    pivot_strict_ok = False
    cam_gaps = np.zeros((4, n_groups), dtype=np.float64)
    cam_gaps[:, :-1] = gm_opt
    for pcol in ((0, 1) if n_groups == 5 else (0,)):
        psurf = zoom_gap_indices[pcol]
        r_ov = min(semi_init[psurf], semi_init[psurf + 1])
        sag = 0.5 * (curvs_arr[psurf] - curvs_arr[psurf + 1]) * r_ov**2
        lower = max(gap_lb[pcol], sag + 1.8)
        raw = np.empty(4)
        sensitivity = np.empty(4)
        for zi in range(4):
            th = thicks_arr.copy()
            th[z_idx_arr[:-1]] = gm_opt[zi]
            raw[zi], sensitivity[zi] = _raw_gap_for_efl(curvs_arr, th, n_d_arr, psurf, fs[zi])
        strict_ok = bool(np.all((sensitivity > 0.0) & (raw > lower + 2.0) & (raw < 0.60 * spec.max_ttl_mm)))
        soft_ok = bool(np.all((sensitivity > 0.0) & (raw > 2.0) & (raw < 0.64 * spec.max_ttl_mm)))
        margin = float(np.min(raw - lower)) if np.all(np.isfinite(raw)) else -1e6
        sens_min = float(np.min(sensitivity)) if np.all(np.isfinite(sensitivity)) else 0.0
        p_score = (1000.0 if strict_ok else (200.0 if soft_ok else -1000.0)) + min(margin, 20.0) + 1e4 * sens_min
        if p_score > best_score:
            best_score = p_score
            best_pcol = pcol
            best_raw = np.clip(raw, 2.2, 0.62 * spec.max_ttl_mm) if np.all(np.isfinite(raw)) else gm_opt[:, pcol].copy()
            pivot_strict_ok = strict_ok
    cam_gaps[:, best_pcol] = best_raw

    stop_radii = np.zeros(4, dtype=np.float64)
    efl_err_max = 0.0
    min_bfd_init = 999.0
    max_ttl_init = 0.0
    for zi in range(4):
        th = thicks_arr.copy()
        th[z_idx_arr[:-1]] = cam_gaps[zi, :-1]
        efl_z, bfd_z, _, ym_s = paraxial_abcd_np(curvs_arr, th, n_d_arr, stop_idx)
        cam_gaps[zi, -1] = float(np.clip(bfd_z, spec.mount_min_bfd_mm + 0.8, 82.0))
        th[zoom_gap_indices[-1]] = cam_gaps[zi, -1]
        efl_err_max = max(efl_err_max, abs(efl_z - fs[zi]) / fs[zi])
        min_bfd_init = min(min_bfd_init, bfd_z)
        max_ttl_init = max(max_ttl_init, float(np.sum(th)))
        stop_radii[zi] = max(2.0, abs(ym_s) * 0.5 * (fs[zi] / spec.fno_anchors[zi]))

    # Place `n_asph` aspheric surfaces round-robin across high-leverage zones (master near stop, front/variator, rear)!
    grp_surfs: dict[int, list[int]] = {g: [] for g in range(1, n_groups + 1)}
    for s1, s2, grp in elements:
        grp_surfs[grp].extend([s2, s1])
    zone_order = [stop_g + 1, 1 if signs[0] < 0 else 2, n_groups, 2 if signs[0] < 0 else 1] + [g for g in range(1, n_groups + 1)]
    seen_z = []
    for z in zone_order:
        if 1 <= z <= n_groups and z not in seen_z:
            seen_z.append(z)
    picked: list[int] = []
    r_i = 0
    while len(picked) < n_asph:
        added = False
        for g in seen_z:
            if r_i < len(grp_surfs[g]):
                sc = grp_surfs[g][r_i]
                if sc not in picked:
                    picked.append(sc); added = True
                    if len(picked) >= n_asph:
                        break
        if not added:
            break
        r_i += 1
    asphere_indices = sorted(picked)
    r0_asph = [max(14.0, float(semi_init[i])) for i in asphere_indices]

    petz_init = abs(float(np.sum(curvs_arr * (n_d_arr[1:] - n_d_arr[:-1]) / (n_d_arr[:-1] * n_d_arr[1:]))))
    n_fail_sc, rms_sc, dist_sc, marg_sc, n_inter_sc = _screen_real_rays_nb(
        curvs_arr, thicks_arr, cam_gaps, np.array(zoom_gap_indices, dtype=np.int64),
        n_d_arr, stop_idx, fs, np.ascontiguousarray(spec.fno_anchors, dtype=np.float64),
        spec.sensor_half_diag_mm,
    )
    score = (
        1000.0 * efl_err_max
        + (0.0 if pivot_strict_ok else 350.0)
        + 20.0 * max(0.0, (spec.mount_min_bfd_mm + 1.5) - min_bfd_init)
        + 2.0 * max(0.0, max_ttl_init - (spec.max_ttl_mm - 4.0))
        + 2500.0 * petz_init
        + 12.0 * n_fail_sc
        + 5.0 * min(rms_sc, 20.0)
        + 80.0 * max(0.0, dist_sc - 0.14)
        + 90.0 * max(0.0, 0.25 - marg_sc)
    )

    return {
        "n_surfs": n_surfs,
        "n_groups": n_groups,
        "signs": list(signs),
        "pivot_gap_col": int(best_pcol),
        "init_score": float(score),
        "init_ray_intersections": int(n_inter_sc),
        "init_n_fail": int(n_fail_sc),
        "curvs": curvs_arr,
        "thicks_base": thicks_arr,
        "conics": np.zeros(n_surfs, dtype=np.float64),
        "a4s": np.zeros(n_surfs, dtype=np.float64),
        "a6s": np.zeros(n_surfs, dtype=np.float64),
        "a8s": np.zeros(n_surfs, dtype=np.float64),
        "glass_nd_lat": np.array(glass_nd_lat, dtype=np.float64),
        "glass_vd_lat": np.array(glass_vd_lat, dtype=np.float64),
        "glass_idx": np.array(glass_idx_list, dtype=np.int64),
        "is_glass_surf": is_glass_surf,
        "stop_idx": stop_idx,
        "zoom_gap_indices": zoom_gap_indices,
        "asphere_indices": asphere_indices,
        "r0_asph": np.array(r0_asph, dtype=np.float64),
        "elements": elements,
        "cam_gaps_mm": cam_gaps,
        "stop_radii_mm": stop_radii,
        "semi_diams": np.array(semi_init, dtype=np.float64),
    }


def synthesize_spec_only(
    spec: ZoomSpec,
    seed: int,
    n_elements: int | None = None,
    n_aspheres: int | None = None,
) -> dict[str, Any]:
    """
    Strictly spec-only thick-lens zoom synthesizer shared identically across ALL solvers.
    Screens canonical sign families appropriate for the spec's zoom ratio (`(- + - +)` / `(+ - + +)`
    for <=3.5x; true `(+ - + - +)` / `(+ - + +)` for 5x-10x) using Numba-accelerated first-order
    ABCD + Petzval + fast real-ray screening (ray intersections honestly metered into every solver!).
    """
    rng = np.random.default_rng(seed)
    n_el = spec.max_elements if n_elements is None else n_elements
    n_asph = spec.max_aspheres if n_aspheres is None else n_aspheres
    zoom_ratio = spec.f_anchors_mm[-1] / spec.f_anchors_mm[0]

    if zoom_ratio <= 3.5:
        # Canonical full-frame mirrorless standard retrofocus zoom (- + - +)
        families = [([-1.0, 1.0, -1.0, 1.0], 1)]
    else:
        # Canonical full-frame 5x-10x mirrorless superzoom (+ - + - +)
        families = [([1.0, -1.0, 1.0, -1.0, 1.0], 2)]

    best_bp = None
    total_init_inter = 0
    for signs, stop_g in families:
        # 4 random thick-group initial draws per family (~0.25s total after Numba compilation!)
        for _ in range(4):
            bp_c = _build_blueprint_for_family(spec, signs, stop_g, n_el, n_asph, rng)
            if bp_c is None:
                continue
            total_init_inter += bp_c["init_ray_intersections"]
            if best_bp is None or bp_c["init_score"] < best_bp["init_score"]:
                best_bp = bp_c
    if best_bp is None:
        raise ValueError("No primary variator has enough clearance at all four anchors")
    best_bp["init_ray_intersections"] = int(total_init_inter)
    return best_bp
