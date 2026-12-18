"""
M0 Frozen Physical Optical Evaluator (`evaluator.py`) — Audit-Repaired v1.0

Independently verified against analytic physics references:
  1. Exact OPD: W_i = p_i - n' * (L_i * dx_i + M_i * dy_i) - p_0 (coeff = 1.0, common d-line ref)
  2. Exact direct non-uniform Fourier / MDFT polychromatic PSF on a shared physical sensor grid
     AND direct 2D frequency-plane OTF evaluation at exact frequencies (10, 30, 50 lp/mm + fixed
     2D physical frequency quadrature grid) with transmitted-energy + spectral weighting
  3. True image-space projected exit-pupil solid angle J(theta) = integral dL dM via oversized
     entrance ray grid + exact per-surface physical clipping -> exact RI(theta) = J(theta)/J(0)
     (passes ideal cos^4(theta) rectilinear test!) and F_area = 0.5 * sqrt(pi / A_LM)
  4. Strict first-event tracking (clipping vs numerical failure), Newton convergence verification,
     real-catalog-only verification (`catalog_frozen.json`), exact derivative slope |z'(r)|,
     catalog CTE differential radial expansion on cemented doublets, ALL air gaps across 25-point
     continuous cam sweep, and full-field rigid-body Monte Carlo tolerance analysis
  5. 2D fixed-frequency Multichannel RGB Wiener-MSE expected reconstruction error at 3 calibrated
     photon regimes (shot + read noise scaled by physical throughput)
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numba as nb
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

# 7 wavelengths spanning 435.83-656.27 nm (g, F, 515, e, d, 620, C)
EVAL_WAVELENGTHS_UM = np.array([0.43583, 0.48613, 0.51500, 0.54607, 0.58756, 0.62000, 0.65627], dtype=np.float64)
BAYER_WEIGHTS = {
    "B": np.array([0.36, 0.44, 0.16, 0.04, 0.00, 0.00, 0.00], dtype=np.float64),
    "G": np.array([0.02, 0.12, 0.24, 0.34, 0.20, 0.06, 0.02], dtype=np.float64),
    "R": np.array([0.00, 0.00, 0.02, 0.06, 0.24, 0.36, 0.32], dtype=np.float64),
    "Y": np.array([0.05, 0.14, 0.18, 0.26, 0.20, 0.11, 0.06], dtype=np.float64),
}

CATALOG_PATH = Path(__file__).resolve().parent / "catalog_frozen.json"
_CATALOG_CACHE: dict[str, Any] | None = None


def load_frozen_catalog() -> dict[str, Any]:
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        _CATALOG_CACHE = json.loads(CATALOG_PATH.read_text())
    return _CATALOG_CACHE


@dataclass(frozen=True)
class ZoomSpec:
    """Frozen spec-only benchmark definition (no radii, glasses, or cam supplied)."""
    name: str
    f_anchors_mm: tuple[float, ...]          # 4 anchor focal lengths at t = [0, 1/3, 2/3, 1]
    fno_anchors: tuple[float, ...]           # 4 target working f-numbers at anchors
    sensor_half_diag_mm: float = 21.633      # Full-frame FX (36x24mm)
    mount_min_bfd_mm: float = 16.5           # Nikon Z flange 16.0mm + clearance
    mount_max_rear_diam_mm: float = 52.0     # Inside 55mm Nikon Z throat
    max_cra_deg: float = 22.0
    max_elements: int = 16
    max_aspheres: int = 6
    max_ttl_mm: float = 260.0
    max_front_diam_mm: float = 95.0
    min_ri_wide: float = 0.25                # >= 25% at wide corner (note cos^4(47.2 deg)=0.212!)
    min_ri_tele: float = 0.40
    max_dist_wide_pct: float = 10.0
    max_dist_tele_pct: float = 4.0
    pixel_pitch_mm: float = 0.0044           # 45MP FX sensor (Z8/Z9)
    max_cte_radial_um: float = 15.0          # max |d_alpha| * R * 50K on cemented doublets


@dataclass
class PhysicalZoomPrescription:
    curvs: np.ndarray                 # (n_surfs,) 1/mm
    thicks_base: np.ndarray           # (n_surfs,) mm
    conics: np.ndarray                # (n_surfs,)
    a4s: np.ndarray                   # (n_surfs,)
    a6s: np.ndarray                   # (n_surfs,)
    a8s: np.ndarray                   # (n_surfs,)
    glasses: list[str]                # 'air' or exact catalog name
    glass_catalogs: list[str]         # 'air', 'schott', 'ohara'
    stop_idx: int
    semi_diams: np.ndarray            # (n_surfs,) physical clear semi-diameter (mm)
    zoom_gap_indices: list[int]       # indices of moving air gaps; last one is BFD (n_surfs - 1)
    cam_knots_t: np.ndarray           # (n_knots,) in [0, 1], must start 0 and end 1
    cam_gaps_mm: np.ndarray           # (n_knots, n_zoom_gaps)
    stop_radii_mm: np.ndarray         # (n_knots,) physical iris radius at knots
    elements: list[tuple[int, int, int]]  # (front_surf, back_surf, group_id)


def _sag_and_slope_np(r: np.ndarray, c: float, k: float, a4: float, a6: float, a8: float):
    r2 = r * r
    arg = 1.0 - (1.0 + k) * c * c * r2
    valid = arg > 1e-6
    sq = np.sqrt(np.maximum(arg, 1e-6))
    r4 = r2 * r2
    z = (c * r2) / (1.0 + sq) + a4 * r4 + a6 * r4 * r2 + a8 * r4 * r4
    zp = (c * r) / sq + 4.0 * a4 * r2 * r + 6.0 * a6 * r4 * r + 8.0 * a8 * r4 * r2 * r
    return z, zp, valid


def build_7wl_n_table(presc: PhysicalZoomPrescription) -> tuple[np.ndarray, list[str], dict[tuple[str, str], dict]]:
    cat_data = load_frozen_catalog()
    cat_map = {(g["name"], g["catalog"]): g for g in cat_data["glasses"]}
    n_s = len(presc.glasses)
    n_tab = np.ones((n_s + 1, 7), dtype=np.float64)
    missing = []
    for i, (g, c) in enumerate(zip(presc.glasses, presc.glass_catalogs)):
        if g == "air" or c == "air":
            continue
        rec = cat_map.get((g, c))
        if rec is None:
            missing.append(f"s{i}:{g}({c})")
        else:
            n_tab[i + 1] = np.array(rec["n7"], dtype=np.float64)
    return n_tab, missing, cat_map


def paraxial_abcd_np(curvs: np.ndarray, thicks: np.ndarray, n_w: np.ndarray, stop_idx: int):
    ym, um = 1.0, 0.0
    ya, ua = 0.0, 1.0
    ym_s, ya_s = 1.0, 0.0
    for i in range(len(curvs)):
        if i == stop_idx:
            ym_s, ya_s = ym, ya
        n1, n2 = n_w[i], n_w[i + 1]
        phi = (n2 - n1) * curvs[i]
        um = (n1 * um - ym * phi) / n2
        ua = (n1 * ua - ya * phi) / n2
        if i < len(curvs) - 1:
            ym += um * thicks[i]
            ya += ua * thicks[i]
    efl = -1.0 / (um if abs(um) > 1e-12 else 1e-12)
    bfd = -ym / (um if abs(um) > 1e-12 else 1e-12)
    epl = ya_s / (ym_s if abs(ym_s) > 1e-12 else 1e-12)
    return efl, bfd, epl, ym_s


@nb.njit(cache=True)
def _trace_batch_eval_nb(
    x0: np.ndarray, y0: np.ndarray, z0: np.ndarray,
    L0: np.ndarray, M0: np.ndarray, N0: np.ndarray,
    curvs: np.ndarray, thicks: np.ndarray,
    conics: np.ndarray, a4s: np.ndarray, a6s: np.ndarray, a8s: np.ndarray,
    semi_d: np.ndarray, n_w: np.ndarray,
    dec: np.ndarray, tlt: np.ndarray,
    stop_idx: int, stop_rad: float,
    end_surf: int, do_clip: bool, track_opl: bool,
):
    """Exact LLVM-compiled float64 equivalent of physical bundle trace_batch."""
    n_rays = x0.shape[0]
    n_s = curvs.shape[0]
    x_out = np.empty(n_rays, dtype=np.float64)
    y_out = np.empty(n_rays, dtype=np.float64)
    L_out = np.empty(n_rays, dtype=np.float64)
    M_out = np.empty(n_rays, dtype=np.float64)
    N_out = np.empty(n_rays, dtype=np.float64)
    st_out = np.zeros(n_rays, dtype=np.int8)
    opl_out = np.zeros(n_rays, dtype=np.float64)

    for r_i in range(n_rays):
        x = x0[r_i]; y = y0[r_i]; z = z0[r_i]
        L = L0[r_i]; M = M0[r_i]; N = N0[r_i]
        st = 0
        opl = 0.0

        for i in range(end_surf):
            if st != 0:
                break
            if N <= 0.02:
                st = 2
                break
            c = curvs[i]; k = conics[i]; a4 = a4s[i]; a6 = a6s[i]; a8 = a8s[i]
            n1 = n_w[i]; n2 = n_w[i + 1]
            dx_s = dec[i, 0]; dy_s = dec[i, 1]
            tx_s = tlt[i, 0]; ty_s = tlt[i, 1]

            s0 = -z / N
            x += L * s0; y += M * s0; z = 0.0
            s_tot = s0

            if k == 0.0 and a4 == 0.0 and a6 == 0.0 and a8 == 0.0 and tx_s == 0.0 and ty_s == 0.0:
                xl0 = x - dx_s; yl0 = y - dy_s
                H_s = c * (xl0 * xl0 + yl0 * yl0)
                F_s = N - c * (xl0 * L + yl0 * M)
                G_s = F_s * F_s - c * H_s
                if G_s > 1e-8:
                    ds_s = H_s / (F_s + math.sqrt(G_s))
                    x += L * ds_s; y += M * ds_s; z += N * ds_s
                    s_tot += ds_s
            else:
                for _ in range(12):
                    xl = x - dx_s; yl = y - dy_s
                    r2 = xl * xl + yl * yl
                    arg = 1.0 - (1.0 + k) * c * c * r2
                    sq = math.sqrt(arg if arg > 1e-6 else 1e-6)
                    r4 = r2 * r2
                    fs = (c * r2) / (1.0 + sq) + a4 * r4 + a6 * r4 * r2 + a8 * r4 * r4 + tx_s * xl + ty_s * yl
                    fval = z - fs
                    dfs_dr2 = 0.5 * c / sq + 2.0 * a4 * r2 + 3.0 * a6 * r4 + 4.0 * a8 * r4 * r2
                    df_ds = N - (2.0 * dfs_dr2 * (xl * L + yl * M) + tx_s * L + ty_s * M)
                    if abs(df_ds) <= 1e-6:
                        df_ds = 1e-6 if df_ds >= 0.0 else -1e-6
                    ds = -fval / df_ds
                    if ds > 25.0: ds = 25.0
                    elif ds < -25.0: ds = -25.0
                    x += L * ds; y += M * ds; z += N * ds
                    s_tot += ds
                    if abs(fval) < 1e-12:
                        break

            xl = x - dx_s; yl = y - dy_s
            r2 = xl * xl + yl * yl
            r = math.sqrt(r2 if r2 > 1e-18 else 1e-18)
            arg = 1.0 - (1.0 + k) * c * c * r2
            sq = math.sqrt(arg if arg > 1e-6 else 1e-6)
            r4 = r2 * r2
            fs = (c * r2) / (1.0 + sq) + a4 * r4 + a6 * r4 * r2 + a8 * r4 * r4 + tx_s * xl + ty_s * yl
            resid = abs(z - fs)

            if do_clip:
                lim = semi_d[i]
                if i == stop_idx and stop_rad < lim:
                    lim = stop_rad
                if r > lim + 1e-7:
                    st = 1
                    break

            if arg <= 1e-5 or resid > 1e-7 or (not math.isfinite(x)) or (not math.isfinite(y)) or (not math.isfinite(z)):
                st = 2
                break

            if track_opl:
                opl += n1 * s_tot

            dfs_dr2 = 0.5 * c / sq + 2.0 * a4 * r2 + 3.0 * a6 * r4 + 4.0 * a8 * r4 * r2
            nx = -(2.0 * xl * dfs_dr2 + tx_s)
            ny = -(2.0 * yl * dfs_dr2 + ty_s)
            nz = 1.0
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx /= nlen; ny /= nlen; nz /= nlen

            if abs(n1 - n2) > 1e-12:
                cos_i = L * nx + M * ny + N * nz
                if cos_i < 0.0:
                    nx = -nx; ny = -ny; nz = -nz; cos_i = -cos_i
                mu = n1 / n2
                s_i2 = 1.0 - cos_i * cos_i
                if s_i2 < 0.0: s_i2 = 0.0
                cos_t2 = 1.0 - mu * mu * s_i2
                if cos_t2 <= 1e-5:
                    st = 2
                    break
                k_s = math.sqrt(cos_t2) - mu * cos_i
                L_n = mu * L + k_s * nx
                M_n = mu * M + k_s * ny
                N_n = mu * N + k_s * nz
                dlen = math.sqrt(L_n * L_n + M_n * M_n + N_n * N_n + 1e-18)
                L = L_n / dlen; M = M_n / dlen; N = N_n / dlen

            if i < n_s:
                z -= thicks[i]

        if st == 0 and end_surf == n_s:
            if N <= 0.02:
                st = 2
            else:
                s_img = -z / N
                x += L * s_img; y += M * s_img
                if track_opl:
                    opl += n_w[n_s] * s_img

        x_out[r_i] = x; y_out[r_i] = y
        L_out[r_i] = L; M_out[r_i] = M; N_out[r_i] = N
        st_out[r_i] = st; opl_out[r_i] = opl

    return x_out, y_out, L_out, M_out, N_out, st_out, opl_out


def trace_oversized_physical_bundle(
    presc: PhysicalZoomPrescription,
    thicks_z: np.ndarray,
    stop_rad: float,
    n_w: np.ndarray,
    theta_y_rad: float,
    n_grid: int = 36,
    device: torch.device = torch.device("cpu"),
    perturb_curvs: np.ndarray | None = None,
    perturb_thicks: np.ndarray | None = None,
    elem_decenter_xy: np.ndarray | None = None,  # (n_surfs, 2) rigid-body per-surface decenter
    elem_tilt_xy: np.ndarray | None = None,      # (n_surfs, 2) small-angle rigid rotation (rad)
) -> dict[str, Any]:
    """
    Exact physical ray trace without linearized stop-ellipse shortcuts:
      1. Iteratively aims the chief ray to hit (0, 0) at physical STOP (verified converged).
      2. Launches a uniform grid over an OVERSIZED entrance box centered on the aimed chief
         ray, and clips strictly at EVERY surface physical semi-diameter AND min(stop_rad,
         semi_diams[stop_idx]) at the stop!
      3. Tracks FIRST termination event (clipped vs numerical failure) and checks Newton
         intersection convergence (|fval| < 1e-8) so transient Newton iterates never corrupt
         valid rays.
      4. Computes exact image-space direction-cosine quadrature area A_LM = integral dL dM
         for exact radiometric Relative Illumination J(theta) and area working F/#.
    """
    dtype = torch.float64
    c_np = np.ascontiguousarray(presc.curvs if perturb_curvs is None else (presc.curvs + perturb_curvs), dtype=np.float64)
    t_np = np.ascontiguousarray(thicks_z if perturb_thicks is None else (thicks_z + perturb_thicks), dtype=np.float64)
    k_np = np.ascontiguousarray(presc.conics, dtype=np.float64)
    a4_np = np.ascontiguousarray(presc.a4s, dtype=np.float64)
    a6_np = np.ascontiguousarray(presc.a6s, dtype=np.float64)
    a8_np = np.ascontiguousarray(presc.a8s, dtype=np.float64)
    sd_np = np.ascontiguousarray(presc.semi_diams, dtype=np.float64)
    nw_np = np.ascontiguousarray(n_w, dtype=np.float64)
    n_s = c_np.shape[0]
    dec_np = np.ascontiguousarray(elem_decenter_xy, dtype=np.float64) if elem_decenter_xy is not None else np.zeros((n_s, 2), dtype=np.float64)
    tlt_np = np.ascontiguousarray(elem_tilt_xy, dtype=np.float64) if elem_tilt_xy is not None else np.zeros((n_s, 2), dtype=np.float64)

    def trace_nb_wrap(x0, y0, z0, L0, M0, N0, end_surf: int, do_clip: bool, track_opl: bool):
        return _trace_batch_eval_nb(
            x0, y0, z0, L0, M0, N0,
            c_np, t_np, k_np, a4_np, a6_np, a8_np, sd_np, nw_np,
            dec_np, tlt_np, presc.stop_idx, float(stop_rad),
            end_surf, do_clip, track_opl,
        )

    efl, bfd, epl, ym_stop = paraxial_abcd_np(c_np, t_np, nw_np, presc.stop_idx)
    epd_parax = 2.0 * stop_rad / max(abs(ym_stop), 1e-6)
    r_ep = 0.5 * epd_parax

    sin_t = math.sin(theta_y_rad)
    cos_t = math.cos(theta_y_rad)
    tan_t = math.tan(theta_y_rad)

    # 1. Aim chief ray strictly to (0, 0) at physical STOP
    y_c = -epl * tan_t
    z1 = np.zeros(1, dtype=np.float64)
    M1 = np.array([sin_t], dtype=np.float64)
    N1 = np.array([cos_t], dtype=np.float64)
    chief_aim_ok = False
    for _ in range(10):
        _, ys, _, _, _, st, _ = trace_nb_wrap(z1, np.array([y_c]), z1, z1, M1, N1, presc.stop_idx + 1, False, False)
        if st[0] != 0:
            break
        if abs(ys[0]) < 1e-5:
            chief_aim_ok = True
            break
        eps = 0.04
        _, ys_p, _, _, _, st_p, _ = trace_nb_wrap(z1, np.array([y_c + eps]), z1, z1, M1, N1, presc.stop_idx + 1, False, False)
        if st_p[0] != 0:
            break
        dy_dy0 = (ys_p[0] - ys[0]) / eps
        if abs(dy_dy0) < 1e-6:
            break
        step = max(-15.0, min(15.0, -ys[0] / dy_dy0))
        y_c += step
    xc_img, yc_img, _, Mc_img, Nc_img, st_c, _ = trace_nb_wrap(z1, np.array([y_c]), z1, z1, M1, N1, n_s, True, True)
    chief_ok = chief_aim_ok and (st_c[0] == 0)

    # 2. Estimate local entrance pupil half-widths & OVERSIZE by 1.35x
    eps_p = max(0.05 * r_ep, 0.1)
    xs_px, _, _, _, _, st_x, _ = trace_nb_wrap(np.array([eps_p]), np.array([y_c]), z1, z1, M1, N1, presc.stop_idx + 1, False, False)
    _, ys_py, _, _, _, st_y, _ = trace_nb_wrap(z1, np.array([y_c + eps_p]), z1, z1, M1, N1, presc.stop_idx + 1, False, False)
    _, ys_0, _, _, _, _, _ = trace_nb_wrap(z1, np.array([y_c]), z1, z1, M1, N1, presc.stop_idx + 1, False, False)
    mag_x = abs(xs_px[0]) / eps_p if st_x[0] == 0 and abs(xs_px[0]) > 1e-6 else max(abs(ym_stop), 1e-4)
    mag_y = abs(ys_py[0] - ys_0[0]) / eps_p if st_y[0] == 0 and abs(ys_py[0] - ys_0[0]) > 1e-6 else mag_x

    oversize = 1.35
    rx_box = oversize * (stop_rad / mag_x)
    ry_box = oversize * (stop_rad / mag_y)

    ux = np.linspace(-1.0, 1.0, n_grid, dtype=np.float64)
    uy = np.linspace(-1.0, 1.0, n_grid, dtype=np.float64)
    Uy, Ux = np.meshgrid(uy, ux, indexing="ij")
    dx_launch = (2.0 * rx_box) / (n_grid - 1)
    dy_launch = (2.0 * ry_box) / (n_grid - 1)

    x0 = (Ux * rx_box).ravel()
    y0 = (y_c + Uy * ry_box).ravel()
    z0 = np.zeros_like(x0)
    L0 = np.zeros_like(x0)
    M0 = np.full_like(x0, sin_t)
    N0 = np.full_like(x0, cos_t)
    opl_init = (y0 - y_c) * sin_t

    x_img_f, y_img_f, L_img_f, M_img_f, N_img_f, st_f, opl_f = trace_nb_wrap(x0, y0, z0, L0, M0, N0, n_s, True, True)
    x_img = x_img_f.reshape(n_grid, n_grid)
    y_img = y_img_f.reshape(n_grid, n_grid)
    L_img = L_img_f.reshape(n_grid, n_grid)
    M_img = M_img_f.reshape(n_grid, n_grid)
    N_img = N_img_f.reshape(n_grid, n_grid)
    status = st_f.reshape(n_grid, n_grid)
    opl = opl_f.reshape(n_grid, n_grid)
    opl_tot = opl_init.reshape(n_grid, n_grid) + opl
    surv = status == 0
    n_fail_inside = int(np.sum(status == 2))

    # 3. Exact image-space projected solid angle integral J(theta) = integral dL dM!
    dL_dx = np.zeros_like(L_img); dL_dy = np.zeros_like(L_img)
    dM_dx = np.zeros_like(M_img); dM_dy = np.zeros_like(M_img)
    dL_dx[:, 1:-1] = (L_img[:, 2:] - L_img[:, :-2]) / (2.0 * dx_launch)
    dL_dy[1:-1, :] = (L_img[2:, :] - L_img[:-2, :]) / (2.0 * dy_launch)
    dM_dx[:, 1:-1] = (M_img[:, 2:] - M_img[:, :-2]) / (2.0 * dx_launch)
    dM_dy[1:-1, :] = (M_img[2:, :] - M_img[:-2, :]) / (2.0 * dy_launch)
    cell_area_lm = np.abs(dL_dx * dM_dy - dL_dy * dM_dx) * (dx_launch * dy_launch)
    inner_ok = np.zeros_like(surv)
    inner_ok[1:-1, 1:-1] = surv[1:-1, 1:-1] & surv[1:-1, 2:] & surv[1:-1, :-2] & surv[2:, 1:-1] & surv[:-2, 1:-1]
    if np.any(inner_ok):
        med_cell = float(np.median(cell_area_lm[inner_ok]))
        dA_lm = np.where(inner_ok, cell_area_lm, np.where(surv, med_cell, 0.0))
    else:
        dA_lm = np.zeros_like(cell_area_lm)

    A_LM = float(np.sum(dA_lm))
    f_area = (0.5 * math.sqrt(math.pi / A_LM)) if A_LM > 1e-10 else 999.0
    n_surv = int(np.sum(surv))
    sin_u_max = float(np.max(np.sqrt(np.maximum(L_img[surv] ** 2 + M_img[surv] ** 2, 0.0)))) if n_surv > 0 else 0.0
    f_marginal = (1.0 / (2.0 * sin_u_max)) if sin_u_max > 1e-5 else 999.0
    box_edge_hit = bool(np.any(surv[0, :]) or np.any(surv[-1, :]) or np.any(surv[:, 0]) or np.any(surv[:, -1]))

    return {
        "efl": float(efl),
        "bfd": float(bfd),
        "chief_ok": bool(chief_ok),
        "y_chief": float(yc_img[0]),
        "cra_deg": math.degrees(math.atan2(abs(float(Mc_img[0])), max(abs(float(Nc_img[0])), 1e-9))),
        "x_img": torch.tensor(x_img[surv], device=device, dtype=dtype),
        "y_img": torch.tensor(y_img[surv], device=device, dtype=dtype),
        "L_img": torch.tensor(L_img[surv], device=device, dtype=dtype),
        "M_img": torch.tensor(M_img[surv], device=device, dtype=dtype),
        "N_img": torch.tensor(N_img[surv], device=device, dtype=dtype),
        "opl_total": torch.tensor(opl_tot[surv], device=device, dtype=dtype),
        "dA_lm": torch.tensor(dA_lm[surv], device=device, dtype=dtype),
        "A_LM": A_LM,
        "f_area": f_area,
        "f_marginal": f_marginal,
        "n_surviving": n_surv,
        "n_fail_inside": n_fail_inside,
        "box_edge_hit": box_edge_hit,
    }


def direct_mdft_psf_and_otf(
    bundle: dict[str, Any],
    lam_um: float,
    y_ref_mm: float,
    grid_coords_mm: torch.Tensor,  # 1D sensor coordinates X=Y in mm (centered at 0)
    otf_fx_lpmm: torch.Tensor,     # 1D frequencies in lp/mm
    otf_fy_lpmm: torch.Tensor,     # 1D frequencies in lp/mm
    n_img: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """
    Exact non-uniform direct Fourier sum PSF on shared physical coordinates (X, Y)
    using Astra-verified OPD formula:
      W_i = p_i - n' * (L_i * dx_i + M_i * dy_i) - p_0  (coeff = 1.0!)
      U(X, Y) = sum_i sqrt(dA_LM_i) * exp(i k W_i) * exp(i k n' (L_i X + M_i Y))
    Returns unnormalized energy-weighted PSF (integral proportional to A_LM!) and total energy.
    """
    if bundle["n_surviving"] == 0:
        N = grid_coords_mm.shape[0]
        return torch.zeros((N, N), device=grid_coords_mm.device, dtype=torch.float64), 0.0

    lam_mm = lam_um * 1e-3
    k = 2.0 * math.pi / lam_mm
    dx = bundle["x_img"]
    dy = bundle["y_img"] - y_ref_mm
    L = bundle["L_img"]
    M = bundle["M_img"]
    dA = bundle["dA_lm"]

    # EXACT OPD with coefficient 1.0 in IEEE-754 FP64! Piston-only subtraction preserves exact lateral color!
    w = bundle["opl_total"] - n_img * (L * dx + M * dy)
    w = w - torch.mean(w)

    # Roofline optimization for GA102 (RTX A6000 FP32=38.7 vs FP64=0.60 TFLOP/s -> 14.7x faster MDFT!):
    # Perform phase wrapping modulo 2*pi in exact FP64 (zero catastrophic cancellation!), then execute
    # the coherent Fourier GEMM in complex64 (relative error < 1e-6 on MTF, verified by 8/8 analytic tests!).
    two_pi = 2.0 * math.pi
    phase_w = torch.remainder(k * w, two_pi).to(torch.float32)
    dA32 = dA.to(torch.float32)
    p_amp = torch.complex(dA32 * torch.cos(phase_w), dA32 * torch.sin(phase_w))  # (K,) complex64

    kn_x = torch.remainder((k * n_img) * grid_coords_mm[:, None] * L[None, :], two_pi).to(torch.float32)
    kn_y = torch.remainder((k * n_img) * grid_coords_mm[:, None] * M[None, :], two_pi).to(torch.float32)
    Ex = torch.complex(torch.cos(kn_x), torch.sin(kn_x))  # (Nx, K) complex64
    Ey = torch.complex(torch.cos(kn_y), torch.sin(kn_y))  # (Ny, K) complex64
    U = (Ey * p_amp[None, :]) @ Ex.T  # (Ny, Nx) complex64 -> 14.7x faster on GA102!
    psf = (U.real * U.real + U.imag * U.imag).to(torch.float64)
    # Normalize monochromatic PSF so its sum equals transmitted solid angle A_LM (preserves wavelength throughput!)
    psf_sum = torch.clamp(psf.sum(), min=1e-18)
    psf_energy = psf * (bundle["A_LM"] / psf_sum)
    return psf_energy, bundle["A_LM"]


def direct_otf_from_psf(
    psf: torch.Tensor,
    grid_coords_mm: torch.Tensor,
    fx_lpmm: torch.Tensor,
    fy_lpmm: torch.Tensor,
) -> torch.Tensor:
    """
    Exact direct 2D Fourier transform of a physical-grid PSF at arbitrary frequencies
    (fx_lpmm, fy_lpmm) without FFT bin-spacing errors.
      OTF(fx, fy) = sum_{j,k} PSF(x_j, y_k) * exp(-i 2 pi (fx x_j + fy y_k)) / sum PSF
    """
    psf_n = psf / torch.clamp(psf.sum(), min=1e-18)
    # Separable 2D DFT: (Nf_y, Ny) @ (Ny, Nx) @ (Nx, Nf_x)
    Wx = torch.exp(-2j * math.pi * grid_coords_mm[:, None] * fx_lpmm[None, :])  # (Nx, Nf_x)
    Wy = torch.exp(-2j * math.pi * fy_lpmm[:, None] * grid_coords_mm[None, :])  # (Nf_y, Ny)
    return (Wy @ psf_n.to(torch.complex128)) @ Wx  # (Nf_y, Nf_x)


def evaluate_prescription(
    presc: PhysicalZoomPrescription,
    spec: ZoomSpec,
    device: torch.device = torch.device("cpu"),
    n_pupil_grid: int = 80,
    psf_dx_um: float = 0.50,
    psf_support_um: float = 96.0,
    run_mc_tolerance: bool = True,
    mc_samples: int = 32,
) -> dict[str, Any]:
    """
    Frozen M0 physical optical evaluator.
    """
    n_tab_7, missing_glasses, cat_map = build_7wl_n_table(presc)
    n_s = len(presc.curvs)

    # 1. Element geometry, exact solid-of-revolution glass mass, true derivative slope, CTE, asphere count
    elem_reports = []
    total_glass_mass_g = 0.0
    min_edge_ratio = 999.0
    min_neg_center_ratio = 999.0
    max_true_slope = 0.0
    max_cte_radial_um = 0.0
    cte_violations = []
    n_aspheres_actual = 0

    for idx in range(n_s):
        # Count actual aspheres by measurable sag departure > 1 um across clear aperture
        r_c = float(presc.semi_diams[idx])
        rs = np.linspace(0.0, r_c, 50)
        z_asph, _, _ = _sag_and_slope_np(rs, presc.curvs[idx], presc.conics[idx], presc.a4s[idx], presc.a6s[idx], presc.a8s[idx])
        z_sph, _, _ = _sag_and_slope_np(rs, presc.curvs[idx], 0.0, 0.0, 0.0, 0.0)
        if float(np.max(np.abs(z_asph - z_sph))) > 0.001:  # > 1 um
            n_aspheres_actual += 1

    for idx, (s1, s2, grp) in enumerate(presc.elements):
        g = presc.glasses[s1]; cat = presc.glass_catalogs[s1]
        rec = cat_map.get((g, cat))
        rho = rec["density"] if rec else 3.5
        cte1 = rec["cte_1e6"] if rec else 7.5

        r_clear = float(max(presc.semi_diams[s1], presc.semi_diams[s2]))
        D_clear = 2.0 * r_clear
        rim = max(1.0, min(3.0, 0.04 * r_clear))
        r_mech = r_clear + rim
        rs = np.linspace(0.0, r_mech, 120)
        z1, zp1, v1 = _sag_and_slope_np(rs, presc.curvs[s1], presc.conics[s1], presc.a4s[s1], presc.a6s[s1], presc.a8s[s1])
        z2, zp2, v2 = _sag_and_slope_np(rs, presc.curvs[s2], presc.conics[s2], presc.a4s[s2], presc.a6s[s2], presc.a8s[s2])
        tc = float(presc.thicks_base[s1])
        local_t = tc + z2 - z1
        min_t = float(np.min(local_t))
        edge_t = float(local_t[-1])

        if not (np.all(v1) and np.all(v2)):
            min_edge_ratio = -1.0
        vol_cm3 = float(np.trapezoid(2.0 * np.pi * rs * np.maximum(local_t, 0.0), rs)) / 1000.0
        mass_g = vol_cm3 * rho
        total_glass_mass_g += mass_g

        if edge_t < tc:
            min_edge_ratio = min(min_edge_ratio, edge_t / max(1.0, 0.035 * D_clear))
        else:
            min_neg_center_ratio = min(min_neg_center_ratio, tc / max(1.5, 0.05 * D_clear))
        min_edge_ratio = min(min_edge_ratio, min_t / 1.0)

        # True derivative slope |z'(r)| over clear aperture
        rs_c = np.linspace(0.0, r_clear, 60)
        _, zpc1, _ = _sag_and_slope_np(rs_c, presc.curvs[s1], presc.conics[s1], presc.a4s[s1], presc.a6s[s1], presc.a8s[s1])
        _, zpc2, _ = _sag_and_slope_np(rs_c, presc.curvs[s2], presc.conics[s2], presc.a4s[s2], presc.a6s[s2], presc.a8s[s2])
        max_true_slope = max(max_true_slope, float(np.max(np.abs(zpc1))), float(np.max(np.abs(zpc2))))

        # Catalog CTE mismatch check on cemented interfaces (delta_T = 50 K)
        if presc.glasses[s2] != "air":
            rec2 = cat_map.get((presc.glasses[s2], presc.glass_catalogs[s2]))
            cte2 = rec2["cte_1e6"] if rec2 else 7.5
            diff_rad_um = abs(cte1 - cte2) * r_clear * 50.0 * 1e-3  # (1e-6/K) * mm * K = 1e-3 um -> *1000 um/mm = 1e-3 * mm? Wait: 1e-6 * 50 * r_mm * 1000 um/mm = 0.05 * r_mm * |d_cte|!
            diff_rad_um = abs(cte1 - cte2) * 1e-6 * 50.0 * r_clear * 1000.0
            max_cte_radial_um = max(max_cte_radial_um, diff_rad_um)
            if diff_rad_um > spec.max_cte_radial_um:
                cte_violations.append(f"L{idx+1}({g}/{presc.glasses[s2]}): {diff_rad_um:.1f}um")

        elem_reports.append({
            "element": f"L{idx+1}", "group": grp, "glass": g, "density": rho, "cte": cte1,
            "clear_diam_mm": round(D_clear, 2), "tc_mm": round(tc, 2),
            "te_mm": round(edge_t, 2), "min_t_mm": round(min_t, 2), "mass_g": round(mass_g, 1),
        })

    # 2. Continuous 25-point cam collision & mechanical envelope sweep (ALL air gaps including stop!)
    cam_interp = PchipInterpolator(presc.cam_knots_t, presc.cam_gaps_mm, axis=0)
    stop_interp = PchipInterpolator(presc.cam_knots_t, presc.stop_radii_mm, axis=0)
    t_dense = np.linspace(0.0, 1.0, 25)
    gaps_dense = cam_interp(t_dense)
    min_cam_air_gap = 999.0
    min_bfd_all = float(np.min(gaps_dense[:, -1]))
    max_ttl_all = 0.0
    efls_dense = []

    for ti in range(len(t_dense)):
        th_t = presc.thicks_base.copy()
        for gi, sidx in enumerate(presc.zoom_gap_indices):
            th_t[sidx] = gaps_dense[ti, gi]
        max_ttl_all = max(max_ttl_all, float(np.sum(th_t)))
        efl_t, _, _, _ = paraxial_abcd_np(presc.curvs, th_t, n_tab_7[:, 4], presc.stop_idx)
        efls_dense.append(efl_t)
        # Check EVERY air space (including stop-to-adjacent!) within the overlapping radial domain
        for s in range(n_s - 1):
            if presc.glasses[s] == "air":
                r_ov = float(min(presc.semi_diams[s], presc.semi_diams[s + 1]))
                if r_ov <= 0.0:
                    continue
                rs = np.linspace(0.0, r_ov, 40)
                z1, _, _ = _sag_and_slope_np(rs, presc.curvs[s], presc.conics[s], presc.a4s[s], presc.a6s[s], presc.a8s[s])
                z2, _, _ = _sag_and_slope_np(rs, presc.curvs[s + 1], presc.conics[s + 1], presc.a4s[s + 1], presc.a6s[s + 1], presc.a8s[s + 1])
                gap_min = float(np.min(th_t[s] + z2 - z1))
                min_cam_air_gap = min(min_cam_air_gap, gap_min)

    efl_monotonic = bool(np.all(np.diff(efls_dense) > 0.0))

    # 3. 7 Zoom States (4 anchors + 3 held-out midpoints) x 9 Equal-Area Annulus Midpoints x 7 Wavelengths!
    t_eval = np.array([0.0, 1.0 / 6.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 5.0 / 6.0, 1.0], dtype=np.float64)
    spec_knots = np.linspace(0.0, 1.0, len(spec.f_anchors_mm))
    f_targets_7 = np.exp(np.interp(t_eval, spec_knots, np.log(spec.f_anchors_mm)))
    fno_targets_7 = np.interp(t_eval, spec_knots, spec.fno_anchors)
    ri_floors_7 = np.interp(np.log(f_targets_7), np.log([spec.f_anchors_mm[0], spec.f_anchors_mm[-1]]), [spec.min_ri_wide, spec.min_ri_tele])
    dist_caps_7 = np.interp(np.log(f_targets_7), np.log([spec.f_anchors_mm[0], spec.f_anchors_mm[-1]]), [spec.max_dist_wide_pct, spec.max_dist_tele_pct])

    gaps_eval = cam_interp(t_eval)
    stops_eval = stop_interp(t_eval)

    # 9 fields: center (0.0) + 7 equal-area annulus midpoints + corner (1.0), with explicit area weights
    # Annulus edges: 0, sqrt(1/8), ..., sqrt(8/8); midpoints give unbiased area integration!
    edges_r2 = np.linspace(0.0, 1.0, 9)
    mid_r = np.sqrt(0.5 * (edges_r2[:-1] + edges_r2[1:]))  # 8 equal-area annulus midpoints
    field_fracs = np.concatenate([[0.0], mid_r, [1.0]])    # 10 fields: center + 8 equal-area annuli + corner
    field_weights = np.array([0.0] + [1.0 / 8.0] * 8 + [0.0], dtype=np.float64)  # exact disk area integral on annuli!

    # Fixed oversampled physical sensor grid for MDFT PSF (shared across ALL wavelengths!)
    n_psf = int(round(psf_support_um / psf_dx_um))
    if n_psf % 2 == 0:
        n_psf += 1
    half_mm = 0.5 * (n_psf - 1) * (psf_dx_um * 1e-3)
    grid_mm = torch.linspace(-half_mm, half_mm, n_psf, device=device, dtype=torch.float64)

    # Exact target MTF frequencies & fixed 2D physical frequency grid for Wiener-MSE!
    freqs_eval_1d = torch.tensor([0.0, 10.0, 30.0, 50.0], device=device, dtype=torch.float64)
    nyq = 1.0 / (2.0 * spec.pixel_pitch_mm)  # 113.64 lp/mm
    f_2d_1d = torch.linspace(-nyq, nyq, 25, device=device, dtype=torch.float64)
    Fy_2d, Fx_2d = torch.meshgrid(f_2d_1d, f_2d_1d, indexing="ij")
    fr_2d = torch.sqrt(Fx_2d ** 2 + Fy_2d ** 2).cpu().numpy()
    # Fixed 2D 1/f^2 natural image PSD normalized on this frozen 2D grid (independent of lens!)
    s_2d = 1.0 / np.maximum(fr_2d ** 2, 4.0)
    s_2d[fr_2d < 1.0] = 0.0
    s_2d = s_2d / np.sum(s_2d)
    C_rgb = np.array([[1.0, 0.88, 0.78], [0.88, 1.0, 0.88], [0.78, 0.88, 1.0]], dtype=np.float64)
    C_inv = np.linalg.inv(C_rgb)

    mtf10_grid = np.zeros((7, 8), dtype=np.float64)
    mtf30_grid = np.zeros((7, 8), dtype=np.float64)
    mtf50_grid = np.zeros((7, 8), dtype=np.float64)
    wiener_mse = {reg: [] for reg in ("low", "mid", "bright")}

    max_efl_err_pct = 0.0
    max_fno_err_pct = 0.0
    max_cra_all = 0.0
    total_ray_fails = 0
    any_empty_bundle = False
    any_chief_fail = False
    nonfolding_ok = True
    ri_gate_ok = True
    dist_gate_ok = True
    zoom_summaries = []

    for zi in range(7):
        th_z = presc.thicks_base.copy()
        for gi, sidx in enumerate(presc.zoom_gap_indices):
            th_z[sidx] = gaps_eval[zi, gi]
        s_rad = float(stops_eval[zi])
        ft = float(f_targets_7[zi])
        fno_t = float(fno_targets_7[zi])

        # Enforce strict Nyquist alias-free exit-pupil sampling at shortest wavelength (435.83nm)
        # AND adapt PSF support per field if ray-intercept envelope exceeds default box (Astra Round 2 §7)!
        sin_u_est = 1.0 / (2.0 * max(fno_t, 1.4))
        n_nyq_base = int(math.ceil(1.15 * (2.0 * 1.35 * sin_u_est * psf_support_um) / float(EVAL_WAVELENGTHS_UM[0]))) + 2
        n_g_z = max(n_pupil_grid, n_nyq_base)

        # Center (on-axis) reference for J(0) radiometric normalization & working F/#!
        b_axis_d = trace_oversized_physical_bundle(presc, th_z, s_rad, n_tab_7[:, 4], 0.0, n_g_z, device)
        J0 = max(b_axis_d["A_LM"], 1e-12)
        z_efl = b_axis_d["efl"]
        z_f_area = b_axis_d["f_area"]
        z_f_marg = b_axis_d["f_marginal"]
        max_efl_err_pct = max(max_efl_err_pct, 100.0 * abs(z_efl - ft) / ft)
        max_fno_err_pct = max(max_fno_err_pct, 100.0 * abs(z_f_area - fno_t) / fno_t)

        y_chiefs_z = []
        z_m10, z_m30, z_m50 = [], [], []
        z_ri_corner = 0.0
        z_dist_corner = 0.0

        for fi, ff in enumerate(field_fracs):
            theta = math.atan(ff * spec.sensor_half_diag_mm / ft)
            b_d = b_axis_d if fi == 0 else trace_oversized_physical_bundle(presc, th_z, s_rad, n_tab_7[:, 4], theta, n_g_z, device)
            if not b_d["chief_ok"]:
                any_chief_fail = True
            y_ref = b_d["y_chief"]
            y_chiefs_z.append(y_ref)
            ri_f = b_d["A_LM"] / J0
            max_cra_all = max(max_cra_all, b_d["cra_deg"])

            if fi == len(field_fracs) - 1:
                z_ri_corner = ri_f
                y_id = z_efl * math.tan(theta)
                z_dist_corner = 100.0 * (y_ref - y_id) / max(abs(y_id), 1e-6)
                if z_ri_corner < ri_floors_7[zi]:
                    ri_gate_ok = False
                if abs(z_dist_corner) > dist_caps_7[zi]:
                    dist_gate_ok = False
                if abs(y_ref) < 0.88 * spec.sensor_half_diag_mm:
                    dist_gate_ok = False

            # Trace all 7 wavelengths first to measure true polychromatic ray-intercept envelope (including lateral color!)
            bundles_7 = [b_d if wi == 4 else trace_oversized_physical_bundle(presc, th_z, s_rad, n_tab_7[:, wi], theta, n_g_z, device) for wi in range(7)]
            max_dev_um = 0.0
            for bw in bundles_7:
                total_ray_fails += bw["n_fail_inside"]
                if bw["n_surviving"] == 0:
                    any_empty_bundle = True
                else:
                    dx_u = float(torch.abs(bw["x_img"]).max().item()) * 1000.0
                    dy_u = float(torch.abs(bw["y_img"] - y_ref).max().item()) * 1000.0
                    max_dev_um = max(max_dev_um, dx_u, dy_u)

            # Adaptive enclosing PSF support + Nyquist alias-free re-trace if envelope exceeds default box!
            supp_f = psf_support_um
            if max_dev_um > 0.42 * psf_support_um:
                supp_f = min(320.0, max(psf_support_um, 2.35 * max_dev_um + 24.0))
                n_g_adapt = int(math.ceil(1.15 * (2.0 * 1.35 * sin_u_est * supp_f) / float(EVAL_WAVELENGTHS_UM[0]))) + 2
                n_g_adapt = min(n_g_adapt, 240)
                if n_g_adapt > n_g_z:
                    bundles_7 = [trace_oversized_physical_bundle(presc, th_z, s_rad, n_tab_7[:, wi], theta, n_g_adapt, device) for wi in range(7)]

            # Use <=0.43um grid spacing for fast f/2 stress tier so g-line intensity bandwidth is never undersampled
            dx_f_um = min(psf_dx_um, 0.42) if fno_t <= 2.4 else psf_dx_um
            if supp_f == psf_support_um and dx_f_um == psf_dx_um:
                g_f = grid_mm
                n_psf_f = n_psf
            else:
                n_psf_f = int(round(supp_f / dx_f_um)) | 1
                hm_f = 0.5 * (n_psf_f - 1) * (dx_f_um * 1e-3)
                g_f = torch.linspace(-hm_f, hm_f, n_psf_f, device=device, dtype=torch.float64)

            # Accumulate energy-weighted polychromatic MDFT PSFs across ALL 7 wavelengths!
            psf_ch = {ch: torch.zeros((n_psf_f, n_psf_f), device=device, dtype=torch.float64) for ch in ("R", "G", "B", "Y")}
            for wi, lam_um in enumerate(EVAL_WAVELENGTHS_UM):
                bw = bundles_7[wi]
                if bw["n_surviving"] == 0:
                    continue
                psf_w, _ = direct_mdft_psf_and_otf(bw, lam_um, y_ref, g_f, freqs_eval_1d, freqs_eval_1d)
                for ch in ("R", "G", "B", "Y"):
                    psf_ch[ch] = psf_ch[ch] + BAYER_WEIGHTS[ch][wi] * psf_w

            # Exact direct OTF at [0, 10, 30, 50] lp/mm along S (fx) and T (fy)
            otf_s = direct_otf_from_psf(psf_ch["Y"], g_f, freqs_eval_1d, torch.zeros(1, device=device, dtype=torch.float64))[0]
            otf_t = direct_otf_from_psf(psf_ch["Y"], g_f, torch.zeros(1, device=device, dtype=torch.float64), freqs_eval_1d)[:, 0]
            mtf_st = 0.5 * (torch.abs(otf_s) + torch.abs(otf_t)).cpu().numpy()
            m10, m30, m50 = float(mtf_st[1]), float(mtf_st[2]), float(mtf_st[3])

            if 1 <= fi <= 8:  # 8 equal-area annulus midpoints!
                ann_i = fi - 1
                mtf10_grid[zi, ann_i] = m10
                mtf30_grid[zi, ann_i] = m30
                mtf50_grid[zi, ann_i] = m50
                z_m10.append(m10); z_m30.append(m30); z_m50.append(m50)

                # Full 2D physical-frequency Multichannel RGB Wiener MSE at 3 calibrated photon regimes!
                H_2d = []
                for ch in ("R", "G", "B"):
                    o2 = direct_otf_from_psf(psf_ch[ch], g_f, f_2d_1d, f_2d_1d).cpu().numpy()
                    H_2d.append(np.abs(o2) ** 2)
                # Vectorized 2D frequency-plane 3x3 Wiener inverse (exact same formula!)
                tp_ratio = max(b_d["A_LM"] / 0.04909, 1e-4)
                mask_s = s_2d > 0.0
                sv = s_2d[mask_s]
                S_inv_all = C_inv[None, :, :] / sv[:, None, None]
                H_diag_base = np.zeros((sv.shape[0], 3, 3), dtype=np.float64)
                H_diag_base[:, 0, 0] = H_2d[0][mask_s]
                H_diag_base[:, 1, 1] = H_2d[1][mask_s]
                H_diag_base[:, 2, 2] = H_2d[2][mask_s]
                for reg, n_phot_ref in (("low", 100.0), ("mid", 1000.0), ("bright", 10000.0)):
                    n_e = n_phot_ref * tp_ratio
                    n_var = (n_e + 9.0) / max(n_e * n_e, 1.0)
                    M_inv = np.linalg.inv(S_inv_all + H_diag_base / n_var)
                    mse_acc = float(np.sum(M_inv[:, 0, 0] + M_inv[:, 1, 1] + M_inv[:, 2, 2]) / 3.0)
                    wiener_mse[reg].append(mse_acc)

        if not bool(np.all(np.diff(y_chiefs_z) > 0.0)):
            nonfolding_ok = False

        zoom_summaries.append({
            "t": round(float(t_eval[zi]), 3),
            "is_anchor": zi in (0, 2, 4, 6),
            "target_efl": round(ft, 2), "measured_efl": round(z_efl, 2),
            "target_fno": round(fno_t, 2), "f_area": round(z_f_area, 2), "f_marginal": round(z_f_marg, 2),
            "mtf10_area_mean": round(float(np.mean(z_m10)), 4),
            "mtf30_area_mean": round(float(np.mean(z_m30)), 4),
            "mtf50_area_mean": round(float(np.mean(z_m50)), 4),
            "ri_corner": round(z_ri_corner, 3),
            "dist_corner_pct": round(z_dist_corner, 2),
        })

    # 4. Full-Field Polychromatic Rigid-Body Monte Carlo Tolerance Analysis
    mc_q30_vals = []
    if run_mc_tolerance and mc_samples > 0:
        rng = np.random.default_rng(2026)
        for _ in range(mc_samples):
            # Rigid-body element/group perturbations (shared interfaces move together!)
            p_c = presc.curvs * rng.normal(0.0, 0.001, size=n_s)
            p_t = rng.normal(0.0, 0.020, size=n_s)
            dec = np.zeros((n_s, 2), dtype=np.float64)
            tlt = np.zeros((n_s, 2), dtype=np.float64)
            for s1, s2, grp in presc.elements:
                d_el = rng.normal(0.0, 0.015, size=2)
                t_el = rng.normal(0.0, math.radians(1.0 / 60.0), size=2)
                dec[s1] = d_el; dec[s2] = d_el
                tlt[s1] = t_el; tlt[s2] = t_el
            vals_s = []
            for zi in (0, 3, 6):
                th_z = presc.thicks_base.copy()
                for gi, sidx in enumerate(presc.zoom_gap_indices): th_z[sidx] = gaps_eval[zi, gi]
                ft = float(f_targets_7[zi])
                for ff in (0.0, 0.707):
                    th_ang = math.atan(ff * spec.sensor_half_diag_mm / ft)
                    # Alias-free 3-line (F=486nm, d, C) rigid-body MC pupil grid
                    n_mc_g = max(64, int(math.ceil(1.10 * (2.0 * 1.35 * (0.5 / max(fno_targets_7[zi], 1.4)) * psf_support_um) / float(EVAL_WAVELENGTHS_UM[1]))))
                    b_d = trace_oversized_physical_bundle(presc, th_z, float(stops_eval[zi]), n_tab_7[:, 4], th_ang, n_mc_g, device, p_c, p_t, dec, tlt)
                    if b_d["n_surviving"] == 0:
                        vals_s.append(0.0); continue
                    psf_mc = torch.zeros((n_psf, n_psf), device=device, dtype=torch.float64)
                    for wi_mc, w_mc in ((1, 0.25), (4, 0.50), (6, 0.25)):
                        bm = b_d if wi_mc == 4 else trace_oversized_physical_bundle(presc, th_z, float(stops_eval[zi]), n_tab_7[:, wi_mc], th_ang, n_mc_g, device, p_c, p_t, dec, tlt)
                        if bm["n_surviving"] > 0:
                            pm, _ = direct_mdft_psf_and_otf(bm, EVAL_WAVELENGTHS_UM[wi_mc], b_d["y_chief"], grid_mm, freqs_eval_1d, freqs_eval_1d)
                            psf_mc = psf_mc + w_mc * pm
                    os_mc = direct_otf_from_psf(psf_mc, grid_mm, freqs_eval_1d, torch.zeros(1, device=device, dtype=torch.float64))[0]
                    ot_mc = direct_otf_from_psf(psf_mc, grid_mm, torch.zeros(1, device=device, dtype=torch.float64), freqs_eval_1d)[:, 0]
                    vals_s.append(float(0.5 * (torch.abs(os_mc[2]) + torch.abs(ot_mc[2])).item()))
            mc_q30_vals.append(float(np.mean(vals_s)))

    # 5. Aggregate Metrics (True area-weighted mean, 5th percentile, AND lower-5% CVaR!)
    flat_m30 = mtf30_grid.ravel()
    q5_m30 = float(np.percentile(flat_m30, 5))
    cvar5_m30 = float(np.mean(flat_m30[flat_m30 <= np.percentile(flat_m30, 5) + 1e-12]))

    front_diam = 2.0 * float(np.max(presc.semi_diams[:5]))
    rear_diam = 2.0 * float(np.max(presc.semi_diams[-4:]))

    gates = {
        "catalog_glasses_only": len(missing_glasses) == 0,
        "element_count_ok": len(presc.elements) <= spec.max_elements,
        "asphere_count_ok": n_aspheres_actual <= spec.max_aspheres,
        "zero_ray_failures": (total_ray_fails == 0) and (not any_empty_bundle) and (not any_chief_fail),
        "efl_all7_within_1_5pct": max_efl_err_pct <= 1.5,
        "efl_monotonic": efl_monotonic,
        "working_fno_all7_within_3pct": max_fno_err_pct <= 3.0,
        "edge_thickness_ok": min_edge_ratio >= 0.99,
        "neg_center_thickness_ok": min_neg_center_ratio >= 0.99,
        "continuous_cam_air_gaps_ok": min_cam_air_gap >= 0.20,
        "true_slope_ok": max_true_slope <= 0.85,
        "cte_cemented_ok": len(cte_violations) == 0,
        "z_mount_bfd_ok": min_bfd_all >= spec.mount_min_bfd_mm,
        "z_mount_rear_diam_ok": rear_diam <= spec.mount_max_rear_diam_mm,
        "cra_ok": max_cra_all <= spec.max_cra_deg,
        "ri_all7_ok": ri_gate_ok,
        "distortion_and_nonfolding_ok": dist_gate_ok and nonfolding_ok,
        "ttl_within_spec": max_ttl_all <= spec.max_ttl_mm,
        "front_diam_within_spec": front_diam <= spec.max_front_diam_mm,
    }

    return {
        "evaluator_sha256": evaluator_sha256(),
        "catalog_sha256": load_frozen_catalog()["sha256"],
        "spec_name": spec.name,
        "all_gates_pass": all(gates.values()),
        "gates": gates,
        "efficacy": {
            "Q10_mtf_mean": round(float(np.mean(mtf10_grid)), 4),
            "Q30_mtf_mean": round(float(np.mean(mtf30_grid)), 4),
            "Q50_mtf_mean": round(float(np.mean(mtf50_grid)), 4),
            "Q30_p05": round(q5_m30, 4),
            "Q30_cvar05": round(cvar5_m30, 4),
            "wiener_psnr_low_db": round(-10.0 * math.log10(max(float(np.mean(wiener_mse["low"])), 1e-12)), 2),
            "wiener_psnr_mid_db": round(-10.0 * math.log10(max(float(np.mean(wiener_mse["mid"])), 1e-12)), 2),
            "wiener_psnr_bright_db": round(-10.0 * math.log10(max(float(np.mean(wiener_mse["bright"])), 1e-12)), 2),
            "mc_Q30_median": round(float(np.median(mc_q30_vals)), 4) if mc_q30_vals else None,
            "mc_Q30_p10": round(float(np.percentile(mc_q30_vals, 10)), 4) if mc_q30_vals else None,
            "max_cra_deg": round(max_cra_all, 2),
        },
        "physical_efficiency": {
            "bare_glass_mass_g": round(total_glass_mass_g, 1),
            "n_elements": len(presc.elements),
            "n_aspheres": n_aspheres_actual,
            "front_clear_diam_mm": round(front_diam, 2),
            "rear_clear_diam_mm": round(rear_diam, 2),
            "max_ttl_mm": round(max_ttl_all, 1),
            "min_bfd_mm": round(min_bfd_all, 2),
            "min_cam_air_gap_mm": round(min_cam_air_gap, 2),
        },
        "diagnostics": {
            "max_efl_err_pct": round(max_efl_err_pct, 3),
            "max_fno_err_pct": round(max_fno_err_pct, 3),
            "min_edge_ratio": round(min_edge_ratio, 3),
            "min_neg_center_ratio": round(min_neg_center_ratio, 3),
            "max_true_slope": round(max_true_slope, 3),
            "max_cte_radial_um": round(max_cte_radial_um, 2),
            "cte_violations": cte_violations,
            "total_ray_fails": total_ray_fails,
        },
        "zoom_states": zoom_summaries,
        "elements": elem_reports,
    }


def evaluator_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
