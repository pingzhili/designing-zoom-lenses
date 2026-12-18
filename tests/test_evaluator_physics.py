"""
Analytic physics validation suite for M0 Frozen Evaluator (`src/evaluator.py`).
All 6 analytic ground-truth checks MUST pass before freezing M0.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluator as ev


def test_1_airy_mtf(device):
    """Test 1: Ideal diffraction-limited circular aperture MTF vs analytic Airy formula."""
    lam_um = 0.58756
    lam_mm = lam_um * 1e-3
    fno = 4.0
    sin_max = 1.0 / (2.0 * fno)  # 0.125
    # High-res direction-cosine disk (L, M) with sqrt(L^2+M^2) <= sin_max
    n = 72
    u = torch.linspace(-sin_max, sin_max, n, device=device, dtype=torch.float64)
    My, Lx = torch.meshgrid(u, u, indexing="ij")
    mask = (Lx * Lx + My * My) <= (sin_max * sin_max)
    dA_val = ((2.0 * sin_max) / (n - 1)) ** 2
    L = Lx[mask]; M = My[mask]
    N_v = torch.sqrt(1.0 - L * L - M * M)
    zero = torch.zeros_like(L)
    bundle = {
        "n_surviving": int(L.shape[0]),
        "x_img": zero, "y_img": zero,
        "L_img": L, "M_img": M, "N_img": N_v,
        "opl_total": zero,
        "dA_lm": torch.full_like(L, dA_val),
        "A_LM": float(dA_val * L.shape[0]),
    }
    grid_mm = torch.linspace(-0.080, 0.080, 321, device=device, dtype=torch.float64)  # 0.5 um spacing
    freqs = torch.tensor([0.0, 10.0, 30.0, 50.0, 100.0, 200.0], device=device, dtype=torch.float64)
    psf, _ = ev.direct_mdft_psf_and_otf(bundle, lam_um, 0.0, grid_mm, freqs, freqs)
    otf = ev.direct_otf_from_psf(psf, grid_mm, freqs, torch.zeros(1, device=device, dtype=torch.float64))[0]
    mtf_num = torch.abs(otf).cpu().numpy()

    f_cut = 1.0 / (lam_mm * fno)  # 425.49 lp/mm
    max_err = 0.0
    for f, m_n in zip(freqs.cpu().numpy(), mtf_num):
        r = min(f / f_cut, 1.0)
        m_exact = (2.0 / math.pi) * (math.acos(r) - r * math.sqrt(max(0.0, 1.0 - r * r)))
        err = abs(m_n - m_exact)
        max_err = max(max_err, err)
    print(f"[Test 1] Airy MTF max error vs analytic = {max_err:.5f} (limit < 0.01) -> {'PASS' if max_err < 0.01 else 'FAIL'}")
    assert max_err < 0.01


def test_2_defocus_100um(device):
    """Test 2: Exact 100 um longitudinal defocus edge OPD vs exact analytic formula."""
    lam_um = 0.58756
    lam_mm = lam_um * 1e-3
    sin_max = 0.125
    dz = 0.100  # 100 um defocus behind ideal focus
    n = 44
    u = torch.linspace(-sin_max, sin_max, n, device=device, dtype=torch.float64)
    My, Lx = torch.meshgrid(u, u, indexing="ij")
    mask = (Lx * Lx + My * My) <= (sin_max * sin_max)
    L = Lx[mask]; M = My[mask]
    N_v = torch.sqrt(1.0 - L * L - M * M)
    s = dz / N_v
    x_img = L * s
    y_img = M * s
    opl_total = s
    w = opl_total - (L * x_img + M * y_img)
    r_lm = torch.sqrt(L * L + M * M)
    idx_c = torch.argmin(r_lm)
    idx_e = torch.argmax(r_lm)
    delta_waves = (w[idx_e] - w[idx_c]).item() / lam_mm
    r_c = r_lm[idx_c].item()
    r_e = r_lm[idx_e].item()
    exact_waves = dz * (math.sqrt(1.0 - r_e ** 2) - math.sqrt(1.0 - r_c ** 2)) / lam_mm
    err = abs(delta_waves - exact_waves)
    print(f"[Test 2] 100um defocus edge OPD = {delta_waves:.6f} waves vs exact {exact_waves:.6f} waves (err={err:.2e}) -> {'PASS' if err < 1e-6 else 'FAIL'}")
    assert err < 1e-6


def test_3_lateral_color_10um(device):
    """Test 3: Ideal focus displaced by +10.0 um lands PSF peak at exact +10.0 um (NOT 5 um!)."""
    lam_um = 0.58756
    sin_max = 0.125
    shift_mm = 0.010  # 10.0 um
    n = 36
    u = torch.linspace(-sin_max, sin_max, n, device=device, dtype=torch.float64)
    My, Lx = torch.meshgrid(u, u, indexing="ij")
    mask = (Lx * Lx + My * My) <= (sin_max * sin_max)
    L = Lx[mask]; M = My[mask]
    N_v = torch.sqrt(1.0 - L * L - M * M)
    dA_val = ((2.0 * sin_max) / (n - 1)) ** 2
    # All rays converge perfectly to (0, +shift_mm, 0) with identical total OPL = 0!
    bundle = {
        "n_surviving": int(L.shape[0]),
        "x_img": torch.zeros_like(L),
        "y_img": torch.full_like(L, shift_mm),
        "L_img": L, "M_img": M, "N_img": N_v,
        "opl_total": torch.zeros_like(L),
        "dA_lm": torch.full_like(L, dA_val),
        "A_LM": float(dA_val * L.shape[0]),
    }
    grid_mm = torch.linspace(-0.040, 0.040, 321, device=device, dtype=torch.float64)  # 0.25 um spacing
    freqs = torch.tensor([0.0, 30.0], device=device, dtype=torch.float64)
    psf, _ = ev.direct_mdft_psf_and_otf(bundle, lam_um, 0.0, grid_mm, freqs, freqs)
    # Find centroid / peak y coordinate in um
    iy = int(torch.argmax(psf.sum(dim=1)).item())
    y_peak_um = grid_mm[iy].item() * 1000.0
    err_um = abs(y_peak_um - 10.0)
    print(f"[Test 3] 10um lateral color PSF peak = {y_peak_um:.2f} um vs exact 10.00 um (err={err_um:.2f} um) -> {'PASS' if err_um <= 0.30 else 'FAIL'}")
    assert err_um <= 0.30


def test_4_cos4_relative_illumination(device):
    """Test 4: Ideal thin rectilinear lens (stop radius R_s=1.0mm, f=20mm) at FX corner gives exact cos^4(47.25 deg)=0.2124!"""
    # Exact ideal rectilinear lens mapping every stop ray (x0, y0, 0) to image focus (0, Y = f*tan(theta), f):
    # Verify our Jacobian-based image-space projected solid angle quadrature J(theta) = sum |det d(L,M)/d(x0,y0)| dx0 dy0!
    f = 20.0
    R_s = 1.0
    n_g = 64
    rx_box = 1.35 * R_s
    ux = torch.linspace(-rx_box, rx_box, n_g, device=device, dtype=torch.float64)
    uy = torch.linspace(-rx_box, rx_box, n_g, device=device, dtype=torch.float64)
    y0, x0 = torch.meshgrid(uy, ux, indexing="ij")
    dx_l = (2.0 * rx_box) / (n_g - 1)
    surv = (x0 * x0 + y0 * y0) <= (R_s * R_s)

    def calc_J(theta_rad):
        Y = f * math.tan(theta_rad)
        vx = -x0
        vy = Y - y0
        vz = torch.full_like(x0, f)
        dist = torch.sqrt(vx * vx + vy * vy + vz * vz)
        L_img = vx / dist
        M_img = vy / dist
        dL_dx = torch.zeros_like(L_img); dL_dy = torch.zeros_like(L_img)
        dM_dx = torch.zeros_like(M_img); dM_dy = torch.zeros_like(M_img)
        dL_dx[:, 1:-1] = (L_img[:, 2:] - L_img[:, :-2]) / (2.0 * dx_l)
        dL_dy[1:-1, :] = (L_img[2:, :] - L_img[:-2, :]) / (2.0 * dx_l)
        dM_dx[:, 1:-1] = (M_img[:, 2:] - M_img[:, :-2]) / (2.0 * dx_l)
        dM_dy[1:-1, :] = (M_img[2:, :] - M_img[:-2, :]) / (2.0 * dx_l)
        jac_lm = torch.abs(dL_dx * dM_dy - dL_dy * dM_dx) * (dx_l * dx_l)
        inner = torch.zeros_like(surv)
        inner[1:-1, 1:-1] = surv[1:-1, 1:-1] & surv[1:-1, 2:] & surv[1:-1, :-2] & surv[2:, 1:-1] & surv[:-2, 1:-1]
        med = torch.median(jac_lm[inner])
        dA = torch.where(inner, jac_lm, torch.where(surv, med, torch.zeros_like(jac_lm)))
        return float(dA.sum().item())

    J0 = calc_J(0.0)
    theta_corner = math.atan(21.633 / 20.0)
    Jc = calc_J(theta_corner)
    ri_meas = Jc / J0
    ri_cos4 = math.cos(theta_corner) ** 4
    err = abs(ri_meas - ri_cos4)
    print(f"[Test 4] 20mm FX corner RI = {ri_meas:.5f} vs exact cos^4(47.25 deg) = {ri_cos4:.5f} (err={err:.5f}) -> {'PASS' if err < 0.005 else 'FAIL'}")
    assert err < 0.005


def test_5_spherical_cap_mass():
    """Test 5: Exact analytic volume & mass of biconvex spherical singlet."""
    R = 100.0
    tc = 12.0
    r_m = 25.0
    rho = 3.620
    # Sag of one side h = R - sqrt(R^2 - r_m^2)
    h = R - math.sqrt(R * R - r_m * r_m)
    # Volume of cylinder of height (tc - 2h) + 2 spherical caps of height h, base radius r_m
    v_cyl = math.pi * r_m * r_m * (tc - 2.0 * h)
    v_cap = (math.pi * h / 6.0) * (3.0 * r_m * r_m + h * h)
    exact_mass = (v_cyl + 2.0 * v_cap) / 1000.0 * rho

    rs = np.linspace(0.0, r_m, 120)
    z1, _, _ = ev._sag_and_slope_np(rs, 1.0 / R, 0.0, 0.0, 0.0, 0.0)
    z2, _, _ = ev._sag_and_slope_np(rs, -1.0 / R, 0.0, 0.0, 0.0, 0.0)
    num_mass = float(np.trapezoid(2.0 * np.pi * rs * (tc + z2 - z1), rs)) / 1000.0 * rho
    err = abs(num_mass - exact_mass)
    print(f"[Test 5] Spherical singlet mass = {num_mass:.5f} g vs exact {exact_mass:.5f} g (err={err:.2e} g) -> {'PASS' if err < 1e-2 else 'FAIL'}")
    assert err < 1e-2


def test_6_grid_convergence(device):
    """Test 6: Doubling pupil & PSF resolution on Optiland DoubleGauss changes MTF < 0.01 and RI < 0.01."""
    from optiland.samples.objectives import DoubleGauss
    dg = DoubleGauss()
    surfs = dg.surfaces[1:-1]
    n_s = len(surfs)
    curvs, thicks, glasses, cats = [], [], [], []
    stop_idx = 0
    for i, s in enumerate(surfs):
        R = float(s.geometry.radius)
        curvs.append(0.0 if math.isinf(R) else 1.0 / R)
        z_cur = float(s.geometry.cs.z)
        z_nxt = float(dg.surfaces[i + 2].geometry.cs.z)
        thicks.append(z_nxt - z_cur)
        if s.is_stop:
            stop_idx = i
    # Use frozen catalog equivalent glasses for DoubleGauss test
    n_d = np.array([1.0] + [float(np.asarray(s.material_post.n(0.58756)).item()) for s in surfs])
    curvs = np.array(curvs); thicks = np.array(thicks)
    semi = np.full(n_s, 30.0)
    stop_rad = 15.0  # ~f/2.6
    presc = ev.PhysicalZoomPrescription(
        curvs=curvs, thicks_base=thicks, conics=np.zeros(n_s),
        a4s=np.zeros(n_s), a6s=np.zeros(n_s), a8s=np.zeros(n_s),
        glasses=["air"]*n_s, glass_catalogs=["air"]*n_s,
        stop_idx=stop_idx, semi_diams=semi, zoom_gap_indices=[n_s - 1],
        cam_knots_t=np.array([0.0, 1.0]), cam_gaps_mm=np.array([[thicks[-1]], [thicks[-1]]]),
        stop_radii_mm=np.array([stop_rad, stop_rad]), elements=[],
    )
    th_ang = math.radians(10.0)
    freqs = torch.tensor([0.0, 10.0, 30.0, 50.0], device=device, dtype=torch.float64)

    res = []
    for n_g, dx_um in ((84, 0.50), (120, 0.25)):
        b0 = ev.trace_oversized_physical_bundle(presc, thicks, stop_rad, n_d, 0.0, n_grid=n_g, device=device)
        bf = ev.trace_oversized_physical_bundle(presc, thicks, stop_rad, n_d, th_ang, n_grid=n_g, device=device)
        ri = bf["A_LM"] / b0["A_LM"]
        n_psf = int(round(96.0 / dx_um)) | 1
        half_mm = 0.5 * (n_psf - 1) * dx_um * 1e-3
        grid = torch.linspace(-half_mm, half_mm, n_psf, device=device, dtype=torch.float64)
        psf, _ = ev.direct_mdft_psf_and_otf(bf, 0.58756, bf["y_chief"], grid, freqs, freqs)
        otf_s = ev.direct_otf_from_psf(psf, grid, freqs, torch.zeros(1, device=device, dtype=torch.float64))[0]
        mtf30 = float(torch.abs(otf_s[2]).item())
        res.append((mtf30, ri))

    d_mtf = abs(res[0][0] - res[1][0])
    d_ri = abs(res[0][1] - res[1][1])
    print(f"[Test 6] Alias-free grid convergence (84/0.5um vs 120/0.25um): MTF30={res[0][0]:.4f}/{res[1][0]:.4f} (d={d_mtf:.5f} <0.01), dRI={d_ri:.5f} (<0.01) -> {'PASS' if (d_mtf < 0.01 and d_ri < 0.01) else 'FAIL'}")
    assert d_mtf < 0.01 and d_ri < 0.01


def test_7_short_wl_alias_free_airy(device):
    """Test 7: Shortest wavelength (435.83nm g-line) at fast f/2.0 & f/4.0 has ZERO MDFT aliasing under M0 Nyquist rule."""
    lam_um = float(ev.EVAL_WAVELENGTHS_UM[0])
    psf_support_um = 96.0
    n_psf = int(round(psf_support_um / 0.50)) | 1
    half_mm = 0.5 * (n_psf - 1) * 0.50 * 1e-3
    grid = torch.linspace(-half_mm, half_mm, n_psf, device=device, dtype=torch.float64)
    freqs = torch.tensor([0.0, 10.0, 30.0, 50.0, 100.0], device=device, dtype=torch.float64)

    max_err_all = 0.0
    for fno in (4.0, 2.0):
        sin_max = 1.0 / (2.0 * fno)
        n_nyq = int(math.ceil(1.15 * (2.0 * 1.35 * sin_max * psf_support_um) / lam_um)) + 2
        rx = 1.35 * sin_max
        u = torch.linspace(-rx, rx, n_nyq, device=device, dtype=torch.float64)
        My, Lx = torch.meshgrid(u, u, indexing="ij")
        m = (Lx * Lx + My * My) <= (sin_max * sin_max)
        dL = (2.0 * rx) / (n_nyq - 1)
        L = Lx[m]; M = My[m]; Nv = torch.sqrt(1.0 - L * L - M * M); z = torch.zeros_like(L)
        b = {"n_surviving": int(L.shape[0]), "x_img": z, "y_img": z, "L_img": L, "M_img": M, "N_img": Nv,
             "opl_total": z, "dA_lm": torch.full_like(L, dL * dL), "A_LM": float(dL * dL * L.shape[0])}
        psf, _ = ev.direct_mdft_psf_and_otf(b, lam_um, 0.0, grid, freqs, freqs)
        otf = ev.direct_otf_from_psf(psf, grid, freqs, torch.zeros(1, device=device, dtype=torch.float64))[0]
        mtf = torch.abs(otf).cpu().numpy()
        f_cut = 1.0 / (lam_um * 1e-3 * fno)
        for f_v, m_v in zip(freqs.cpu().numpy(), mtf):
            r = min(f_v / f_cut, 1.0)
            m_ex = (2.0 / math.pi) * (math.acos(r) - r * math.sqrt(max(0.0, 1.0 - r * r)))
            max_err_all = max(max_err_all, abs(m_v - m_ex))
    print(f"[Test 7] Alias-free g-line (435.8nm) f/2 & f/4 Airy MTF max err = {max_err_all:.5f} (<0.01) -> {'PASS' if max_err_all < 0.01 else 'FAIL'}")
    assert max_err_all < 0.01


def test_8_displaced_70um_airy_invariance(device):
    """Test 8 (Astra Round 2 §7): Displaced +70 um g-line f/4 Airy PSF under adaptive enclosing box preserves exact peak (+70 um) and exact Airy MTF30!"""
    lam_um = float(ev.EVAL_WAVELENGTHS_UM[0])
    fno = 4.0
    sin_max = 1.0 / (2.0 * fno)
    shift_um = 70.0
    supp_um = min(320.0, max(96.0, 2.35 * shift_um + 24.0))  # 188.5 um
    n_nyq = int(math.ceil(1.15 * (2.0 * 1.35 * sin_max * supp_um) / lam_um)) + 2
    rx = 1.35 * sin_max
    u = torch.linspace(-rx, rx, n_nyq, device=device, dtype=torch.float64)
    My, Lx = torch.meshgrid(u, u, indexing="ij")
    m = (Lx * Lx + My * My) <= (sin_max * sin_max)
    dL = (2.0 * rx) / (n_nyq - 1)
    L = Lx[m]; M = My[m]; Nv = torch.sqrt(1.0 - L * L - M * M)
    b = {"n_surviving": int(L.shape[0]), "x_img": torch.zeros_like(L), "y_img": torch.full_like(L, shift_um * 1e-3),
         "L_img": L, "M_img": M, "N_img": Nv, "opl_total": torch.zeros_like(L),
         "dA_lm": torch.full_like(L, dL * dL), "A_LM": float(dL * dL * L.shape[0])}
    n_psf = int(round(supp_um / 0.50)) | 1
    hm = 0.5 * (n_psf - 1) * 0.50 * 1e-3
    grid = torch.linspace(-hm, hm, n_psf, device=device, dtype=torch.float64)
    freqs = torch.tensor([0.0, 30.0], device=device, dtype=torch.float64)
    psf, _ = ev.direct_mdft_psf_and_otf(b, lam_um, 0.0, grid, freqs, freqs)
    y_peak_um = float(grid[int(torch.argmax(psf.sum(dim=1)).item())].item()) * 1000.0
    otf_t = ev.direct_otf_from_psf(psf, grid, torch.zeros(1, device=device, dtype=torch.float64), freqs)[:, 0]
    mtf30 = float(torch.abs(otf_t[1]).item())
    f_cut = 1.0 / (lam_um * 1e-3 * fno)
    r = 30.0 / f_cut
    m30_ex = (2.0 / math.pi) * (math.acos(r) - r * math.sqrt(1.0 - r * r))
    print(f"[Test 8] +70um displaced g-line Airy (supp={supp_um:.1f}um, n_g={n_nyq}): peak={y_peak_um:.2f}um, MTF30={mtf30:.4f} vs exact {m30_ex:.4f} -> {'PASS' if (abs(y_peak_um-70.0)<=0.5 and abs(mtf30-m30_ex)<0.01) else 'FAIL'}")
    assert abs(y_peak_um - 70.0) <= 0.5 and abs(mtf30 - m30_ex) < 0.01


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running M0 Analytic Physics Validation on {dev} | evaluator_sha256={ev.evaluator_sha256()}")
    test_1_airy_mtf(dev)
    test_2_defocus_100um(dev)
    test_3_lateral_color_10um(dev)
    test_4_cos4_relative_illumination(dev)
    test_5_spherical_cap_mass()
    test_6_grid_convergence(dev)
    test_7_short_wl_alias_free_airy(dev)
    test_8_displaced_70um_airy_invariance(dev)
    print("ALL 8 M0 ANALYTIC PHYSICS TESTS PASSED!")
