"""Small, data-independent CPU checks for zoom co-design and restoration."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import codesign_gpu as cg
from evaluator import paraxial_abcd_np


def _singlet():
    spec = cg.ZoomSpec("smoke", (49.8, 49.9, 50., 50.1), (10.,) * 4,
                       sensor_half_diag_mm=4., max_aspheres=1)
    # A singlet followed by an internal stop and a plane-parallel cover glass.
    z = np.zeros(5)
    lens = cg.PhysicalZoomPrescription(
        curvs=np.array([.0195, -.0195, 0., 0., 0.]), thicks_base=np.array([4., 2., 1.2, 2., 0.]),
        conics=np.array([-.1, 0., 0., 0., 0.]), a4s=z.copy(), a6s=z.copy(), a8s=z.copy(),
        glasses=["N-BK7", "air", "air", "N-BK7", "air"], glass_catalogs=["schott", "air", "air", "schott", "air"],
        stop_idx=2, semi_diams=np.array([4., 4., 3., 4., 4.]), zoom_gap_indices=[4],
        cam_knots_t=np.linspace(0, 1, 4), cam_gaps_mm=np.linspace(43.5, 43.8, 4)[:, None],
        stop_radii_mm=np.full(4, 2.3), elements=[(0, 1, 0), (3, 4, 1)])
    return lens, spec


def _two_group():
    """Power the rear element and derive the targets independently of the solve."""
    lens, spec = _singlet()
    c = np.array([.012, -.012, 0., .008, -.008])
    n_d = cg.build_7wl_n_table(lens)[0][:, 4]
    gaps = np.linspace(3., 6., 4)
    f, bfd = np.array([
        paraxial_abcd_np(c, [4., g, 1.2, 2., 0.], n_d, lens.stop_idx)[:2] for g in gaps
    ]).T
    # Start off the exact EFL solution and slightly out of focus.
    lens = replace(lens, curvs=c, thicks_base=np.array([4., 0., 1.2, 2., 0.]),
                   zoom_gap_indices=[1, 4], cam_gaps_mm=np.stack([gaps, bfd], axis=1) + .1)
    return lens, replace(spec, f_anchors_mm=tuple(f))


def test_efl_elimination():
    lens, spec = _two_group()
    n_d = torch.from_numpy(cg.build_7wl_n_table(lens)[0][:, 4])
    c = torch.from_numpy(lens.curvs).requires_grad_()
    th = torch.from_numpy(lens.thicks_base).repeat(4, 1)
    th[:, lens.zoom_gap_indices] = torch.from_numpy(lens.cam_gaps_mm)
    th.requires_grad_()
    targets = torch.tensor(spec.f_anchors_mm, dtype=torch.float64)

    def solve(curvs, thickness):
        return cg._efl_gap(curvs, thickness, n_d, 1, targets)[0]

    solved = solve(c, th)
    torch.testing.assert_close(solved, th[:, 1] - .1, atol=1e-11, rtol=0.)
    assert torch.autograd.gradcheck(solve, (c, th), eps=1e-7)
    dc, dt = torch.autograd.grad(solved.sum(), (c, th))
    assert dc.norm() > 0 and dt[:, [0, 2, 3]].norm() > 0
    assert (dt[:, [1, 4]] == 0).all()
    print("Exact EFL gap and derivatives agree with independent targets and finite differences.")


def test_polish():
    lens, spec = _two_group()
    n_d = cg.build_7wl_n_table(lens)[0][:, 4]
    budgets = []
    for merit in ("poly_mtf", "wiener_2d"):
        out, info = cg.polish_diffraction_gpu(lens, spec, merit, device=torch.device("cpu"), steps=2)
        assert np.isfinite(info["best_loss"])
        assert info["polish_constraints_met"] and 0 < info["best_step"] <= 2, (merit, info)
        assert info["delta_curv_l2"] == np.linalg.norm(out.curvs - lens.curvs) > 0
        for gaps, target in zip(out.cam_gaps_mm, spec.f_anchors_mm):
            th = out.thicks_base.copy()
            th[out.zoom_gap_indices] = gaps
            efl = paraxial_abcd_np(out.curvs, th, n_d, out.stop_idx)[0]
            np.testing.assert_allclose(efl, target, rtol=1e-12)
        assert len(info["grad_norms"]) == 2
        for norms in info["grad_norms"]:
            for name in ("curvs", "thicks_base", "cam_gaps", "q_asph", "conics"):
                assert np.isfinite(norms[name]) and norms[name] > 0, (merit, name, norms)
        for name in ("curvs", "thicks_base", "cam_gaps_mm", "a4s", "a6s", "a8s", "conics"):
            values = getattr(out, name)
            assert np.isfinite(values).all() and np.any(values != getattr(lens, name)), (merit, name)
        np.testing.assert_array_equal(out.thicks_base[[1, 4]], lens.thicks_base[[1, 4]])
        assert 2 <= out.thicks_base[0] <= 24 and .8 <= out.thicks_base[2] <= 18
        assert out.a4s[1] == out.a4s[2] == 0.
        budgets.append(info["ray_intersections"])
        print(f"{merit} passed, best step {info['best_step']}, curvature change {info['delta_curv_l2']:.4g}, "
              f"loss {info['best_loss']:.6f}, {info['wall_time_s']} s")
    n = cg._pupil_size(110., min(spec.fno_anchors))
    per_field = 7 * 9 * (lens.stop_idx + 1) + (1 + 7 * n * n) * len(lens.curvs)
    assert budgets[0] == budgets[1] == 3 * len(lens.cam_knots_t) * 4 * per_field


def test_sensor_only_gap():
    lens, spec = _singlet()
    out, info = cg.polish_diffraction_gpu(lens, spec, device=torch.device("cpu"), steps=1)
    assert info["polish_constraints_met"] and info["best_step"] == 1
    assert np.any(out.cam_gaps_mm != lens.cam_gaps_mm)


def test_mdft_parseval():
    # The shortest wavelength's quadrature replicas are 152 um apart, beyond
    # the 75 um displacement plus the 55 um sensor half-width.
    u = torch.linspace(-.125, .125, 88, dtype=torch.float64)
    M, L = torch.meshgrid(u, u, indexing="ij")
    disk = L.square() + M.square() <= .125**2
    L, M = L[disk], M[disk]
    area = torch.full_like(L, (u[1] - u[0]).square())
    grid = torch.linspace(-.055, .055, 129, dtype=torch.float64)
    lam = torch.from_numpy(cg.EVAL_WAVELENGTHS_UM[[0, 4]]) * 1e-3
    k = (2 * np.pi / lam)[:, None]
    opd = torch.stack([torch.zeros_like(L), -.075 * L])[:, None, :]
    psf_w = cg._mdft(opd, L, M, area, k, grid, False)
    fraction = psf_w.sum((-2, -1)) / area.sum()
    assert ((fraction[0] - 1).abs() < .01).all(), fraction
    assert ((0 < fraction[1]) & (fraction[1] < .05)).all(), fraction

    weights = torch.tensor([[.2, .8], [.4, .6], [.7, .3], [.5, .5]], dtype=grid.dtype)
    transmission = grid.new_tensor([.6, 1.])
    area_w = (area.sum() * transmission).expand(2, 2)
    psf = cg._polychromatic_psf(psf_w * transmission[:, None, None], area_w, weights)
    dc = ((fraction * transmission) @ weights.T) / (weights @ transmission)
    torch.testing.assert_close(psf.sum((-2, -1)), dc)
    # Equal shape, lower captured energy must worsen every photon regime.
    mse = cg._wiener_mse(psf[:1, :3] * grid.new_tensor([1., .5])[:, None, None, None],
                         area_w[:, 1], grid, .0044)
    assert (mse[1] > mse[0]).all()
    print(f"Airy energy fractions, centered and displaced: {fraction.tolist()}")


def test_mdft_precision():
    torch.manual_seed(7)
    rays = torch.randn(4, 64, dtype=torch.float64)
    args = [v.requires_grad_() for v in (
        120 + .003 * rays[0], .08 * rays[1], .1 * rays[2], .001 * rays[3].abs())]
    grid = torch.linspace(-.030, .030, 17, dtype=torch.float64)
    k = torch.tensor([2 * np.pi / .00043583], dtype=torch.float64)
    weight = torch.randn(17, 17, dtype=torch.float64)

    def evaluate(mixed):
        psf = cg._mdft(*args, k, grid, mixed)
        return (psf, *torch.autograd.grad((psf * weight).sum(), args))

    for mixed, reference in zip(evaluate(True), evaluate(False)):
        assert mixed.dtype == torch.float64
        assert torch.isfinite(mixed).all() and reference.norm() > 0
        assert (mixed - reference).norm() / reference.norm() < 1e-5
    print("Mixed MDFT power and gradients agree with complex128.")


def test_restoration():
    torch.manual_seed(42)
    gt = torch.from_numpy(np.stack([cg.generate_slanted_edge_target(), cg.generate_dead_leaves_target()]))
    psf = torch.tensor([1., 4., 6., 4., 1.]) / 16
    psf = torch.outer(psf, psf).expand(2, 3, 5, 5)
    tp, photons = torch.tensor([.8, .6]), torch.full((2,), 1000.)
    raw, dm = cg.simulate_bayer_observation(gt, psf, tp, photons)
    wiener = cg.classical_wiener_restore(dm, psf, photons, tp)
    with torch.no_grad():
        restored = cg.ZoomCondRestorer(base_ch=8).eval()(raw, dm, wiener, torch.zeros(2, 4))
    assert raw.shape == (2, 1, 128, 128)
    for t in (raw, dm, wiener, restored):
        assert torch.isfinite(t).all() and 0 <= t.min() < t.max() <= 1.5
    assert dm.shape == wiener.shape == restored.shape == gt.shape
    mtf = cg.measure_slanted_edge_mtf50(restored[0].numpy())
    acu = cg.measure_dead_leaves_acutance(gt[1].numpy(), restored[1].numpy())
    assert 0 < mtf < .5 / .0044 and 0 < acu <= 1
    print(f"Restoration passed, MTF50 {mtf:.2f} lp/mm, acutance {acu:.4f}")


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_mdft_parseval()
    test_efl_elimination()
    test_polish()
    test_sensor_only_gap()
    test_mdft_precision()
    test_restoration()
    print("All CPU smoke tests passed.")
