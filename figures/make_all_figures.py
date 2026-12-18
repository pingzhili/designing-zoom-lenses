"""Render zoom research figures from experiment checkpoints with NumPy, Pillow and Matplotlib."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import NullLocator
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DATA = ROOT / "results"
PAPER, INK, GRAY = "#FAF9F5", "#1D1D1F", "#6C6B67"
COOL, WARM, ROSE = "#D4E2DF", "#EED4CB", "#C46586"
SAGE, BLUE = "#788D5D", "#689BCC"
DEV = "dev_24_70_f4"
COMPACT = DEV + "_compact10"
BASE, POLY, JOINT = "base_optical", "poly_mtf", "wiener_2d"
STAGES = ("m5_kodak", "m3_pilot")
METHODS = {
    "Ours_EESB_LM": "Full solver",
    "Abl_NoExactElim": "No analytic EFL",
    "Abl_NoSmoothBarrier": "No smooth/staged",
    "Abl_NoQRAsph": "No orthogonal asph.",
    "Abl_NoGlassCont": "No glass relaxation",
    "B1_MultiStart_DLS": "Baseline LS",
    "B2_CMA_ES": "CMA-ES",
    "B3_Yang24_AdamW_Curr": "AdamW repro (s0)",
    "B4_ZED_DE_Local": "DE + local polish",
}
PROBES = ("slanted_edge_mtf50_lpmm", "dead_leaves_acutance", "flat_field_noise_gain")
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlepad": 14,
    "axes.facecolor": PAPER,
    "figure.facecolor": PAPER,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRAY,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "legend.fontsize": 9,
}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def save(fig, name):
    # Empty metadata alone leaves Matplotlib's default PDF producer and date.
    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        facecolor=PAPER,
        metadata={},
        pil_kwargs={"pnginfo": None},
    )
    fig.savefig(
        OUT / f"{name}.pdf",
        dpi=300,
        facecolor=PAPER,
        metadata=dict.fromkeys(("Creator", "Producer", "CreationDate")),
    )
    plt.close(fig)
    print(f"Wrote {name}.png and .pdf")


def bars(ax, title, xlabel, rows, log=False):
    labels, values, notes, colors = zip(*rows)
    left = 1 if log else 0
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    ax.barh(
        labels,
        np.array(values) - left,
        left=left,
        height=0.56,
        color=colors,
        edgecolor="none",
    )
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_xlim(left, max(values) * (3.6 if log else 1.35))
    for i, (x, note) in enumerate(zip(values, notes)):
        ax.annotate(
            note,
            (x, i),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel, labelpad=9)


def solver_rows(data):
    if data.get("spec", DEV) != DEV:
        return []
    rows = []
    for method, label in METHODS.items():
        runs = [
            r
            for r in data.get("results", [])
            if r["method"] == method and r["efficacy"]["Q30_mtf_mean"] is not None
        ]
        if not runs:
            continue
        # Select a real median-ranked run so the gate count belongs to that same design.
        runs.sort(key=lambda r: (r["efficacy"]["Q30_mtf_mean"], r["seed"]))
        run = runs[(len(runs) - 1) // 2]
        gates = run["gates"]
        color = (
            ROSE
            if method.startswith("Ours")
            else WARM
            if method.startswith("Abl")
            else COOL
        )
        rows.append(
            (
                label,
                run["efficacy"]["Q30_mtf_mean"],
                f"{sum(gates.values())}/{len(gates)}",
                color,
            )
        )
    return rows


def accel():
    bench = read(DATA / "acceleration_bench.json")
    rows = solver_rows(read(DATA / "m1_m2_dev.json"))
    if not bench and not rows:
        print("Skipping figure 2 (no benchmark or solver runs)")
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    fig.subplots_adjust(left=0.135, right=0.975, wspace=0.72, bottom=0.17, top=0.85)
    if rows:
        bars(
            a,
            "A   24–70 mm f/4 solvers and ablations",
            "Q30 contrast (checks passed)",
            rows,
        )
    elif bench:
        print("No solver runs. Showing measured trace times in panel A.")
        trace = bench["tracing"]
        timings = []
        for key, label in [
            ("eager", "Eager"),
            ("newton", "Newton"),
            ("citardauq", "Citardauq"),
            ("simd", "SIMD"),
        ]:
            if key in trace:
                t = trace[key]["ms_eval"]
                timings.append((label, t, f"{t:.2f}", WARM if key == "simd" else COOL))
        bars(a, "A   Ray-tracing time", "Time per evaluation (ms)", timings)
    if bench:
        trace = bench["tracing"]
        speed = [
            (
                "Ray-trace SIMD (vs PyTorch)",
                trace["eager"]["ms_eval"] / trace["simd"]["ms_eval"],
                COOL,
            ),
            (
                "Ray-trace SIMD (vs Newton)",
                trace["newton"]["ms_eval"] / trace["simd"]["ms_eval"],
                COOL,
            ),
            ("Parallel Jacobian", bench["solver"]["parallel_speedup"], COOL),
        ]
        speed.extend(
            ("16-worker scaling", r["speedup"], COOL)
            for r in bench["scaling"]
            if r["workers"] == 16
        )
        for key, label in [
            ("mdft", "Mixed-precision GPU wave"),
        ]:
            if bench.get(key, {}).get("speedup"):
                speed.append((label, bench[key]["speedup"], WARM))
        bars(
            b,
            "B   CPU and GPU acceleration",
            "Speedup (×, log scale)",
            [(k, v, f"{v:.1f}×", c) for k, v, c in speed],
            True,
        )
    else:
        b.remove()
        a.set_position([0.27, 0.17, 0.54, 0.68])
    save(fig, "fig2_solver_and_accel")


def pooled_ci(samples):
    """Bootstrap seed-image pairs in the MSE domain, matching the runner's pooled metric."""
    mse = 10 ** (-np.asarray(samples, dtype=float).ravel() / 10)
    rng = np.random.default_rng(2026)
    means = np.concatenate(
        [rng.choice(mse, (100, len(mse))).mean(axis=1) for _ in range(100)]
    )
    return -10 * np.log10(mse.mean()), np.quantile(
        -10 * np.log10(means), [0.025, 0.975]
    )


def frontier():
    # Never pool different test sets or compare unpaired branch observations.
    for stage in STAGES:
        specs = read(DATA / f"{stage}.json").get("specs", {})
        groups = []
        for spec in (COMPACT, DEV):
            runs = specs.get(spec, {}).get("rows", [])
            for optical in (POLY, BASE, "base"):
                paired = [
                    r
                    for r in runs
                    if {optical, JOINT} <= r.get("restoration", {}).keys()
                ]
                if paired:
                    groups.append((paired, optical))
                    break
        if groups:
            break
    else:
        print("Skipping figure 3 (no paired restoration scores)")
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.25, top=0.85, wspace=0.32)
    regimes = [
        ("low", "100 e⁻", "o"),
        ("mid", "1,000 e⁻", "s"),
        ("bright", "10,000 e⁻", "^"),
    ]
    positions = []
    labels = []
    group_ticks = []
    group_names = []
    for j, (runs, optical) in enumerate(groups):
        mass_ref = np.mean([r["m0"][optical]["physical_efficiency"]["bare_glass_mass_g"] for r in runs])
        n_el = runs[0]["m0"][optical]["physical_efficiency"]["n_elements"]
        group_ticks.append(j)
        group_names.append(f"{n_el}-element\n({mass_ref:.0f} g)")
        for bi, (branch, color, offset) in enumerate([(optical, BLUE, -0.14), (JOINT, ROSE, 0.14)]):
            x_pos = j + offset
            n = n_el
            for regime, _, marker in regimes:
                scores = [
                    r["restoration"][branch]["regimes"][regime]["per_img_psnr_net"]
                    for r in runs
                ]
                y, (lo, hi) = pooled_ci(scores)
                a.vlines(x_pos, lo, hi, color=color, lw=1.6)
                a.plot([x_pos, x_pos], [lo, hi], "_", color=color, ms=8)
                a.plot(x_pos, y, marker, color=color, ms=6)
        positions.extend(3.5 * j + np.arange(3))
        labels.extend(
            [f"{metric}\n{n} el." for metric in ("MTF50", "Texture", "Noise gain")]
        )
        for k, key in enumerate(PROBES):
            ref, val = [
                np.mean([r["restoration"][branch][key] for r in runs])
                for branch in (optical, JOINT)
            ]
            if ref > 0:
                b.bar(
                    3.5 * j + k + np.array([-0.18, 0.18]),
                    [1, val / ref],
                    width=0.33,
                    color=[COOL, WARM],
                    edgecolor="none",
                )
                b.annotate(
                    f"{val / ref:.2f}",
                    (3.5 * j + k + 0.18, val / ref),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
    a.set_xticks(group_ticks, group_names)
    a.set_xlim(-0.55, len(group_ticks) - 0.45)
    a.margins(y=0.12)
    a.set_title("A   Simulated Kodak reconstruction")
    a.set(xlabel="Lens design (bare-glass mass)", ylabel="PSNR (dB) with 95% bootstrap CI")
    a.legend(
        handles=[
            Line2D([], [], marker=m, color=GRAY, ls="", label=s) for _, s, m in regimes
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        handlelength=1,
    )
    b.set_title("B   Sharpness, texture, and noise")
    b.set_xticks(positions, labels, fontsize=9)
    b.set_ylabel("Ratio to MTF-optimized")
    b.margins(y=0.18)
    b.legend(
        handles=[
            (
                Line2D([], [], color=c, marker="o", ls=""),
                Patch(facecolor=tint, edgecolor="none"),
            )
            for c, tint in [(BLUE, COOL), (ROSE, WARM)]
        ],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        labels=["MTF-optimized", "Wiener-optimized"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
    )
    save(fig, "fig3_codesign_frontier")


def surface(p, i, y):
    """Conic sag and meridional derivative in mm, including even aspheres."""
    c, k, a, b, d = (p[key][i] for key in ("curvs", "conics", "a4s", "a6s", "a8s"))
    u = y * y
    root = np.sqrt(1 - (1 + k) * c * c * u)
    return (
        c * u / (1 + root) + u**2 * (a + u * (b + u * d)),
        c * y / root + y * u * (4 * a + u * (6 * b + 8 * u * d)),
    )


def rays(p, z, indices, state):
    """Trace collimated meridional rays at 546 nm through each physical surface."""
    h = np.linspace(-p["semi_diams"][0], p["semi_diams"][0], 401)
    x = np.full_like(h, -10.0)
    theta = np.zeros_like(h)
    xs, ys = [x], [h]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for i, aperture in enumerate(p["semi_diams"]):
            if i == p["stop_idx"]:
                aperture = min(aperture, p["stop_radii_mm"][state])
            slope = np.tan(theta)
            y = h + (z[i] - x) * slope
            for _ in range(10):
                sag, grad = surface(p, i, y)
                y -= (y - h - (z[i] + sag - x) * slope) / (1 - grad * slope)
            sag, grad = surface(p, i, y)
            valid = (np.abs(y) <= aperture) & (
                np.abs(y - h - (z[i] + sag - x) * slope) < 1e-7
            )
            normal = -np.arctan(grad)
            theta = normal + np.arcsin(
                indices[i] / indices[i + 1] * np.sin(theta - normal)
            )
            h = np.where(valid & (np.abs(theta) < np.pi / 2), y, np.nan)
            x = z[i] + sag
            xs.append(x)
            ys.append(h)
        xs.append(np.full_like(x, z[-1]))
        ys.append(h + (z[-1] - x) * np.tan(theta))
    good = np.flatnonzero(np.isfinite(ys[-1]))
    if len(good) < 3:
        raise ValueError("No transmitted ray bundle")
    take = good[np.linspace(0, len(good) - 1, min(9, len(good)), dtype=int)]
    return np.array(xs)[:, take], np.array(ys)[:, take]


def draw_lens(ax, p, state, indices):
    gaps = np.array(p["thicks_base"], float)
    gaps[p["zoom_gap_indices"]] = p["cam_gaps_mm"][state]
    z = np.r_[0, gaps.cumsum()]
    for front, back, group in p["elements"]:
        radius = max(p["semi_diams"][front], p["semi_diams"][back])
        y = np.linspace(-radius, radius, 121)
        left = z[front] + surface(p, front, y)[0]
        right = z[back] + surface(p, back, y)[0]
        ax.fill_betweenx(
            y,
            left,
            right,
            facecolor=COOL if group % 2 else WARM,
            edgecolor=GRAY,
            lw=0.55,
        )
    ax.plot(*rays(p, z, indices, state), color=SAGE, lw=0.55)
    ax.vlines(z[-1], -21.633, 21.633, color=INK, lw=1)
    ax.set_aspect("equal")
    ax.set_axis_off()


def lenses(matched):
    folder = DATA / "prescriptions"
    for spec, label in [
        (DEV, "24–70"),
        (COMPACT, "24–70"),
        ("test1_24_120_f4", "24–120"),
        ("test2_20_200_f35_63", "20–200"),
        ("test2_20_200_f35_63_compact10", "20–200"),
    ]:
        if spec in matched:
            path = folder / spec / matched[spec]
            if path.is_file():
                p = read(path)
                yield f"{label} mm · {len(p['elements'])} el.", p
            continue
        choices = (
            (POLY, "Ours_EESB_LM", JOINT)
            if spec == DEV
            else (JOINT, POLY, "Ours_EESB_LM")
        )
        for branch in choices:
            paths = sorted((folder / spec).glob(f"{branch}_s*.json"))
            if paths:
                p = read(paths[0])
                yield f"{label} mm · {len(p['elements'])} el.", p
                break


def crops():
    root = DATA / "visual_samples"
    for stage in STAGES:
        for gt in sorted((root / COMPACT / stage).glob(f"s*/{JOINT}/gt_*.png")):
            suffix = gt.name[2:]
            for branch in (POLY, BASE, "base"):
                for ref in sorted((root / DEV / stage).glob(f"s*/{branch}/{gt.name}")):
                    paths = [
                        ref.with_name("noisy_demosaic" + suffix),
                        ref.with_name("neural_restored" + suffix),
                        gt.with_name("neural_restored" + suffix),
                        gt,
                        ref,
                    ]
                    if not all(f.exists() for f in paths):
                        continue
                    images = [np.asarray(Image.open(f).convert("RGB")) for f in paths]
                    if (
                        np.array_equal(images[-1], images[-2])
                        and len({im.shape for im in images}) == 1
                    ):
                        prefix = POLY if branch == POLY else "Ours_EESB_LM"
                        return images[:4], {
                            DEV: f"{prefix}_{ref.parents[1].name}.json",
                            COMPACT: f"{JOINT}_{gt.parents[1].name}.json",
                        }
    return [], {}


def linear(im):
    x = im.astype(float) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def layouts():
    images, matched = crops()
    designs = list(lenses(matched))[:4]
    if not designs and not images:
        print("Skipping figure 4 (no prescriptions or matched crops)")
        return
    fig = plt.figure(figsize=(11.5, 7.2))
    if designs:
        catalog = {
            (g["name"], g["catalog"]): g["n7"][3]
            for g in read(ROOT / "src/catalog_frozen.json")["glasses"]
        }
        axes = fig.add_gridspec(
            2,
            len(designs),
            left=0.04,
            right=0.98,
            top=0.92,
            bottom=0.56 if images else 0.15,
            wspace=0.07,
            hspace=0.32,
        ).subplots(squeeze=False, sharex=True, sharey=True)
        for j, (title, p) in enumerate(designs):
            indices = [1.0] + [
                1.0 if "air" in pair else catalog[pair]
                for pair in zip(p["glasses"], p["glass_catalogs"])
            ]
            for i, state in enumerate([0, -1]):
                ax = axes[i, j]
                draw_lens(ax, p, state, indices)
                if i == 0:
                    ax.set_title(title, fontsize=10, pad=8)
                if j == 0:
                    ax.text(
                        -0.03,
                        0.5,
                        ("Wide", "Tele")[i],
                        transform=ax.transAxes,
                        rotation=90,
                        ha="right",
                        va="center",
                        fontsize=9,
                    )
    if images:
        axes = fig.add_gridspec(
            1,
            4,
            left=0.025,
            right=0.975,
            top=0.445 if designs else 0.70,
            bottom=0.06 if designs else 0.3,
            wspace=0.08,
        ).subplots()
        names = [
            "Demosaiced sensor image",
            "14 el. MTF-opt. + restorer",
            "10 el. Wiener-opt. + restorer",
            "Ground truth",
        ]
        for i, (ax, im, name) in enumerate(zip(axes, images, names)):
            ax.imshow(im, interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(name, fontsize=9, pad=9)
            if i < 3:
                # Approximate linear-RGB crop PSNR from quantized sRGB, with the runner's 10 px trim.
                diff = linear(im) - linear(images[-1])
                if min(diff.shape[:2]) > 20:
                    diff = diff[10:-10, 10:-10]
                mse = np.mean(diff**2)
                score = f"PSNR ≈ {(-10 * np.log10(mse)):.2f} dB" if mse else "PSNR ∞"
                ax.text(
                    0.5,
                    -0.1,
                    score,
                    ha="center",
                    transform=ax.transAxes,
                    fontsize=9,
                    color=GRAY,
                )
    save(fig, "fig4_layouts_and_restoration")


def main():
    builders = {"accel": accel, "frontier": frontier, "layouts": layouts}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=["all", *builders], default="all")
    args = parser.parse_args()
    with mpl.rc_context(STYLE):
        for key, build in builders.items():
            if args.which in ("all", key):
                build()


if __name__ == "__main__":
    main()
