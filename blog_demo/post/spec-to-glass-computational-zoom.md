---
title: "Designing camera zoom lenses from scratch"
description: "We built an automated solver that turns target lens specifications into full-frame zoom designs passing 19 physical checks, accelerated ray tracing across CPU and GPU, and tested when optimizing optics for software restoration beats optimizing for sharpness."
date: 2026-12-17
tldr: "We built an automated pipeline that designs full-frame zoom lenses from target specifications alone, then optimizes those optics for neural image restoration. On a 14-element 24–70 mm f/4 lens, optimizing for restoration beat optimizing for sharpness by up to 0.55 dB on 24 held-out Kodak images. On a 10-element lens with a tighter starting blur, the ranking flipped by up to 0.36 dB. Each lens uses one random initialization."
tags:
  - Computational Optics
  - Differentiable Ray Tracing
  - Scientific Computing
  - Systems
math: true
---

<link rel="stylesheet" href="/blogs/zoom-optics/assets/zoom/zoom.css">
<script type="module" src="/blogs/zoom-optics/assets/zoom/main.js"></script>

<div data-manifest="/blogs/zoom-optics/data/manifest.json">

Suppose you want a lightweight 20–200 mm f/2.0 zoom lens for a full-frame Nikon mirrorless camera.

Basic geometry kills that dream before you trace a single ray. The f-number is simply focal length divided by aperture width, so at 200 mm and f/2.0 the front opening has to span 100 mm across. Because glass volume scales roughly with the cube of diameter once lenses stay thick enough to grind, stretching that aperture across a 10× zoom range forces multi-kilogram front glass. That is why no camera maker sells a portable 20–200 mm f/2.0 full-frame zoom, and even dropping mass limits in optimization pushes bare glass toward 8 kg.

On realistic targets like a full-frame 24–70 mm f/4 zoom, optical engineers normally start from an existing lens layout and hand-tune it in commercial software for weeks, while generic optimizers struggle from scratch. That raises two questions. First, can an automated solver design a physically valid full-frame zoom purely from target specs, without copying an existing human-made lens? Second, if a neural network cleans up the sensor output afterward, does optimizing the glass for software recovery produce better photos than optimizing for raw optical sharpness?

This post is a preliminary toy example. Real commercial lenses still require complex anti-reflection coatings, thermal compensation, autofocus mechanics, and months of tolerance tuning, yet even this simplified setup turns up interesting insights about optimization and computational imaging. All code, benchmarks, and exported lens prescriptions are available on [GitHub](https://github.com/pingzhili/designing-zoom-lenses).

<figure class="zoom-media">
  <video autoplay loop muted playsinline preload="metadata" poster="/blogs/zoom-optics/media/optimization.webp" style="width:100%;border-radius:16px;display:block;">
    <source src="/blogs/zoom-optics/media/optimization.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Video 1.</strong> Automated synthesis of a 24–70 mm f/4 zoom lens from scratch (seed-1 example, 335 g bare glass, missing one check). Watch the solver widen the viewing angle, pick real catalog glass, refine lens shapes, and zoom smoothly.</figcaption>
</figure>

---

## What makes a zoom lens physically buildable

It is surprisingly easy to cheat in simulated lens design. An optimizer can look great on paper by overlapping adjacent glass pieces, focusing sharply at only two focal lengths while blurring everywhere in between, or inventing glass that no factory makes. To keep the experiments honest, we locked a single evaluator before running any solvers and required every candidate lens to pass 19 physical checks.

- **Real factory glass**: every element must use one of 201 real Schott and Ohara catalog glasses, with no invented materials between catalog entries.
- **Smooth mechanical zooming**: we check image quality at seven focal lengths. Four are optimized anchors, and three intermediate positions are joined by smooth, non-overshooting splines. A 25-step sweep confirms that moving lens groups never collide.
- **Geometry, light survival, and mount fit**: the remaining checks cap element counts, enforce minimum glass thicknesses and air gaps, limit steep surface slopes, and reject failed rays. They also verify focal length, working f-number, corner brightness, distortion, and Nikon Z-mount rear clearance.

To score image sharpness, two simple ideas cover everything we need. First, a lens turns a pinpoint of light into a small blur on the sensor, called its **point spread function (PSF)**. That blur shape decides which details survive and how cleanly software can sharpen them back.

Second, imagine photographing alternating black and white stripes. As the stripes get finer, the lens softens them toward gray, and the **modulation transfer function (MTF)** measures what fraction of the original contrast survives. Using seven-color wave diffraction, our headline score $Q_{30}$ averages that surviving contrast at 30 line pairs per millimeter across seven zoom settings and eight equal-area image rings. We also track the worst-5% $Q_{30}$ across those 56 zones. Bare-glass mass sums each element's physical volume times glass density, excluding metal barrels and focus motors.

---

## How the solver builds a zoom lens

Optimizing a zoom lens is notoriously brittle because every curve is coupled across the whole zoom range. Nudging one lens surface to sharpen the telephoto end can shift the focal length and focus plane across every other focal length at once. If you enforce focal length and focus with soft penalty weights, the solver gets trapped taking tiny steps or slams into abrupt ray failures inside the glass.

<figure class="zoom-media">
  <img src="/blogs/zoom-optics/figures/fig1_architecture.svg" alt="Two-stage CPU ray tracing and GPU wave-optics zoom design pipeline" style="width:100%;border-radius:16px;display:block;">
  <figcaption><strong>Figure 1.</strong> Our two-stage pipeline. Bounded trust-region ray tracing runs in double precision on CPU to pass all 19 physical checks; wave-optics polishing and neural image restoration then run on GPU.</figcaption>
</figure>

Our solver avoids those traps using four ingredients inside a bounded trust-region least-squares optimizer:

- **Analytic focal-length and focus solving**: on every step, we solve the zoom-controlling air gap analytically whenever feasible, keeping the lens right on its target focal lengths. At the same time, we compute the best sensor focus offset in closed form while tracking the central ray.
- **Smooth penalties and staged viewing angle**: glass thickness, air spacing, surface slope, and ray survival enter as smooth, differentiable penalties. Meanwhile, the solver widens the viewing angle step by step from the image center out to the corners.
- **Orthogonal nonspherical surfaces**: raw polynomial terms for nonspherical glass fight each other during optimization. Expressing them in an orthogonal basis lets the solver adjust surface shapes independently.
- **Catalog glass selection**: late in the solve, elements glide continuously across refractive index and dispersion. The solver then tries six nearby real catalog glasses per element and polishes the final curves with fixed catalog glass.

Play with the zoom simulator below. Drag the focal-length slider while only one lens group moves, then switch on focal-length matching and focus compensation to watch focus errors disappear live.

<section data-zoom-demo="playground"></section>

---

## What actually drives convergence

To see which pieces matter most, we ran the full solver, four ablations, and three classical baselines from the exact same random seed on the 14-element 24–70 mm f/4 target.[^seednote]

| Method (24–70 mm f/4, 14 el., paired seed) | Checks | $Q_{30}$ | Bare-glass mass (g) | Runtime (s) |
|---|---:|---:|---:|---:|
| Full solver[^ray24] | **18/19** | **0.320** | 335.3 | 54.8 |
| Without analytic focal-length constraint | 12/19 | 0.122 | 485.2 | 34.4 |
| Without smooth penalties & staged field | 17/19 | 0.155 | 392.0 | 123.1 |
| Without orthogonal aspheres | 17/19 | 0.291 | 314.5 | 71.5 |
| Without glass relaxation | **18/19** | 0.246 | **313.3** | 39.7 |
| Baseline least squares | **18/19** | 0.177 | 346.4 | 139.9 |
| Evolutionary search (CMA-ES) | 16/19 | 0.037 | 370.4 | 39.3 |
| Differential evolution + refinement | 17/19 | 0.140 | 333.1 | **30.6** |

One caveat is worth keeping front and center. Between two random seeds, our own full solver shifts by `0.11` in $Q_{30}$ (passing all 19 checks on seed 0 at lower contrast, and hitting higher contrast on seed 1). Because two runs cannot nail down initialization spread, the smaller gaps to orthogonal aspheres and glass relaxation may simply reflect seed luck. Dropping the analytic focal-length constraint is a different story: it causes the sharpest drop among all four ablations, falling to 12 checks and `0.122` $Q_{30}$.[^gpuadamw]

Next, we pushed the solver across eight targets, from standard 3× zooms up to 10× superzooms and fast-aperture stress tests:

| Specification | Elements | Checks | $Q_{30}$ | Bare-glass mass (g) | Main failure |
|---|---:|---:|---:|---:|---|
| 24–70 mm f/4 (standard) | 14 | **19/19** | 0.210 | 427.0 | Passes all checks |
| 24–70 mm f/4 (compact) | 10 | **19/19** | **0.299** | 306.8 | Passes all checks |
| 24–70 mm f/4 (8-element) | 8 | 14/19 | 0.030 | **251.2** | Focal length, thickness, brightness, length |
| 24–120 mm f/4 (5× test) | 14 | 16/19 | 0.121 | 776.1 | Focal length, edge thickness, distortion |
| 20–200 mm f/3.5–6.3 (10× test) | 16 | 15/19 | 0.038 | 440.8 | Focal length, f-number, angle, distortion |
| 20–200 mm f/3.5–6.3 (compact 10×) | 10 | 8/19 | 0.027 | 621.3 | Severe ray failures (`80k`) |
| 20–200 mm f/2.8–5.6 (stress test) | 16 | 11/19 | 0.041 | 638.4 | Severe ray failures (`87k`) |
| 20–200 mm f/2.0 (stress test) | 16 | 11/19 | 0.024 | 7,943.7 | Multi-kilogram 100 mm front opening |

Interestingly, on this seed the 10-element lens turned out both lighter (`28%` less glass) and sharper than the 14-element lens before any wave-optics tuning. On the harder 5× and 10× test zooms, the solver passes 15 to 16 checks with zero ray failures. Closing those last few checks likely requires searching over how lens elements are grouped, which we have not tested yet.

Click any dot in the explorer below to inspect 21 evaluated designs (six with image-restoration scores) and see exactly which of the 19 physical checks each lens passes or misses.

<section data-zoom-demo="pareto"></section>

---

## Does optimizing for restoration produce better images?

Now we take the two 24–70 mm f/4 designs that passed every single check: the 14-element lens (`427 g`) and the 10-element lens (`307 g`). Keeping glass choices, grouping, and random initialization identical on each lens, we compare three versions:

1. **Base design**: the ray-traced lens straight out of the CPU solver.
2. **MTF-optimized design**: 80 GPU refinement steps maximizing brightness contrast at three frequencies (15, 30, and 50 lp/mm).
3. **Wiener-optimized design**: 80 GPU refinement steps minimizing predicted color reconstruction error across spatial frequencies and three nominal exposures (100, 1,000, and 10,000 photoelectrons).

Getting GPU wave-optics refinement to behave honestly required two fixes along the way. Early on, normalizing the simulated blur inside a tight window let the optimizer cheat by pushing stray glare outside the window, losing `1.28 dB` on DIV2K validation. Normalizing by all transmitted light over a wider `±55 µm` box shut down that loophole (`99.63%` captured energy centered versus `0.89%` shifted `75 µm`). Carrying our analytic focal-length solver into PyTorch also kept every update inside the 1.5% focal-length tolerance.

<details>
<summary>Mathematical form of the Wiener optical objective</summary>

At a single zoom position, field height, and exposure, the optimizer averages a 2D frequency grid and minimizes

$$\mathcal{L}_W = \sum_{\mathbf{f}} S(\mathbf{f})\,\frac{1}{3}\operatorname{tr}\!\left[\left(C^{-1} + \frac{S(\mathbf{f})}{\sigma^2}\operatorname{diag}|H_c(\mathbf{f})|^2\right)^{-1}\right],$$

where $S(\mathbf{f})$ follows a natural-image power spectrum capped near zero frequency, $C$ captures typical RGB color correlations, $H_c$ is each color channel's frequency response, and $\sigma^2$ combines shot and read noise at $N$ photoelectrons. The full objective averages across four zoom anchors, four field heights, and three exposures.

</details>

Once optical refinement finishes, we freeze each lens completely before training its neural restorer. For every frozen lens, we render pixel-averaged color blur patterns across four zoom anchors and four field rings, then simulate Bayer color-mosaic captures with real lens light throughput, photon shot noise, and electronic read noise. Each lens gets its own U-Net restorer trained on 80 DIV2K images, while 20 separate DIV2K images serve as validation. The network takes focal length, field height, exposure, and lens throughput as inputs so it adapts across the full zoom range.

### Why sharper optics can produce worse photos

All six designs passed every physical check before we scored them once on 24 held-out Kodak images.[^kodakproto]

| Lens (24–70 mm f/4) | Design | $Q_{30}$ | Worst-5% $Q_{30}$ | 100 e⁻ (dB) | 1k e⁻ (dB) | 10k e⁻ (dB) |
|---|---|---:|---:|---:|---:|---:|
| 10-element (`307 g`) | Base design | 0.299 | **0.119** | 22.99 | 24.43 | 25.50 |
| 10-element (`307 g`) | MTF-optimized | 0.341 | 0.080 | **23.36** | **25.01** | **26.06** |
| 10-element (`307 g`) | Wiener-optimized | **0.347** | 0.079 | 23.23 | 24.70 | 25.62 |
| 14-element (`427 g`) | Base design | 0.210 | 0.054 | 22.36 | 23.82 | 24.93 |
| 14-element (`426 g`) | MTF-optimized | **0.247** | **0.070** | 22.30 | 23.68 | 24.66 |
| 14-element (`426 g`) | Wiener-optimized | 0.233 | 0.051 | **22.47** | **23.98** | **25.10** |

The PSNR columns above come from pooled mean squared error across the 24 crops. Because pooled error weights hard scenes more heavily than averaging decibels directly, the table below also lists the mean per-image PSNR difference (Wiener minus MTF-optimized) with 95% bootstrap intervals across those 24 image-condition pairs:

| Lens | 100 e⁻ ΔPSNR [95% CI] | 1,000 e⁻ ΔPSNR [95% CI] | 10,000 e⁻ ΔPSNR [95% CI] |
|---|---:|---:|---:|
| 10-element (`307 g`) | −0.07 [−0.19, +0.04] | −0.19 [−0.36, −0.03] | −0.36 [−0.52, −0.20] |
| 14-element (`426 g`) | **+0.19 [+0.06, +0.33]** | **+0.40 [+0.23, +0.56]** | **+0.55 [+0.38, +0.73]** |

Here is the surprise. On the 14-element lens, optimizing MTF boosted $Q_{30}$ from `0.210` to `0.247`, yet the restored Kodak photos came out `0.06` to `0.27 dB` worse than the base lens at every exposure.

Meanwhile, the Wiener-optimized lens beat the MTF-optimized lens across all three exposures, gaining the most in bright light. It also edged `0.11` to `0.17 dB` ahead of the base lens.[^baseci] On the 10-element lens, both objectives beat the base lens, and the MTF-optimized lens won at the two brighter exposures.

Why did a sharper $Q_{30}$ produce worse restored photos? Checking contrast across five spatial frequencies alongside each lens's 80% light-energy radius (`EE80`) on the pixel-integrated color blur bank points straight to the answer:

| Lens & Design | MTF at 5 | MTF at 10 | MTF at 15 | MTF at 30 | MTF at 50 | EE80 (µm) |
|---|---:|---:|---:|---:|---:|---:|
| 14-element, Base | 0.861 | 0.653 | 0.496 | 0.253 | 0.147 | 29.2 |
| 14-element, MTF-optimized | 0.836 | 0.621 | 0.492 | 0.271 | 0.153 | 31.6 |
| 14-element, Wiener-optimized | **0.872** | **0.661** | **0.504** | **0.291** | **0.176** | **27.5** |
| 10-element, Base | **0.917** | **0.758** | 0.608 | 0.337 | 0.201 | 22.4 |
| 10-element, MTF-optimized | 0.910 | 0.750 | **0.612** | 0.365 | **0.221** | **22.1** |
| 10-element, Wiener-optimized | 0.907 | 0.746 | 0.602 | **0.367** | 0.219 | 22.2 |

One subtle detail jumps out right away. The evaluator's 56-cell brightness score $Q_{30}$ prefers the 14-element MTF-optimized lens (`0.247` vs. `0.233`), while the pixel-integrated RGB bank at 30 lp/mm prefers the Wiener-optimized lens (`0.291` vs. `0.271`), because the two measurements average different grids, color weights, and pixel integration.

Even more revealing is what happened at low frequencies. Because the MTF objective looked at only three frequencies, it let the 14-element lens spread a wider outer halo (`EE80` grew from `29.2` to `31.6 µm`) and lose contrast at 5 and 10 lp/mm. Natural photographs carry most of their energy in those low frequencies. The Wiener objective penalizes low-frequency blur directly, pulling `EE80` in to `27.5 µm` and lifting contrast at all five measured frequencies. On the 10-element lens, all three versions stayed tightly packed near `22 µm`, leaving little halo spread to clean up.

<figure class="zoom-media">
  <img src="/blogs/zoom-optics/figures/fig3_codesign_frontier.png" alt="Simulated Kodak linear RGB reconstruction PSNR across exposures and sharpness, texture, and noise probe ratios" style="width:100%;border-radius:16px;display:block;">
  <figcaption><strong>Figure 3.</strong> <strong>A.</strong> Simulated Kodak reconstruction PSNR across three exposures, with 24-image 95% bootstrap intervals for one random seed per lens. <strong>B.</strong> Edge sharpness (MTF50), texture preservation, and flat-field noise gain (lower is better) relative to the MTF-optimized design.</figcaption>
</figure>

<figure class="zoom-media">
  <video autoplay loop muted playsinline preload="metadata" poster="/blogs/zoom-optics/media/codesign.webp" style="width:100%;border-radius:16px;display:block;">
    <source src="/blogs/zoom-optics/media/codesign.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Video 2.</strong> Side-by-side comparison across three exposure levels: 14-element base design (427 g) versus 10-element Wiener-optimized design (307 g), showing color blur patterns, frequency transfer, and simulated Kodak crops.</figcaption>
</figure>

Drag the sliders below to sweep detail frequency from `5` to `110 lp/mm`, toggle exposure levels, and slide the curtain across simulated Kodak restorations comparing the 14-element base design and the 10-element Wiener-optimized design.

<section data-zoom-demo="comparator"></section>

<figure class="zoom-media">
  <img src="/blogs/zoom-optics/figures/fig4_layouts_and_restoration.png" alt="Wide and telephoto ray paths across four zoom designs and simulated Kodak restoration crops" style="width:100%;border-radius:16px;display:block;">
  <figcaption><strong>Figure 4.</strong> <strong>Top:</strong> Wide and telephoto cross-section ray paths for four synthesized zooms. <strong>Bottom:</strong> Simulated Kodak crop (<code>kodim01.png</code>, 1,000 e⁻) from demosaiced sensor image through 14-element MTF-optimized plus restorer to 10-element Wiener-optimized plus restorer and ground truth.</figcaption>
</figure>

---

## Splitting the math across CPU and GPU

Ray-tracing optimization and wave-optics polishing want completely different hardware. We benchmarked both workloads on 32 logical AMD EPYC 7763 CPU threads paired with an NVIDIA RTX A6000 GPU.

3D ray tracing demands 64-bit floating-point precision so intersections with nearly flat glass do not lose accuracy, yet each evaluation traces compact bundles of 65 rays across five colors and four zoom settings. On workstation GPUs where 64-bit throughput is heavily throttled, launching dozens of tiny sequential ray kernels stalls on launch overhead. Wave diffraction is the opposite: dense complex matrix multiplications fly on GPU once optical phase is wrapped accurately.

| Stage | Baseline | Optimized Method | Speedup |
|---|---|---|---:|
| CPU FP64 ray trace (vs. Python/PyTorch) | Eager PyTorch FP64 | Surface-by-surface cache-resident SIMD | `136.4×` (`130.8×`/inter.) |
| CPU FP64 ray trace (vs. compiled loop) | Compiled Newton FP64 | Surface-by-surface cache-resident SIMD | `10.2×` |
| CPU Jacobian (single design) | Serial compiled loop | Parallel Jacobian columns | `16.8×` |
| Multi-design CPU scaling | 1 worker (1 BLAS thread) | 16-worker process pool | `14.8×` |
| GPU 5-wavelength wave diffraction | Double-precision complex | FP64 phase wrap + single-precision complex | `12.3×` |

Three engineering choices deliver these speedups while matching the double-precision references closely (`5.79 × 10⁻¹² mm` max ray error against eager PyTorch with zero ray-survival mismatches; `0.0` Jacobian difference; `5.92 × 10⁻¹⁰` max blur error on GPU):

1. **Cache-resident surface-by-surface tracing**: stepping all 65 rays through one surface at a time keeps coordinates and directions hot inside the 32 KiB L1 CPU cache for SIMD vectorization. On spherical surfaces, a numerically stable quadratic formula replaces iterative root finding, while aspheric surfaces keep an implicit Newton step.
2. **Thread-pinned parallel Jacobians**: pinning each worker to one BLAS thread removes thread contention. The CPU cores can then speed up either a single lens solve via parallel Jacobian columns or many independent solves at once (`3.8×`, `7.4×`, and `14.8×` at 4, 8, and 16 workers).
3. **FP64 phase wrapping before single-precision diffraction**: wrapping optical path phase modulo $2\pi$ in 64-bit precision before casting to single-precision complex preserves phase accuracy while running the heavy diffraction matrix multiplications at full GPU single-precision speed.

<figure class="zoom-media">
  <img src="/blogs/zoom-optics/figures/fig2_solver_and_accel.png" alt="Single-seed zoom solver ablations and CPU/GPU acceleration benchmarks" style="width:100%;border-radius:16px;display:block;">
  <figcaption><strong>Figure 2.</strong> <strong>A.</strong> 24–70 mm f/4 solver ablations (seed 1; AdamW reproduction on seed 0) scored by the 19-check evaluator. <strong>B.</strong> Measured CPU and GPU kernel speedups.</figcaption>
</figure>

Pulling everything together, an automated solver can now pass all 19 physical checks on full-frame 3× zooms from specs alone, while wider 5× and 10× zooms remain an open challenge. Just as importantly, optimizing for optical sharpness and optimizing for restored photographs do not always pick the same lens, and low-frequency blur spread offers a clean physical explanation. Each lens here starts from one random seed and uses a simulated Bayer sensor, omitting pixel crosstalk, microlens falloff, and a full camera color pipeline. Mapping out when each objective wins in general will take a wider sweep of independently initialized designs.

[^seednote]: All paired CPU runs share random seed 1. The 19/19-passing base designs and the eight-row specification table use seed 0.

[^ray24]: The paired seed-1 run missed only the ray-survival check with 24 failed rays.

[^gpuadamw]: Our unpaired PyTorch FP64 GPU reproduction of a curriculum AdamW baseline (seed 0, 200 steps) passed 14 of 19 checks (`Q30 = 0.037`, `546.8 g`) in `316.3 s`, tracing roughly 72× fewer ray intersections than our CPU solver due to both algorithmic budget and GPU launch overhead.

[^kodakproto]: Each Kodak image contributes one central `256 × 256` crop trimmed by 10 pixels per side, paired deterministically with one of 16 zoom-field states. Simulated 100-trial assembly perturbations on a smaller zoom-field-color grid gave median contrast of `0.246` on the compact Wiener lens and `0.256` on the standard MTF lens.

[^baseci]: Paired bootstrap intervals were computed between the two refined objectives (Wiener minus MTF-optimized), not against the unrefined base design.

</div>
