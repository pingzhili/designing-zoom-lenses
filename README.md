# Designing camera zoom lenses from scratch

Automated full-frame Nikon Z-mount zoom lens synthesis, asymmetric CPU/GPU acceleration, and restoration-aware wave-optics optimization evaluated on 24 held-out Kodak images.

**Interactive blog post:** [Designing camera zoom lenses from scratch](https://pingzhili.com/blogs/posts/designing_zoom_lenses/)

## Repository Layout

- `src/evaluator.py`: Fixed 19-check physical optical evaluator (7 wavelengths, 7 zoom positions, 25-step mechanical collision sweep, coherent wave diffraction, 100-trial assembly perturbation).
- `src/solvers.py` & `src/zoom_synthesis.py`: Bounded trust-region least-squares solver with analytic focal-length and focus constraints, surface-by-surface cache-resident SIMD ray tracing, orthogonal aspheres, catalog glass relaxation, and baseline solvers.
- `src/codesign_gpu.py`: Energy-conserving 7-wavelength GPU wave-optics polisher with differentiable analytic focal-length elimination, pixel-integrated RGB blur extraction, simulated Bayer capture, and neural U-Net restorer.
- `src/catalog_frozen.json`: Fixed 201-glass Schott and Ohara catalog (116 Schott, 85 Ohara).
- `experiments/`: Hardware microbenchmark (`bench_acceleration.py`), solver/ablation runners (`run_m1_m2.py`, `refresh_ours_and_ablations.py`), and restoration-aware optimization + Kodak evaluation (`run_m3_m5.py`).
- `prescriptions/`: Synthesized zoom designs exported in JSON and lens-design `.zmx` formats, including 19/19-passing 14-element and 10-element 24–70 mm f/4 designs.
- `figures/`: SVG, PNG, and PDF figures (`make_all_figures.py`).
- `blog_demo/`: Zero-dependency interactive browser demos, looping MP4 animations, standalone local HTML blog preview, and Hugo Markdown source.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Verify physical optical evaluator (8 analytic tests) and GPU wave-optics smoke suite
python tests/test_evaluator_physics.py
python tests/test_codesign_smoke.py

# 2. Run CPU/GPU hardware acceleration benchmarks
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python experiments/bench_acceleration.py

# 3. Preview the interactive blog post and live Canvas demos locally
python3 -m http.server 8000 --directory blog_demo
# Open http://localhost:8000/index.html
```

## Key Verified Results

- **Automated Nikon Z-mount synthesis**: Both the 14-element (`427 g` bare glass) and 10-element (`307 g`) 24–70 mm f/4 designs pass all 19 physical checks with zero ray failures. Removing the analytic focal-length constraint drops the paired seed from 18 to 12 checks.
- **Asymmetric CPU/GPU acceleration**: Cache-resident CPU SIMD ray tracing runs `10.2×` faster than a compiled Newton loop (`136.4×` per evaluation over eager PyTorch). Parallel Jacobian columns accelerate single solves `16.8×`, while FP64 phase-wrapped single-precision complex diffraction accelerates 5-wavelength GPU wave evaluation `12.3×`.
- **Held-out Kodak evaluation**: On the 14-element lens, MTF optimization at three frequencies widened the 80% energy radius (`29.2` to `31.6 µm`) and scored below the base design. Full-spectrum RGB Wiener optimization tightened `EE80` (`27.5 µm`) and beat MTF optimization by up to `+0.55 dB` across all three exposures (paired 95% bootstrap intervals excluding zero). On the compact 10-element lens, both objectives beat the base design, and MTF optimization led at brighter exposures by up to `+0.36 dB`.

## License

MIT License. See [LICENSE](LICENSE).
