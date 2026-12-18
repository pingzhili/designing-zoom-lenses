"""
Frozen Benchmark Spec Ladder for Full-Frame Nikon Z-Mount Zoom Lenses.
All specifications use identical full-frame sensor geometry (36x24mm, half-diag 21.633mm,
4.4 um pixel pitch) and Nikon Z-mount mechanical clearances (BFD >= 16.5mm, rear diam <= 52mm).
"""

from __future__ import annotations

from evaluator import ZoomSpec

SPECS: dict[str, ZoomSpec] = {
    # Dev tier: solver calibration, leave-one-out ablations, and preregistered M3 co-design pilot
    "dev_24_70_f4": ZoomSpec(
        name="dev_24_70_f4",
        f_anchors_mm=(24.0, 34.3, 49.0, 70.0),
        fno_anchors=(4.0, 4.0, 4.0, 4.0),
        max_elements=14,
        max_aspheres=4,
        max_ttl_mm=165.0,
        max_front_diam_mm=78.0,
        min_ri_wide=0.28,
        min_ri_tele=0.45,
        max_dist_wide_pct=8.0,
        max_dist_tele_pct=3.5,
    ),
    # Reduced-budget dev tier for M3 co-design pilot (aggressive 8-element & 10-element budgets vs 14-element reference!)
    "dev_24_70_f4_compact8": ZoomSpec(
        name="dev_24_70_f4_compact8",
        f_anchors_mm=(24.0, 34.3, 49.0, 70.0),
        fno_anchors=(4.0, 4.0, 4.0, 4.0),
        max_elements=8,
        max_aspheres=4,
        max_ttl_mm=145.0,
        max_front_diam_mm=72.0,
        min_ri_wide=0.28,
        min_ri_tele=0.45,
        max_dist_wide_pct=8.0,
        max_dist_tele_pct=3.5,
    ),
    "dev_24_70_f4_compact10": ZoomSpec(
        name="dev_24_70_f4_compact10",
        f_anchors_mm=(24.0, 34.3, 49.0, 70.0),
        fno_anchors=(4.0, 4.0, 4.0, 4.0),
        max_elements=10,
        max_aspheres=4,
        max_ttl_mm=155.0,
        max_front_diam_mm=75.0,
        min_ri_wide=0.28,
        min_ri_tele=0.45,
        max_dist_wide_pct=8.0,
        max_dist_tele_pct=3.5,
    ),
    # Test 1 (Unseen): 5x constant-aperture full-frame zoom
    "test1_24_120_f4": ZoomSpec(
        name="test1_24_120_f4",
        f_anchors_mm=(24.0, 41.0, 70.2, 120.0),
        fno_anchors=(4.0, 4.0, 4.0, 4.0),
        max_elements=14,
        max_aspheres=5,
        max_ttl_mm=205.0,
        max_front_diam_mm=84.0,
        min_ri_wide=0.26,
        min_ri_tele=0.42,
        max_dist_wide_pct=9.0,
        max_dist_tele_pct=3.5,
    ),
    # Test 2 (Unseen, Main Complexity Frontier): 10x superzoom anchored to Sigma 20-200mm f/3.5-6.3 (18 elements, 540g complete)
    "test2_20_200_f35_63": ZoomSpec(
        name="test2_20_200_f35_63",
        f_anchors_mm=(20.0, 43.1, 92.8, 200.0),
        fno_anchors=(3.5, 4.5, 5.6, 6.3),
        max_elements=16,
        max_aspheres=6,
        max_ttl_mm=245.0,
        max_front_diam_mm=92.0,
        min_ri_wide=0.20,  # cos^4(47.25 deg) = 0.212!
        min_ri_tele=0.40,
        max_dist_wide_pct=10.0,
        max_dist_tele_pct=4.0,
    ),
    # Reduced-budget Test 2 for Co-Design Pareto curve (10 elements & 12 elements vs 16-element reference!)
    "test2_20_200_f35_63_compact10": ZoomSpec(
        name="test2_20_200_f35_63_compact10",
        f_anchors_mm=(20.0, 43.1, 92.8, 200.0),
        fno_anchors=(3.5, 4.5, 5.6, 6.3),
        max_elements=10,
        max_aspheres=5,
        max_ttl_mm=225.0,
        max_front_diam_mm=88.0,
        min_ri_wide=0.20,
        min_ri_tele=0.40,
        max_dist_wide_pct=10.0,
        max_dist_tele_pct=4.0,
    ),
    # Stress A: Fast 10x zoom (20-200mm f/2.8-5.6)
    "stressA_20_200_f28_56": ZoomSpec(
        name="stressA_20_200_f28_56",
        f_anchors_mm=(20.0, 43.1, 92.8, 200.0),
        fno_anchors=(2.8, 3.8, 4.8, 5.6),
        max_elements=16,
        max_aspheres=6,
        max_ttl_mm=275.0,
        max_front_diam_mm=105.0,
        min_ri_wide=0.20,
        min_ri_tele=0.40,
        max_dist_wide_pct=10.0,
        max_dist_tele_pct=4.0,
    ),
    # Stress B: Extreme physical boundary (constant 20-200mm f/2.0 -> 100mm entrance pupil floor!)
    "stressB_20_200_f20": ZoomSpec(
        name="stressB_20_200_f20",
        f_anchors_mm=(20.0, 43.1, 92.8, 200.0),
        fno_anchors=(2.0, 2.0, 2.0, 2.0),
        max_elements=16,
        max_aspheres=6,
        max_ttl_mm=360.0,
        max_front_diam_mm=165.0,  # Physically bounded >= 100mm EPD + wide-end chief ray envelope
        min_ri_wide=0.20,
        min_ri_tele=0.35,
        max_dist_wide_pct=10.0,
        max_dist_tele_pct=4.5,
    ),
}
