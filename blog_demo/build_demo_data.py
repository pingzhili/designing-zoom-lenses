"""Build the static bundle with the Python standard library.

Smoke profiles are sample prescriptions from the project solver. Their gate
flags, quality scores, PSFs and image comparisons are illustrative fixtures.
"""
import argparse
import cmath
import json
import math
from pathlib import Path
import random
import re
import shutil
import struct
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REGIMES = {"low": 100, "mid": 1000, "bright": 10000}
GATES = {
    "catalog_glasses_only": "Catalog glass", "element_count_ok": "Element count",
    "asphere_count_ok": "Asphere count", "zero_ray_failures": "Ray survival",
    "efl_all7_within_1_5pct": "EFL within 1.5%", "efl_monotonic": "Monotonic zoom",
    "working_fno_all7_within_3pct": "F/# within 3%", "edge_thickness_ok": "Edge thickness",
    "neg_center_thickness_ok": "Center thickness", "continuous_cam_air_gaps_ok": "Air gaps",
    "true_slope_ok": "Surface slope", "cte_cemented_ok": "Thermal expansion",
    "z_mount_bfd_ok": "Mount clearance", "z_mount_rear_diam_ok": "Rear diameter",
    "cra_ok": "Chief ray angle", "ri_all7_ok": "Illumination",
    "distortion_and_nonfolding_ok": "Distortion and folding",
    "ttl_within_spec": "Track length", "front_diam_within_spec": "Front diameter",
}


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")


def scores(root):
    records = {}
    for filename in ("m1_m2_dev", "spec_ladder", "m3_pilot", "m5_kodak"):
        path = root / (filename + ".json")
        if not path.exists():
            continue
        doc = read(path)
        for row in doc.get("results", []):
            key = (row.get("spec_name", doc.get("spec")), row["method"], row["seed"])
            records[key] = (row, {})
        for name, item in doc.get("specs", {}).items():
            for row in item["rows"]:
                for branch, result in row["m0"].items():
                    method = "Ours_EESB_LM" if branch == "base_optical" else branch
                    key = (name, method, row["seed"])
                    regimes = row.get("restoration", {}).get(branch, {}).get("regimes", {})
                    psnr = {n: regimes[k]["pooled_psnr_net_db"] for k, n in REGIMES.items() if k in regimes}
                    records[key] = (result, psnr)
    return records


def element_mass(p, a, b, density):
    # Match the evaluator's 120-point annular integration, including the rim.
    radius = max(p["semi_diams"][a], p["semi_diams"][b])
    dr = (radius + max(1, min(3, 0.04 * radius))) / 119

    def sag(i, r2):
        c = p["curvs"][i]
        q = math.sqrt(max(1e-6, 1 - (1 + p["conics"][i]) * c*c*r2))
        return c*r2/(1+q) + r2**2*(p["a4s"][i] + r2*(p["a6s"][i] + r2*p["a8s"][i]))

    volume = 0
    for j in range(1, 120):
        r = j * dr
        t = max(0, p["thicks_base"][a] + sag(b, r*r) - sag(a, r*r))
        volume += (0.5 if j == 119 else 1) * 2 * math.pi * r * t * dr
    return volume * density / 1000


def designs(root, out, smoke):
    catalog = {(g["name"], g["catalog"]): g for g in read(ROOT / "src/catalog_frozen.json")["glasses"]}
    air = {"n7": [1]*7, "density": 0}
    records = {} if smoke else scores(root)
    paths = (HERE / "fixtures" if smoke else root / "prescriptions").rglob("*.json")
    points, options = [], []
    for path in sorted(paths):
        doc = read(path)
        p = doc.get("prescription", doc)
        if "cam_gaps_mm" not in p:
            continue
        name = path.stem if smoke else path.parent.name
        match = re.search(r"(?:^|_)(\d+)_(\d+)_f(\d+)(?:_(\d+))?", name)
        if not match:
            raise ValueError(f"Missing zoom range in {name}")
        lo, hi = int(match.group(1)), int(match.group(2))
        f_a, f_b = match.group(3), match.group(4)
        def _fmt_f(tok):
            return f"{int(tok)/10:.1f}" if len(tok) >= 2 else tok
        fno_label = f"f/{_fmt_f(f_a)}–{_fmt_f(f_b)}" if f_b else f"f/{_fmt_f(f_a)}"
        method, _, seed = path.stem.rpartition("_s")
        result, psnr = records.get((name, method, int(seed) if seed.isdigit() else 0), ({}, {}))
        media = [air if g == "air" else catalog[g, c]
                 for g, c in zip(p["glasses"], p["glass_catalogs"])]
        count = len(p["elements"])
        mass = result.get("physical_efficiency", {}).get("bare_glass_mass_g")
        if mass is None:
            mass = round(sum(element_mass(p, a, b, media[a]["density"]) for a, b, _ in p["elements"]), 1)
        ident = name if smoke else f"{name}-{path.stem}"
        url = f"designs/{ident}.json"
        p.update(f_min=lo, f_max=hi, n7=[air["n7"]] + [g["n7"] for g in media], mass=mass)
        write(out / url, p)
        label = f"{lo}–{hi} mm {fno_label} · {count} el."
        if smoke:
            if count == 10:
                label += " · Wiener-optimized"
            i = len(points)
            q = [0.68, 0.52, 0.44, 0.56, 0.71, 0.39][i]
            mid = [32.1, 32.6, 30.1, 31.5, 33.1, 29.6][i]
            psnr = {100: mid - 4 + i * 0.16, 1000: mid, 10000: mid + 2.2 - i * 0.18}
            gates = [not (i in (2, 4) and j in (3, 12 + i)) for j in range(19)]
        else:
            title = {"Ours_EESB_LM": "Base design", "wiener_2d": "Wiener-optimized",
                     "poly_mtf": "MTF-optimized"}.get(method, method.replace("_", " "))
            label += f" · {title} · s{seed}"
            q = result.get("efficacy", {}).get("Q30_mtf_mean")
            gates = [result.get("gates", {}).get(k) for k in GATES]
        options.append(dict(label=label, url=url))
        if q is not None and all(isinstance(v, bool) for v in gates):
            points.append(dict(label=label, url=url, mass=mass, count=count, q=q, psnr=psnr, gates=gates))
    if not options:
        raise SystemExit("No prescriptions found. Use --synthetic-smoke for a preview.")
    write(out / "frontier.json", {"gates": list(GATES.values()), "points": points})
    return options


def png(path, size, pixels):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    data = bytearray()
    for y in range(size):
        data.append(0)
        for x in range(size):
            data.extend(pixels(x, y))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" +
                     chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(data, 9)) + chunk(b"IEND", b""))


def transfer(out, label, rgb, pitch, throughput):
    # Centered DFT of each pixel-integrated RGB line spread function.
    # Field is along y, so sagittal frequency runs along x.
    size = len(rgb[0])
    result = dict(throughput=throughput, psf=f"images/{label}.png")
    for axis in ("S", "T"):
        curves = []
        for channel in rgb:
            line = list(map(sum, zip(*channel) if axis == "S" else channel))
            total = sum(line)
            curve = []
            for f in range(111):
                w = -2j * math.pi * f * pitch / 1000
                h = sum(v * cmath.exp(w * (i - size//2)) for i, v in enumerate(line)) / total
                curve.append([round(h.real, 8), round(h.imag, 8)])
            curves.append(curve)
        result[axis] = curves
    peak = max(max(map(max, c)) for c in rgb)
    span = min(size, 41)
    start = (size - span)//2
    png(out / result["psf"], span, lambda x, y: [
        round(255 * (max(0, c[y+start][x+start])/peak)**0.4) for c in rgb])
    return result


def smoke_comparator(out):
    lenses = []
    for i, sigma in enumerate((0.83, 1.22)):
        rgb = []
        for c in (-1, 0, 1):
            rgb.append([[math.exp(-0.5 * (((x - 10 - 0.22*c)/sigma)**2 +
                         ((y - 10 - 0.35*c)/(sigma*1.32))**2)) for x in range(21)] for y in range(21)])
        lenses.append(transfer(out, f"fixture-psf-{i}", rgb, 4.4, 1 - 0.18*i))
    # Analytic resolution target with photon-dependent noise, in linear RGB.
    def srgb(v):
        v = min(1, max(0, v))
        return round(255 * (12.92*v if v <= 0.0031308 else 1.055*v**(1/2.4) - 0.055))

    crops = {}
    for level in REGIMES.values():
        files = {}
        for method, blur, gain in (("gt", 0, 0), ("raw", 1.6, 1), ("optical", 0.65, 0.46), ("light", 0.42, 0.6)):
            url = f"images/fixture-{method}-{level if gain else 0}.png"
            rng = random.Random(level)

            def pixel(x, y):
                u, v = x - 127.5, y - 127.5
                r, theta = math.hypot(u, v), math.atan2(v, u)
                phase = 40*theta if r < 103 else 0.017*(x+y)**2
                freq = 40/r if r < 103 else 0.048*(x+y)
                contrast = math.exp(-0.5 * (blur*freq)**2)
                signal = 0.45 + 0.41*contrast*math.cos(phase)
                return [srgb(signal*t + gain*rng.gauss(0, math.sqrt(signal/level + 9/level**2)))
                        for t in (1, 0.81+0.14*math.sin(theta), 0.71+0.24*math.cos(theta))]

            if method != "gt" or not crops:
                png(out / url, 256, pixel)
            files[method] = url
        crops[level] = files
    return dict(lenses=lenses, crops=crops)


def real_comparator(root, out):
    # Pair matching scenes and sensor locations. Prefer M5 and the compact
    # co-design against a full-size reference with the same zoom range.
    banks = []
    for path in sorted((root / "visual_samples").rglob("psf_mtf.json")):
        meta = read(path)
        parts = path.relative_to(root / "visual_samples").parts
        if len(parts) < 5:
            continue
        banks.append((parts[0], parts[1], path.parent, meta))
    pairs = []
    for a in banks:
        for b in banks:
            if a[3]["branch"] != "base_optical" or b[3]["branch"] != "wiener_2d":
                continue
            if a[1] != b[1] or a[0].split("_compact")[0] != b[0].split("_compact")[0]:
                continue
            if any(a[3].get(k) != b[3].get(k) for k in ("images", "zoom_field_indices", "pixel_pitch_um", "regime")):
                continue
            score = (a[1] == "m5_kodak", "_compact" not in a[0] and "_compact" in b[0],
                     a[3]["seed"] == b[3]["seed"], "compact10" in b[0], a[0].startswith("dev"))
            pairs.append((score, a, b))
    if not pairs:
        return dict(lenses=[], crops={})
    _, ref, co = max(pairs, key=lambda item: item[0])
    lenses, crops = [], {}
    index = 1 if len(ref[3].get("images", [])) > 1 else 0
    for label, item in zip(("optical", "light"), (ref, co)):
        meta = item[3]
        z, f = meta["zoom_field_indices"][index]
        bank = meta["psf_bank"]
        lenses.append(transfer(out, label + "-psf", bank["psfs"][z][f],
                               meta["pixel_pitch_um"], bank["throughputs"][z][f]))
    for _, a, b in pairs:
        if any(pair[:2] != chosen[:2] or pair[3]["seed"] != chosen[3]["seed"] or
               pair[3]["images"] != chosen[3]["images"] or
               pair[3]["zoom_field_indices"] != chosen[3]["zoom_field_indices"]
               for pair, chosen in ((a, ref), (b, co))):
            continue
        level = REGIMES[a[3]["regime"]]
        files = {}
        for method, directory, stem in (("raw", a[2], "noisy_demosaic"), ("gt", a[2], "gt"),
                                        ("optical", a[2], "neural_restored"), ("light", b[2], "neural_restored")):
            for ext in ("png", "webp"):
                source = directory / f"{stem}_{index}.{ext}"
                if source.is_file():
                    url = f"images/{method}-{level}.{ext}"
                    # The experiment writer already applies the linear-to-sRGB curve.
                    shutil.copyfile(source, out / url)
                    files[method] = url
                    break
        if len(files) == 4:
            crops[level] = files
    return dict(lenses=lenses, crops=crops, lightweight=ref[0] != co[0],
                sources=[str(item[2].relative_to(root)) for item in (ref, co)])


def build(root, out, smoke):
    options = designs(root, out, smoke)
    (out / "images").mkdir(exist_ok=True)
    comparison = smoke_comparator(out) if smoke else real_comparator(root, out)
    write(out / "comparator.json", comparison)
    write(out / "manifest.json", dict(synthetic=smoke, designs=options,
                                       frontier="frontier.json", comparator="comparator.json"))
    print(f"{len(options)} prescriptions, {len(comparison['crops'])} crop exposures in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()
    build(ROOT / "results", HERE / "data", args.synthetic_smoke)
