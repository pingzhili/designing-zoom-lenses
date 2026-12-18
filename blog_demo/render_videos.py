"""Render the two zoom-lens blog loops with NumPy, SciPy, Pillow and ffmpeg.

Trace input: keyframes in solver order, catalog rows with nd/vd, and an M0
result (gates, efficacy, physical_efficiency). snap_candidates can be keyed
by surface or listed per element, with six catalog indices or nd/vd pairs.
Design input: a physical prescription or the static bundle's enriched JSON.

Comparator paths are relative to comparator.json. Each of its two lenses
can supply design, psf (display PNG), centered otf_mag (square array or
.npy), psnr_db keyed by exposure, slanted_edge_mtf50_lpmm and
dead_leaves_acutance. Alternatively use a linear psf_rgb array and the
experiment's regimes records. The original bundle's sources can resolve
these from results/visual_samples and results/<stage>.json.

Use --synthetic-smoke for a labeled preview. It never writes production files.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SIZE = (1440, 810)
FPS = 30
PAPER, PANEL, INK, MUTED = "#FAF9F5", "#EFEEE5", "#1D1D1F", "#6C6B67"
CROWN, FLINT, THIRD = "#D4E2DF", "#EED4CB", "#E5CDD4"
ROSE, SAGE, BLUE, CORAL = "#C46586", "#788D5D", "#689BCC", "#D87756"
WAVES = (0, 1, 3, 4, 6)
HUES = (ROSE, BLUE, SAGE, MUTED, CORAL)
LEVELS = ("100", "1000", "10000")
FIELDS = ("curvs", "conics", "a4s", "a6s", "a8s", "semi_diams", "thicks_base",
          "cam_gaps_mm", "stop_radii_mm", "n7", "abbe")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def smooth(t, a, b):
    u = min(1., max(0., (t-a)/(b-a)))
    return u*u*(3-2*u)


@lru_cache(None)
def font(size, bold):
    name = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        from importlib.util import find_spec
        mpl = find_spec("matplotlib")
        if mpl:
            path = Path(mpl.origin).parent / "mpl-data/fonts/ttf" / name
            return ImageFont.truetype(str(path), size)
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size, index=int(bold))


class Canvas:
    def __init__(self, scale, base=None):
        self.s = scale
        self.im = base.copy() if base else Image.new("RGB", (1440*scale, 810*scale), PAPER)
        self.draw = ImageDraw.Draw(self.im)

    def xy(self, x, y):
        return round(self.s*x), round(self.s*y)

    def text(self, x, y, label, size=20, color=INK, bold=False, anchor="mm"):
        self.draw.text(self.xy(x, y), str(label), font=font(size*self.s, bold),
                       fill=color, anchor=anchor)

    def line(self, points, color=MUTED, width=1):
        self.draw.line([self.xy(*p) for p in points], fill=color,
                       width=max(1, round(width*self.s)), joint="curve")

    def box(self, x, y, w, h, color=PANEL, radius=16):
        self.draw.rounded_rectangle((*self.xy(x, y), *self.xy(x+w, y+h)),
                                    round(radius*self.s), fill=color)

    def dot(self, x, y, r, color):
        self.draw.ellipse((*self.xy(x-r, y-r), *self.xy(x+r, y+r)), fill=color)

    def paste(self, image, cx, cy, side, nearest=False):
        w, h = image.size
        factor = side*self.s/max(w, h)
        resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
        im = image.resize((round(w*factor), round(h*factor)), resample)
        x, y = self.xy(cx, cy)
        self.im.paste(im, (x-im.width//2, y-im.height//2))


@lru_cache(None)
def glasses():
    return load(HERE.parent / "src/catalog_frozen.json")["glasses"]


def pair(row):
    if isinstance(row, dict):
        return row.get("nd",row.get("n_d")), row.get("vd",row.get("v_d"))
    return row[:2]


def prescription(doc, base=None, catalog=None):
    p = {**(base or {}), **doc.get("prescription", doc)}
    n = len(p["curvs"])
    table = doc.get("n_table_7", doc.get("n7", p.get("n_table_7", p.get("n7"))))
    if table is None:
        library = {(g["name"], g["catalog"]): g["n7"] for g in glasses()}
        table = [[1]*7] + [[1]*7 if g == "air" else library[g, c]
                           for g, c in zip(p["glasses"], p["glass_catalogs"], strict=True)]
    tab = np.asarray(table, float)
    if tab.shape == (7, n+1):
        tab = tab.T
    if tab.shape != (n+1, 7) or not np.all(np.isfinite(tab) & (tab >= 1)):
        raise ValueError("Expected seven indices for object air and each successive medium")
    p["n7"] = tab
    p["cam_knots_t"] = p.get("cam_knots_t", np.linspace(0, 1, len(p["cam_gaps_mm"])))
    a = np.array([e[0] for e in p["elements"]])
    nd = tab[a+1, 4]
    vd = (nd-1)/(tab[a+1, 1]-tab[a+1, 6])
    if "glass_nd_lat" in doc:
        nd, vd = (np.array(doc[k]) for k in ("glass_nd_lat", "glass_vd_lat"))
        if len(nd) != len(a):
            nd, vd = nd[a], vd[a]
    p["abbe"] = np.column_stack((nd, vd))
    if catalog is not None and "glass_idx" in doc:
        ids = np.asarray(doc["glass_idx"],dtype=int)
        if len(ids) != len(a):
            ids = ids[a]
        mode = str(doc.get("glass_mode","")).lower()
        if mode in ("catalog","exact","discrete","snapped","exact_catalog"):
            valid = (ids>=0) & (ids<len(catalog))
            p["abbe"][valid] = catalog[ids[valid]]
    for k in FIELDS:
        p[k] = np.asarray(p[k], float)
        if not np.isfinite(p[k]).all():
            raise ValueError(f"Nonfinite {k}")
    return p


def cam(p, u):
    gaps = p["thicks_base"].copy()
    if u == 0:
        values, iris = p["cam_gaps_mm"][0], p["stop_radii_mm"][0]
    else:
        knots = p["cam_knots_t"]
        values = PchipInterpolator(knots, p["cam_gaps_mm"])(u)
        iris = float(PchipInterpolator(knots, p["stop_radii_mm"])(u))
    gaps[p["zoom_gap_indices"]] = values
    # The last translation ends at the image plane. Keep that plane at z=0.
    return -np.cumsum(gaps[::-1])[::-1], iris


def sag(p, i, y):
    c, k, a, b, e = (p[key][i] for key in FIELDS[:5])
    r = y*y
    q = np.sqrt(np.maximum(1e-12, 1-(1+k)*c*c*r))
    return c*r/(1+q)+r*r*(a+r*(b+r*e)), y*(c/q+r*(4*a+r*(6*b+8*r*e)))


def rays(p, z, iris):
    """Trace three meridional fields. Never move a ray endpoint to mask defocus."""
    a, b, c, d = 1., 0., 0., 1.
    for i, cv in enumerate(p["curvs"]):
        if i == p["stop_idx"]:
            pupil, entrance = abs(a), b/a
        n, m = p["n7"][i:i+2, 4]
        c, d = (n*c-(m-n)*cv*a)/m, (n*d-(m-n)*cv*b)/m
        if i+1 < len(z):
            a, b = a+c*(z[i+1]-z[i]), b+d*(z[i+1]-z[i])
    field = np.repeat([0., -0.34, 0.34], 10)
    wave = np.tile(WAVES, 6)
    slope = -field*21.633*c
    y = np.tile(np.linspace(-.86, .86, 10), 3)*iris/pupil - entrance*slope
    x = np.full_like(y, z[0]-12)
    y -= slope*12
    path = [(x, y)]
    ok = np.ones(len(y), bool)
    for i, vertex in enumerate(z):
        limit = min(p["semi_diams"][i], iris) if i == p["stop_idx"] else p["semi_diams"][i]
        y0 = y+(vertex-x)*slope
        y = y0.copy()
        for _ in range(8):
            h, grad = sag(p, i, y)
            err = y-y0-slope*h
            if np.max(abs(err)) < 1e-10:
                break
            y -= np.clip(err/np.where(abs(1-slope*grad)>1e-9, 1-slope*grad, 1), -20, 20)
        h, grad = sag(p, i, y)
        ok &= (abs(y) <= limit+1e-7) & (abs(y-y0-slope*h) < 1e-7)
        ok &= (1+p["conics"][i])*(p["curvs"][i]*y)**2 < 1
        normal = -np.arctan(grad)
        sine = np.sin(np.arctan(slope)-normal)*p["n7"][i,wave]/p["n7"][i+1,wave]
        angle = normal+np.arcsin(np.clip(sine, -1, 1))
        ok &= (abs(sine)<1) & (abs(angle)<math.pi/2)
        slope = np.where(ok, np.tan(angle), 0.)
        x, y = vertex+h, np.where(ok, y, 0.)
        path.append((x, y))
    path.append((np.zeros_like(y), y-x*slope))
    return np.array(path).transpose(2,0,1), ok, -1/c


def section(cv, p, state, sensor, cy, scale, reveal=1.):
    z, iris = state
    for i, (front, back, _) in enumerate(p["elements"]):
        sides = []
        for j, sign in ((front, 1), (back, -1)):
            r = p["semi_diams"][j]
            yy = np.linspace(-r, r, 101)*sign
            xx = z[j]+sag(p, j, yy)[0]
            sides.extend(cv.xy(sensor+x*scale, cy-y*scale) for x, y in zip(xx, yy))
        v = p["abbe"][i,1]
        fill = CROWN if v >= 50 else FLINT if v >= 35 else THIRD
        cv.draw.polygon(sides, fill=fill)
        cv.draw.line(sides+[sides[0]], fill=MUTED, width=cv.s)
    cv.line([(sensor+(z[0]-12)*scale, cy), (sensor, cy)], MUTED, .55)
    paths, ok, focal = rays(p, z, iris)
    for j in np.flatnonzero(ok):
        pts = [(sensor+x*scale, cy-y*scale) for x, y in paths[j]]
        if reveal < 1:
            cutoff = sensor+(z[0]-12)*scale*(1-reveal)
            for k, (x, y) in enumerate(pts[1:], 1):
                if x > cutoff:
                    x0, y0 = pts[k-1]
                    pts = pts[:k]+[(cutoff, y0+(y-y0)*(cutoff-x0)/(x-x0))]
                    break
        cv.line(pts, HUES[j%5], .85)
    x = sensor+z[p["stop_idx"]]*scale
    for sign in (-1, 1):
        cv.line([(x, cy+sign*iris*scale), (x, cy+sign*(iris+6)*scale)], INK, 3)
    cv.box(sensor, cy-18*scale, 5, 36*scale, INK, 1)
    return np.where(ok[:10],paths[:10,-1,1],np.nan), focal


def preview_trace(p, point):
    """Perturb the fixture in memory. Compute preview RMS from the on-axis rays."""
    catalog = np.array([pair(g) for g in glasses()])
    candidates = [np.argsort(np.sum(((catalog-v)/[.15,30])**2, axis=1))[:6].tolist()
                  for v in p["abbe"]]
    frames = []
    for i in range(32):
        q = p.copy()
        q["curvs"] = p["curvs"].copy()
        q["curvs"][0] += .005*(1-min(i/12, 1))**2
        q["a4s"] = p["a4s"]*min(i/17, 1)
        offset = np.sin(np.arange(len(p["elements"]))[:,None]+[1,2])*[.04, 9]
        q["abbe"] = p["abbe"]+offset*(1-smooth(i, 12, 24)*.84)
        q["stage_name"] = ("geometry" if i<12 else "aspheres" if i<24 else
                           "snap" if i<26 else "polish")
        if i >= 24:
            q["snap_candidates"] = candidates
            q["abbe"] = p["abbe"]
        paths, ok, _ = rays(q, *cam(q, 0))
        q["rms_spot_um"] = float(np.sqrt(np.mean(paths[:10,-1,1][ok[:10]]**2))*1000)
        frames.append(q)
    return frames, catalog, point


def summary(doc, p):
    gates = doc.get("gates", doc.get("gates_passed"))
    if isinstance(gates, dict):
        gates = list(gates.values())
    if isinstance(gates, list):
        if not all(isinstance(g, bool) for g in gates):
            raise ValueError("Expected measured M0 gate flags")
        gates = f"{sum(gates)}/{len(gates)}"
    elif isinstance(gates, int):
        gates = f"{gates}/{doc.get('gates_total', 19)}"
    q = doc.get("efficacy", doc).get("Q30_mtf_mean", doc.get("q30", doc.get("Q30", doc.get("q"))))
    mass = doc.get("physical_efficiency", doc).get("bare_glass_mass_g", doc.get("mass_g",doc.get("mass", p.get("mass"))))
    if None in (gates, q, mass):
        raise ValueError("Missing M0 gates, Q30 or bare glass mass")
    return f"{gates} gates", f"Q30   {q}", f"{mass} g bare glass"


def candidate_map(frames, catalog):
    result = {}
    starts = [e[0] for e in frames[0]["elements"]]
    for frame in frames:
        rows = frame.get("snap_candidates")
        if not rows:
            continue
        if isinstance(rows, dict):
            if "candidates" in rows:
                rows = [rows]
            else:
                key = "surface" if all(int(k) in starts for k in rows) else "element_idx"
                rows = [{key:int(k), "candidates":v} for k, v in rows.items()]
        for j, row in enumerate(rows):
            if not row:
                continue
            if isinstance(row, dict):
                idx = row.get("element_idx", row.get("element", j))
                s = row.get("surface", row.get("surface_idx", row.get("s1")))
                if s is not None:
                    idx = starts.index(s)
                row = row.get("candidates", row.get("indices",row.get("candidate_indices")))
            else:
                idx = starts.index(j) if len(rows) > len(starts) else j
            if not row or len(row) != 6:
                raise ValueError(f"Expected six recorded candidates for element {idx}")
            result[idx] = [catalog[v] if isinstance(v, int) else pair(v) for v in row]
    if set(result) != set(range(len(starts))):
        raise ValueError("Missing snap_candidates for one or more elements")
    return result


def timeline(frames):
    names = [str(f.get("stage_name", "")).lower() for f in frames]
    n = len(frames)
    def first(pattern, default):
        return next((i for i, name in enumerate(names) if re.search(pattern, name)), default)
    polish = min(n-1, first("final|exact|polish", round(.85*n)))
    snap = first("snap|rounding", next((i for i,f in enumerate(frames)
                                      if f.get("snap_candidates")), round(.75*n)))
    snap = max(2, min(snap, n-1))
    asphere = first("asph|continuous|glass|stage[_ ]?2", round(.4*n))
    return [0, max(0, min(asphere-1, snap-2)), snap-1, max(snap, polish-1), n-1]


def blend_at(t, start, end, left, right):
    if t <= start:
        return left()
    if t >= end:
        return right()
    return Image.blend(left(), right(), smooth(t, start, end))


class Optimization:
    duration, bitrate, poster = 12, 1850, 5.85

    def __init__(self, args):
        self.s, self.smoke = args.scale, args.synthetic_smoke
        source = load(args.design_json)
        self.p = prescription(source)
        if self.smoke:
            point = next(row for row in load(DATA/"frontier.json")["points"]
                         if Path(row["url"]).name == args.design_json.name)
            self.frames, self.catalog, m0 = preview_trace(self.p, point)
        else:
            doc = load(args.trace_json)
            rows = doc.get("keyframes", doc.get("frames", doc.get("trace")))
            if not rows or len(rows)<3:
                raise ValueError("Trace requires ordered optimization keyframes")
            cloud = doc.get("catalog", doc.get("catalog_nd_vd", doc.get("catalog_abbe",doc.get("catalog_scatter"))))
            if isinstance(cloud, dict):
                cloud = cloud["glasses"] if "glasses" in cloud else list(zip(cloud["nd"], cloud["vd"]))
            self.catalog = np.array([pair(g) for g in (cloud or glasses())], float)
            if not np.isfinite(self.catalog).all():
                raise ValueError("Expected finite nd and vd catalog pairs")
            self.frames = [prescription(row, self.p, self.catalog) for row in rows]
            m0 = doc.get("m0", doc.get("m0_summary", doc.get("summary", source.get("m0", doc))))
        self.labels = summary(m0, self.p)
        self.candidates = candidate_map(self.frames, self.catalog)
        self.knots = timeline(self.frames)
        self.rms = np.asarray([q["rms_spot_um"] for q in self.frames], float)
        if self.rms.ndim != 1 or not np.all(np.isfinite(self.rms) & (self.rms>=0)):
            raise ValueError("Expected one fixed-condition RMS radius per checkpoint")
        states = [cam(self.p, u)[0] for u in np.linspace(0,1,101)]
        length = max(-z[0] for z in states)
        height = max(self.p["semi_diams"])
        self.radius = 0.
        for q in self.frames:
            z, iris = cam(q, 0)
            length, height = max(length, -z[0]), max(height, max(q["semi_diams"]))
            paths, ok, _ = rays(q, z, iris)
            self.radius = max(self.radius, np.max(abs(paths[:10,-1,1][ok[:10]]), initial=0))
        self.radius = max(1, math.ceil(self.radius*1000))
        self.scale = min(802/(length+12), 185/height)
        groups = {}
        for a, _, g in self.p["elements"]:
            groups.setdefault(g, a)
        self.travel = np.array(states)[:, list(groups.values())]
        self.travel -= self.travel[0].copy()
        self.opening = self.intro()

    def canvas(self, title="From Specification to Glass"):
        cv = Canvas(self.s)
        cv.text(60, 62, title, 36, bold=True, anchor="lm")
        cv.box(937, 132, 447, 416)
        if self.smoke:
            cv.text(1380, 768, "Synthetic preview", color=MUTED, anchor="rm")
        return cv

    def sensor(self, cv):
        cv.text(855, 555, "Sensor", color=MUTED)
        for j, letter in enumerate("gFedC"):
            cv.dot(310+j*75, 555, 5, HUES[j])
            cv.text(331+j*75, 555, letter)

    def intro(self):
        cv = self.canvas()
        h = 18*self.scale
        cv.box(855, 332-h, 5, 2*h, INK, 1)
        cv.line([(70,332), (855,332)], MUTED, .6)
        cv.text(104, 243, "24–70 mm  f/4", 36, bold=True, anchor="lm")
        cv.text(104, 410, "Full-frame sensor", 25, anchor="lm")
        cv.text(855, 555, "Sensor", color=MUTED)
        for i, text in enumerate(("Nikon Z mount", "BFD ≥ 16.5 mm", "19 design gates")):
            cv.text(1160, 225+110*i, text, 25, bold=i==0)
        for i in range(19):
            cv.dot(1016+16*i, 487, 4, MUTED)
        return cv.im

    def spot(self, cv, hits):
        cv.text(1160, 178, "On-axis ray intercepts", 25, bold=True)
        cv.line([(1000,341), (1320,341)])
        cv.line([(1160,210), (1160,472)])
        # Rotational symmetry gives the same radius at each pupil azimuth.
        for j, hit in enumerate(hits):
            if not np.isfinite(hit):
                continue
            r = 126*hit*1000/self.radius
            for angle in np.arange(24)*math.pi/12:
                cv.dot(1160+r*math.cos(angle), 341+r*math.sin(angle), 2.6, HUES[j%5])
        cv.text(1160, 506, f"Outer radius   {self.radius} µm", color=MUTED)

    def abbe(self, cv, q, t):
        cv.text(1160, 178, "Schott and Ohara", 25, bold=True)
        def xy(n, v):
            return 1030+(100-v)*3.45, 456-(n-1.4)*337
        for n in (1.4, 1.6, 1.8, 2.0):
            y = xy(n, 100)[1]
            cv.line([(1030,y), (1340,y)], PAPER, 2)
            cv.text(1016, y, f"{n:.1f}", color=MUTED, anchor="rm")
        cv.text(992, 223, "nd", bold=True)
        for v in (100, 80, 60, 40, 20):
            cv.text(xy(1,v)[0], 482, v, color=MUTED)
        cv.text(1180, 518, "Abbe number  Vd")
        for g in self.catalog:
            cv.dot(*xy(*g), 2.6, MUTED)
        for i, (_, _, group) in enumerate(q["elements"]):
            start = (6.4 if group <= 2 else 7.1) + .07*i/len(q["elements"])
            u = smooth(t, start+.36, start+.60)
            dot = q["abbe"][i]
            if t >= 6.4:
                origin = self.frames[self.knots[2]]["abbe"][i]
                dot = origin*(1-u)+self.p["abbe"][i]*u
                if start <= t < start+.51:
                    for cand in self.candidates[i]:
                        cv.line([xy(*origin), xy(*cand)], CORAL)
                        cv.dot(*xy(*cand), 4.4, CORAL)
            cv.dot(*xy(*dot), 6, SAGE if u == 1 else ROSE)

    def history(self, cv, idx):
        cv.text(60, 622, "RMS spot radius", 25, bold=True, anchor="lm")
        cv.text(60, 674, f"{self.rms[idx]:.3f} µm", 25, anchor="lm")
        top = max(self.rms.max(), .001)
        pts = [(378+966*j/(len(self.rms)-1), 717-112*v/top) for j,v in enumerate(self.rms)]
        for y, label in ((605, f"{top:.3g}"), (717, "0")):
            cv.line([(378,y), (1344,y)], PANEL, 2)
            cv.text(360, y, label, color=MUTED, anchor="rm")
        if idx:
            cv.line(pts[:idx+1], INK, 2)
        for dot in pts[:idx+1]:
            cv.dot(*dot, 3, INK)
        cv.dot(*pts[idx], 6, ROSE)
        cv.text(860, 762, f"Checkpoint   {idx+1} / {len(pts)}", color=MUTED)

    def zoom(self, cv, u, focal):
        cv.text(1160, 178, "Focal length", 25, bold=True)
        cv.text(1160, 277, f"{focal:.1f} mm", 36, bold=True)
        cv.line([(995,380),(1325,380)], MUTED, 2)
        for f in (24, 35, 50, 70):
            x = 995+330*(f-24)/46
            cv.line([(x,370),(x,390)], INK, 2)
            cv.text(x,423,f)
        cv.dot(995+330*(focal-24)/46,380,9,ROSE)
        cv.text(60, 637, "Group travel", 25, bold=True, anchor="lm")
        cv.text(60, 688, "Relative to 24 mm", color=MUTED, anchor="lm")
        lo, hi = self.travel.min(), self.travel.max()
        for v in (lo, 0, hi):
            y = 728-124*(v-lo)/max(hi-lo, 1)
            cv.line([(400,y),(1344,y)], PANEL, 2)
            cv.text(382,y,f"{v:.0f} mm",color=MUTED,anchor="rm")
        for i, values in enumerate(self.travel.T):
            pts = [(400+9.44*j,728-124*(v-lo)/max(hi-lo,1)) for j,v in enumerate(values)]
            color = HUES[i%5]
            cv.line(pts, color, 2)
            cv.dot(400+944*u, np.interp(100*u, np.arange(101), np.array(pts)[:,1]), 6, color)
            cv.dot(62+i*66, 743, 5, color)
            cv.text(92+i*66, 743, f"G{i+1}")
        cv.text(872, 766, "Zoom position", color=MUTED)

    def scene(self, t):
        step = np.interp(t, [2.2, 4.4, 6.4, 7.8, 8.85], self.knots)
        i = int(step)
        a, b = self.frames[i], self.frames[min(i+1,len(self.frames)-1)]
        w = step-i
        if t >= 8.85:
            b, w = self.p, smooth(t, 8.85, 9)
        q = {**a, **{k: a[k]*(1-w)+b[k]*w for k in FIELDS}}
        if t >= 9:
            q = self.p
        u = smooth(t, 9, 11.6)
        labels = ("From Specification to Glass", "Geometry continuation", "Aspheres and continuous glass",
                  "Catalog selection   1 / 2", "Catalog selection   2 / 2", "Catalog polish", "Continuous zoom")
        stage = np.searchsorted([2.2,4.4,6.4,7.1,7.8,9],t,side="right")
        cv = self.canvas(labels[stage])
        hits, focal = section(cv, q, cam(q,u), 855,332,self.scale)
        self.sensor(cv)
        if t >= 9:
            self.zoom(cv, u, focal)
        else:
            self.history(cv, i)
            if t >= 7.8:
                cv.text(1160, 208, "M0 evaluation", 25, bold=True)
                for j, label in enumerate(self.labels):
                    cv.text(1160, 301+j*77,label,25)
            elif t < 4.4:
                self.spot(cv, hits)
            elif t < 4.8:
                other = Canvas(self.s,cv.im)
                self.spot(cv,hits)
                self.abbe(other,q,t)
                return Image.blend(cv.im, other.im, smooth(t,4.4,4.8))
            else:
                self.abbe(cv,q,t)
        return cv.im

    def frame(self, t):
        if t < 2.2:
            return blend_at(t, 1, 2.2, lambda: self.opening, lambda: self.scene(t))
        return blend_at(t, 11.6, 12-1/FPS, lambda: self.scene(t), lambda: self.opening)


def rgb_image(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def array_asset(root, value):
    if isinstance(value, str):
        path = root/value
        value = np.load(path, allow_pickle=False) if path.suffix == ".npy" else load(path)
    return np.asarray(value, float)


def transfer(root, lens, psf, smoke):
    """Use a centered magnitude array or Fourier transform linear, full PSFs."""
    mag = lens.get("otf_mag", lens.get("otf_magnitude", lens.get("otf_mag_2d",lens.get("otf_2d"))))
    if mag is not None:
        mag = array_asset(root, mag)
    else:
        rgb = lens.get("psf_rgb", lens.get("psf_linear"))
        if rgb is None:
            if not smoke:
                raise ValueError("Supply 2D otf_mag or linear psf_rgb for both lenses")
            # Invert only the synthetic preview writer's display exponent.
            rgb = (np.asarray(psf)/255.)**2.5
        rgb = array_asset(root, rgb)
        if rgb.ndim == 3 and rgb.shape[-1] == 3:
            rgb = rgb.transpose(2,0,1)
        if rgb.ndim == 3:
            rgb = np.tensordot([.2126,.7152,.0722], rgb, axes=1)
        size = max(256, *rgb.shape)
        mag = abs(np.fft.fftshift(np.fft.fft2(rgb, s=(size,size), axes=(-2,-1))))
    if mag.ndim == 3:
        mag = np.mean(mag, axis=0 if mag.shape[0]==3 else -1)
    if mag.ndim != 2 or mag.shape[0] != mag.shape[1] or not np.all(np.isfinite(mag)):
        raise ValueError("Expected a square finite 2D OTF magnitude")
    n = len(mag)
    mid = n//2
    if mag[0,0] > mag[mid,mid] and np.isclose(mag[0,0], mag.max()):
        mag = np.fft.fftshift(mag)
    if mid<2 or mag[mid,mid]<=0 or mag.min()<0 or mag.max()>mag[mid,mid]*1.001:
        raise ValueError("Invalid OTF magnitude or DC position")
    mag = mag/mag[mid,mid]
    yy, xx = np.indices(mag.shape)-mid
    bins = np.rint(np.hypot(xx,yy)).astype(int).ravel()
    radial = np.bincount(bins, mag.ravel())/np.maximum(1,np.bincount(bins))
    lo, hi = (np.array(list(bytes.fromhex(c[1:])))
              for c in (PANEL,INK))
    heat = np.rint(lo+(hi-lo)*mag[:,:,None]).clip(0,255).astype("uint8")
    return Image.fromarray(heat), radial[:mid+1]


def source_data(source, root):
    """Resolve legacy visual sample links without pairing unrelated seeds."""
    folder = HERE.parent/"results"/source
    meta = load(folder/"psf_mtf.json")
    rel = folder.relative_to(HERE.parent/"results"/"visual_samples").parts
    name, stage = rel[0], rel[1]
    branch, seed = meta["branch"], meta["seed"]
    method = "Ours_EESB_LM" if branch == "base_optical" else branch
    design = root/"designs"/f"{name}-{method}_s{seed}.json"
    idx = min(1, len(meta["images"])-1)
    z, field = meta["zoom_field_indices"][idx]
    bank = meta["psf_bank"]
    rows = load(HERE.parent/"results"/f"{stage}.json")["specs"][name]["rows"]
    results = next(r for r in rows if r["seed"]==seed)["restoration"][branch]
    return dict(results, design=str(design.resolve()), psf_rgb=bank["psfs"][z][field],
                image_index=idx, zoom_t=z/(len(bank["psfs"])-1), pixel_pitch_um=meta["pixel_pitch_um"])


def measured(lens, crops, key, index):
    level = LEVELS[index]
    crop = crops[level]
    values = lens.get("psnr_db", lens.get("psnr", {}))
    value = values.get(level) if isinstance(values, dict) else values[index]
    if value is None:
        value = crop.get("psnr_db", crop.get("psnr", {})).get(key, crop.get(key+"_psnr_db"))
    if value is None and isinstance(crop[key], dict):
        value = crop[key].get("psnr_db")
    if value is None:
        regime = lens.get("regimes", {}).get(("low","mid","bright")[index], {})
        if "per_img_psnr_net" in regime:
            value = regime["per_img_psnr_net"][lens.get("image_index",0)]
        else:
            value = regime.get("psnr_db")
    if value is None or not math.isfinite(float(value)):
        raise ValueError(f"Missing measured {key} PSNR at {level} electrons")
    return str(value)


class Codesign:
    duration, bitrate, poster = 10, 2300, 1.6
    centers = (379,1061)

    def __init__(self, args):
        self.s, self.smoke = args.scale, args.synthetic_smoke
        root = args.comparator_json.parent
        doc = load(args.comparator_json)
        if len(doc["lenses"]) != 2:
            raise ValueError("Comparator requires two lenses")
        if not self.smoke and (doc.get("synthetic") or
                               any("fixture-" in str(entry.get("psf")) for entry in doc["lenses"])):
            raise ValueError("Synthetic comparator requires --synthetic-smoke")
        self.lenses = []
        self.crops = []
        self.probes = []
        states = []
        for i, key in enumerate(("optical","light")):
            lens = doc["lenses"][i].copy()
            if self.smoke:
                point = load(root/"frontier.json")["points"][i]
                lens.update(design=point["url"], psnr_db={k:round(v,3) for k,v in point["psnr"].items()})
            elif "sources" in doc and not {"design","design_json","design_url"} & lens.keys() and "designs" not in doc:
                lens = {**source_data(doc["sources"][i], root), **lens}
            design = lens.get("design", lens.get("design_json", lens.get("design_url")))
            if design is None:
                ds = doc["designs"]
                design = ds[key] if isinstance(ds,dict) else ds[i]
            p = prescription(load(root/design) if isinstance(design,str) else design)
            mass = lens.get("bare_glass_mass_g", lens.get("mass", p.get("mass",p.get("bare_glass_mass_g"))))
            if mass is None:
                raise ValueError(f"Missing bare glass mass for {key}")
            u = lens.get("zoom_t", doc.get("zoom_t", 0))
            focal = lens.get("focal_mm", doc.get("focal_mm", doc.get("focal_length_mm")))
            if focal is not None:
                u = math.log(focal/p.get("f_min",24))/math.log(p.get("f_max",70)/p.get("f_min",24))
            if not 0 <= u <= 1:
                raise ValueError("Comparator focal length outside the design's zoom range")
            state = cam(p, u)
            focal = rays(p,*state)[2]
            states.append((focal, lens.get("pixel_pitch_um",doc.get("pixel_pitch_um",4.4))))
            psf = rgb_image(root/lens["psf"])
            heat, radial = transfer(root, lens, psf, self.smoke)
            self.lenses.append((p, state, mass, psf, heat, radial))
            metrics = {**lens, **lens.get("metrics", {})}
            if "metrics" in doc:
                entries = doc["metrics"]
                metrics.update(entries[i] if isinstance(entries,list) else entries.get(key,{}))
            samples = []
            for j, level in enumerate(LEVELS):
                asset = doc["crops"][level][key]
                url = asset if isinstance(asset, str) else asset["url"]
                samples.append((rgb_image(root/url), measured(metrics,doc["crops"],key,j)))
            self.crops.append(samples)
            mtf = metrics.get("slanted_edge_mtf50_lpmm", metrics.get("mtf50_lpmm"))
            acu = metrics.get("dead_leaves_acutance", metrics.get("acutance"))
            if not self.smoke and None in (mtf,acu):
                raise ValueError(f"Missing slanted-edge MTF50 or dead-leaves acutance for {key}")
            self.probes.append((mtf, acu, metrics.get("probe_electrons", doc.get("probe_electrons",1000))))
        if not np.isclose(states[0][0], states[1][0], rtol=.015) or states[0][1] != states[1][1]:
            raise ValueError("Lens focal lengths or pixel pitches do not match")
        if len({im.size for samples in self.crops for im,_ in samples}) != 1:
            raise ValueError("Mismatched restoration crop sizes")
        self.focal, self.pitch = states[0]
        self.scale = min(min(536/(12-z[0]), 116/max(p["semi_diams"]))
                         for p,(z,_),*_ in self.lenses)
        self.base = self.header()
        self.opening = self.optics(0)
        self.restored = [self.crop(i) for i in range(3)]

    def header(self):
        cv = Canvas(self.s)
        cv.text(720,57,"What Survives the Lens?",36,bold=True)
        for i, cx in enumerate(self.centers):
            p, _, mass, *_ = self.lenses[i]
            label = ("Pure Optical", "Lightweight Co-Design")[i]
            cv.text(cx,136,label,25,bold=True)
            cv.text(cx,767,f"{len(p['elements'])} elements, {mass} g bare glass",color=MUTED)
        if self.smoke:
            cv.text(1384,773,"Synthetic preview",color=MUTED,anchor="rm")
        return cv.im

    def optics(self, t):
        cv = Canvas(self.s,self.base)
        for cx,(p,state,_,psf,*_) in zip(self.centers,self.lenses):
            section(cv,p,state,cx+270,327,self.scale,.12+.88*smooth(t,0,1.16))
            cv.paste(psf,cx,567,196,nearest=True)
            cv.text(cx,698,"RGB point spread function",25)
        cv.text(720,767,f"{self.focal:.1f} mm",color=MUTED)
        return cv.im

    def frequency(self,t):
        cv = Canvas(self.s,self.base)
        u = .28+.62*smooth(t,2.05,3.85)
        for cx, (*_,heat,radial) in zip(self.centers,self.lenses):
            cv.paste(heat,cx,348,248)
            radius = u*124
            x,y = cv.xy(cx,348)
            r = round(radius*self.s)
            cv.draw.ellipse((x-r,y-r,x+r,y+r),outline=ROSE,width=2*self.s)
            cv.text(cx,503,"2D OTF magnitude",color=MUTED)
            x0 = cx-213
            for v in (0,.5,1):
                y = 675-124*v
                cv.line([(x0,y),(x0+440,y)],PANEL,2)
                cv.text(x0-16,y,f"{v:g}",color=MUTED,anchor="rm")
            axis = np.arange(len(radial))*2/heat.width
            cv.line(zip(x0+440*axis,675-124*radial),INK,2.5)
            x = x0+440*u
            cv.line([(x,551),(x,675)],ROSE,1.5)
            val = np.interp(u,axis,radial)
            cv.dot(x,675-124*val,6,ROSE)
            cv.text(cx,717,f"Radial MTF   {val:.3f}",25)
        cv.text(720,766,f"{500*u/self.pitch:.1f} lp/mm",color=MUTED)
        return cv.im

    def crop(self, index):
        cv = Canvas(self.s,self.base)
        for i, cx in enumerate(self.centers):
            image,score = self.crops[i][index]
            cv.paste(image,cx,406,402)
            cv.text(cx,644,f"PSNR   {score} dB",25,bold=True)
            if index == 2:
                mtf, acu, electrons = self.probes[i]
                if None in (mtf, acu):
                    cv.text(cx,694,"MTF50 and acutance unavailable",color=MUTED)
                else:
                    cv.text(cx,687,f"Slanted-edge MTF50   {mtf} lp/mm",color=MUTED)
                    cv.text(cx,719,f"Dead-leaves acutance   {acu}    ·    {electrons:,} e⁻ probes",color=MUTED)
        level = int(LEVELS[index])
        light = ("Low light", "Mid light", "Bright light")[index]
        cv.text(720,767,f"{light}    ·    {level:,} e⁻    ·    Bayer restoration in linear RGB",25)
        return cv.im

    def frame(self,t):
        if t < 2.24:
            return blend_at(t,2,2.24,lambda:self.optics(t),lambda:self.frequency(t))
        if t < 4.24:
            return blend_at(t,4,4.24,lambda:self.frequency(t),lambda:self.restored[0])
        if t < 6:
            return self.restored[0]
        if t < 8:
            return self.restored[1]
        return blend_at(t,9.5,10-1/FPS,lambda:self.restored[2],lambda:self.opening)


def render(movie, t):
    image = movie.frame(t)
    if image.size != SIZE:
        image = image.resize(SIZE, Image.Resampling.LANCZOS)
    if image.mode != "RGB" or np.asarray(image).shape != (810,1440,3):
        raise ValueError(f"Invalid frame at {t:g}s")
    return image


def posters(image, stem):
    for fmt in ("png", "webp"):
        path = stem.with_suffix("."+fmt)
        for colors in (None, 256, 192, 128, 96, 64):
            candidate = image if colors is None else image.quantize(colors, dither=Image.Dither.NONE)
            buf = io.BytesIO()
            if fmt == "png":
                candidate.save(buf, format="PNG", optimize=True)
            else:
                candidate.convert("RGB").save(buf, format="WEBP", lossless=True, method=6)
            if buf.tell() <= 100_000:
                path.write_bytes(buf.getvalue())
                with Image.open(path) as decoded:
                    decoded.load()
                    if decoded.size != SIZE:
                        raise ValueError(f"Invalid poster size for {path}")
                print(f"{path}  {buf.tell():,} bytes")
                break
        else:
            raise ValueError(f"Poster exceeds 100 KB: {path}")


def encoders():
    system = shutil.which("ffmpeg")
    if system:
        yield system
    try:
        import imageio_ffmpeg
        fallback = imageio_ffmpeg.get_ffmpeg_exe()
        if fallback != system:
            yield fallback
    except (ImportError, RuntimeError, OSError) as exc:
        print(f"imageio-ffmpeg unavailable ({exc})", file=sys.stderr)


def encode(tmp, target, bitrate):
    output = tmp/"encoded.mp4"
    for exe in encoders():
        try:
            for rate in (bitrate, int(bitrate*.93)):
                cmd = [exe,"-hide_banner","-loglevel","error","-nostdin","-y",
                       "-framerate",str(FPS),"-i",str(tmp/"%04d.png"),"-map_metadata","-1",
                       "-an","-c:v","libx264","-pix_fmt","yuv420p","-b:v",f"{rate}k",
                       "-preset","slow","-passlogfile",str(tmp/"stats")]
                for flags in (["-pass","1","-f","null",os.devnull],
                              ["-pass","2","-movflags","+faststart",str(output)]):
                    subprocess.run(cmd+flags, check=True, stderr=subprocess.PIPE, text=True)
                size = output.stat().st_size
                if 0 < size < 3_500_000:
                    shutil.move(output,target)
                    print(f"{target}  {size:,} bytes")
                    return True
            raise ValueError(f"{target} exceeds 3.5 MB after bitrate retry")
        except (subprocess.CalledProcessError,OSError) as exc:
            detail = getattr(exc,"stderr",None) or str(exc)
            print(f"Encoder failed ({exe}): {detail.strip().splitlines()[0]}",file=sys.stderr)
    return False


def run(movie, name, args):
    stem = args.out_dir/(name+"-smoke" if args.synthetic_smoke else name)
    n = args.frames if args.synthetic_smoke else FPS*movie.duration
    times = np.linspace(0,movie.duration-1/FPS,n)
    print(f"Rendering {name}, {n} frames", flush=True)
    posters(render(movie,movie.poster),stem)
    with tempfile.TemporaryDirectory(prefix="zoom-video-") as folder:
        tmp = Path(folder)
        first = None
        for i,t in enumerate(times):
            image = render(movie,t)
            if i == 0:
                first = image
            if i == n-1 and not np.array_equal(first,image):
                raise ValueError(f"Loop endpoints differ for {name}")
            image.save(tmp/f"{i:04d}.png",compress_level=1)
        print(f"{name} passed RGB and loop checks",flush=True)
        if not encode(tmp,stem.with_suffix(".mp4"),movie.bitrate):
            if not args.synthetic_smoke:
                raise RuntimeError("No working H.264 encoder. Install ffmpeg or imageio-ffmpeg.")
            print("Smoke MP4 skipped. Frames and posters verified.",file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",choices=("all","optimization","codesign"),default="all")
    parser.add_argument("--trace-json",type=Path,default=DATA/"trace.json")
    parser.add_argument("--design-json",type=Path,default=DATA/"designs/dev_24_70_f4.json")
    parser.add_argument("--comparator-json",type=Path,default=DATA/"comparator.json")
    parser.add_argument("--out-dir",type=Path,default=HERE/"media")
    parser.add_argument("--fast",action="store_true",help="Draw directly at 1440×810")
    parser.add_argument("--synthetic-smoke",action="store_true",help="Render labeled fixture previews")
    parser.add_argument("--frames",type=int,default=10,help="Frames per smoke preview")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    args.scale = 1 if args.fast else 2
    args.out_dir.mkdir(parents=True,exist_ok=True)
    for name, cls in (("optimization",Optimization),("codesign",Codesign)):
        if args.video in ("all",name):
            try:
                run(cls(args),name,args)
            except (OSError,ValueError,RuntimeError,KeyError) as exc:
                parser.error(f"{name}: {exc}")


if __name__ == "__main__":
    main()
