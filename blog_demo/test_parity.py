"""Compare the browser kernel against SciPy and the frozen Numba evaluator."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import os

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.dont_write_bytecode = True
cache = tempfile.TemporaryDirectory()
os.environ["NUMBA_CACHE_DIR"] = cache.name
import evaluator as ev
from export_prescriptions import dict_to_prescription

NODE = """
import { readFileSync } from 'node:fs';
import { pchip, traceRay, abcd, zoomCam } from './assets/zoom/core/optics_core.js';
const {p, curves, cases, ts} = JSON.parse(readFileSync(0, 'utf8'));
const cam = zoomCam(p);
for (let j = 0; j <= 1000; j++) {
  for (const mode of ['efl','full']) {
    const s = cam(j / 1000, mode);
    if (!(Math.abs(s.efl-s.f)<1e-9) || s.g.some(v=>v<0) || (mode==='full' && s.drift!==0))
      throw new Error('Invalid compensation at '+j);
  }
}
console.log(JSON.stringify({
  curves:curves.map(([x,y])=>ts.map(pchip(x,y))),
  cases:cases.map(({g, stop, wave, rays})=>{
    const {efl,bfd,epl,ym_stop}=abcd(p,g,wave);
    return [[efl,bfd,epl,ym_stop], rays.map(ray=>{
      const {x,y,status}=traceRay(p,g,stop,wave,ray);
      return [x,y,status];
    })];
  })
}));
"""


def main():
    data = HERE / "data"
    p = json.loads((data / json.loads((data / "manifest.json").read_text())["designs"][0]["url"]).read_text())
    presc = dict_to_prescription(p)
    n7, missing, _ = ev.build_7wl_n_table(presc)
    assert not missing and np.array_equal(n7, p["n7"])
    knots = presc.cam_knots_t
    curves = [(knots.tolist(), v.tolist()) for v in [*presc.cam_gaps_mm.T, presc.stop_radii_mm]]
    curves += [([0, 1], [1, -2]), ([0, .04, .25, .9, 1], [3, 3, 9, 1, 1.1])]
    ts = np.linspace(-.05, 1.05, 1025)
    cases, expected = [], []
    # Exercise every even-asphere term even when the seed uses only a subset.
    p["conics"][0], p["a4s"][0], p["a6s"][0], p["a8s"][0] = -.6, 2e-7, -1e-10, 1e-14
    presc = dict_to_prescription(p)
    size = len(presc.curvs)
    zeros = np.zeros((size, 2))
    for t in np.linspace(0, 1, 7):
        g = presc.thicks_base.copy()
        g[presc.zoom_gap_indices] = PchipInterpolator(knots, presc.cam_gaps_mm)(t)
        stop = float(PchipInterpolator(knots, presc.stop_radii_mm)(t))
        for wave in (0, 1, 3, 4, 6):
            n = n7[:, wave].copy()
            parax = ev.paraxial_abcd_np(presc.curvs, g, n, presc.stop_idx)
            efl, _, epl, ym = parax
            rays = []
            for field in (0, .4, .8):
                theta = np.arctan(field*21.633/efl)
                for u in np.linspace(-1.12, 1.12, 9):
                    for v in np.linspace(-1.12, 1.12, 9):
                        rays.append([u*stop/abs(ym), v*stop/abs(ym)-epl*np.tan(theta), 0, 0,
                                     np.sin(theta), np.cos(theta)])
            out = ev._trace_batch_eval_nb(
                *np.array(rays).T.copy(), presc.curvs, g, presc.conics, presc.a4s, presc.a6s,
                presc.a8s, presc.semi_diams, n, zeros, zeros, presc.stop_idx, stop, size, True, False)
            cases.append(dict(g=g.tolist(), stop=stop, wave=wave, rays=rays))
            expected.append((parax, np.stack(out[:2], axis=1), out[5]))
    payload = dict(p=p, ts=ts.tolist(), curves=curves, cases=cases)
    result = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", NODE],
                        cwd=HERE, input=json.dumps(payload), text=True))
    diff = np.max(np.abs(result["curves"] - np.array([PchipInterpolator(x, y)(ts) for x, y in curves])))
    assert diff < 1e-9
    max_ray = max_abcd = 0
    hits = total = 0
    for (matrix, rays), (parax, xy, status) in zip(result["cases"], expected, strict=True):
        max_abcd = max(max_abcd, np.max(np.abs(matrix - np.array(parax))))
        js = np.array(rays)
        np.testing.assert_array_equal(js[:, 2], status)
        valid = status == 0
        assert valid.any()
        hits += valid.sum()
        total += len(status)
        max_ray = max(max_ray, 1000*np.linalg.norm(js[valid, :2] - xy[valid], axis=1).max())
    assert max_abcd < 1e-9 and max_ray < .1 and 0 < hits < total
    print(f"PCHIP {diff:.4g} mm, ABCD {max_abcd:.4g}, intercept {max_ray:.4g} um, "
          f"{hits}/{total} transmitted, all statuses match")


if __name__ == "__main__":
    main()
