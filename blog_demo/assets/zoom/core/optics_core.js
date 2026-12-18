// Millimetres, direction cosines, and one index row per medium (including object air).
export const wavelengths = { g: 0, F: 1, e: 3, d: 4, C: 6 };

export function pchip(x, y) {
  const n = x.length;
  if (n < 2 || y.length !== n || ![...x, ...y].every(Number.isFinite))
    throw new RangeError('Expected matching finite knots and values');
  const h = x.slice(1).map((v, i) => v - x[i]);
  if (h.some(v => v <= 0)) throw new RangeError('Knots must increase');
  const m = h.map((v, i) => (y[i + 1] - y[i]) / v);
  function endpoint(a, b) {
    const d = ((2 * h[a] + h[b]) * m[a] - h[a] * m[b]) / (h[a] + h[b]);
    if (Math.sign(d) !== Math.sign(m[a])) return 0;
    return Math.sign(m[a]) !== Math.sign(m[b]) && Math.abs(d) > 3 * Math.abs(m[a]) ? 3 * m[a] : d;
  }
  const d = [n === 2 ? m[0] : endpoint(0, 1)];
  for (let i = 1; i < n - 1; i++) {
    const a = m[i - 1], b = m[i], w = 2 * h[i] + h[i - 1], v = h[i] + 2 * h[i - 1];
    d.push(!a || !b || Math.sign(a) !== Math.sign(b) ? 0 : 1 / ((w / a + v / b) / (w + v)));
  }
  d.push(n === 2 ? m[0] : endpoint(n - 2, n - 3));
  const c = h.map((s, i) => (d[i] + d[i + 1] - 2 * m[i]) / s);
  return t => {
    let i = 0;
    while (i < n - 2 && t >= x[i + 1]) i++;
    const u = t - x[i];
    return y[i] + u * (d[i] + u * ((m[i] - d[i]) / h[i] - c[i] + u * c[i] / h[i]));
  };
}

// Propagate the two basis rays and, optionally, the exact derivative of
// the first column with respect to one translation in the product.
export function abcd(p, gaps, wave = wavelengths.d, pivot = -1) {
  let A = 1, B = 0, C = 0, D = 1, dA = 0, dC = 0, ym_stop = 1, ya = 0;
  for (let i = 0; i < p.curvs.length; i++) {
    if (i === p.stop_idx) { ym_stop = A; ya = B; }
    const n = p.n7[i][wave], m = p.n7[i + 1][wave], phi = (m - n) * p.curvs[i];
    C = (n * C - A * phi) / m;
    D = (n * D - B * phi) / m;
    dC = (n * dC - dA * phi) / m;
    if (i + 1 < p.curvs.length) {
      dA += dC * gaps[i] + (i === pivot ? C : 0);
      A += C * gaps[i];
      B += D * gaps[i];
    }
  }
  const safe = v => Math.abs(v) > 1e-12 ? v : 1e-12;
  return { A, B, C, D, dC, efl: -1 / safe(C), bfd: -A / safe(C), epl: ya / safe(ym_stop), ym_stop };
}

export function exactGap(p, gaps, pivot, target) {
  const zero = gaps.slice();
  zero[pivot] = 0;
  const { C, dC } = abcd(p, zero, wavelengths.d, pivot);
  if (Math.abs(dC) < 1e-14 || !(target > 0)) throw new RangeError('Singular zoom constraint');
  return (-1 / target - C) / dC;
}

export function sag(p, i, r2) {
  const c = p.curvs[i], r4 = r2 * r2;
  const q = Math.sqrt(Math.max(1e-6, 1 - (1 + p.conics[i]) * c * c * r2));
  return c * r2 / (1 + q) + p.a4s[i] * r4 + p.a6s[i] * r4 * r2 + p.a8s[i] * r4 * r4;
}

// status 0 reaches the requested plane, 1 clips, 2 misses or reflects.
// A partial trace ends on the last requested surface for chief-ray aiming.
export function traceRay(p, gaps, stop, wave, ray, path = null, end = p.curvs.length, clip = true) {
  let [x, y, z, L, M, N] = ray;
  let vertex = 0, status = 0;
  for (let i = 0; i < end; i++) {
    if (N <= 0.02) { status = 2; break; }
    const c = p.curvs[i], k = p.conics[i], a = p.a4s[i], b = p.a6s[i], e = p.a8s[i];
    const s = -z / N;
    x += L * s; y += M * s; z = 0;
    if (!k && !a && !b && !e) {
      const H = c * (x * x + y * y), F = N - c * (x * L + y * M), G = F * F - c * H;
      if (G > 1e-8) {
        const ds = H / (F + Math.sqrt(G));
        x += L * ds; y += M * ds; z += N * ds;
      }
    } else {
      for (let j = 0; j < 8; j++) {
        const r2 = x * x + y * y, r4 = r2 * r2;
        const q = Math.sqrt(Math.max(1e-6, 1 - (1 + k) * c * c * r2));
        const f = z - sag(p, i, r2);
        const slope = 0.5 * c / q + 2 * a * r2 + 3 * b * r4 + 4 * e * r4 * r2;
        let df = N - 2 * slope * (x * L + y * M);
        if (Math.abs(df) <= 1e-6) df = df < 0 ? -1e-6 : 1e-6;
        const ds = Math.max(-25, Math.min(25, -f / df));
        x += L * ds; y += M * ds; z += N * ds;
        if (Math.abs(f) < 1e-12) break;
      }
    }
    const r2 = x * x + y * y, r4 = r2 * r2, arg = 1 - (1 + k) * c * c * r2;
    const limit = i === p.stop_idx ? Math.min(stop, p.semi_diams[i]) : p.semi_diams[i];
    if (clip && Math.sqrt(r2) > limit + 1e-7) { status = 1; break; }
    if (arg <= 1e-5 || !Number.isFinite(r2 + z) || Math.abs(z - sag(p, i, r2)) > 1e-7) {
      status = 2; break;
    }
    if (path) path.push([vertex + z, y]);
    const n = p.n7[i][wave], m = p.n7[i + 1][wave];
    if (Math.abs(n - m) > 1e-12) {
      const slope = 0.5 * c / Math.sqrt(arg) + 2 * a * r2 + 3 * b * r4 + 4 * e * r4 * r2;
      let nx = -2 * x * slope, ny = -2 * y * slope;
      const len = Math.sqrt(nx * nx + ny * ny + 1);
      nx /= len; ny /= len;
      let nz = 1 / len, ci = L * nx + M * ny + N * nz;
      if (ci < 0) { nx = -nx; ny = -ny; nz = -nz; ci = -ci; }
      const mu = n / m, ct2 = 1 - mu * mu * Math.max(0, 1 - ci * ci);
      if (ct2 <= 1e-5) { status = 2; break; }
      const h = Math.sqrt(ct2) - mu * ci;
      L = mu * L + h * nx; M = mu * M + h * ny; N = mu * N + h * nz;
      const norm = Math.sqrt(L * L + M * M + N * N + 1e-18);
      L /= norm; M /= norm; N /= norm;
    }
    z -= gaps[i];
    vertex += gaps[i];
  }
  if (!status && end === p.curvs.length) {
    if (N <= 0.02) status = 2;
    else {
      x += L * (-z / N); y += M * (-z / N);
      if (path) path.push([vertex, y]);
    }
  }
  return { x, y, L, M, N, status };
}

export function zoomCam(p) {
  const ids = p.zoom_gap_indices, last = p.curvs.length - 1;
  const curves = ids.map((_, j) => pchip(p.cam_knots_t, p.cam_gaps_mm.map(row => row[j])));
  const iris = pchip(p.cam_knots_t, p.stop_radii_mm);
  const target = t => p.f_min * (p.f_max / p.f_min) ** t;
  function sample(t) {
    const g = p.thicks_base.slice();
    ids.forEach((i, j) => { g[i] = curves[j](t); });
    return g;
  }
  // The serialized prescription omits the optimizer's pivot. Prefer a
  // well-conditioned air gap that stays positive throughout the cam.
  const internal = ids.filter(i => i !== last);
  const reference = sample(0);
  let pivot, best = Infinity;
  for (const i of internal) {
    let cost = 0;
    for (let j = 0; j <= 32; j++) {
      const t = j / 32, g = sample(t);
      if (Math.abs(abcd(p, g, wavelengths.d, i).dC) < 1e-14) { cost = Infinity; break; }
      const v = exactGap(p, g, i, target(t));
      cost = Math.max(cost, Math.abs(v - g[i]) + 1e4 * Math.max(0, 0.2 - v));
    }
    if (cost < best) { pivot = i; best = cost; }
  }
  if (pivot === undefined) throw new RangeError('No powered zoom gap');
  reference[pivot] = exactGap(p, reference, pivot, target(0));
  reference[last] = abcd(p, reference).bfd;
  // Move one rigid group relative to its wide position. Opposite changes
  // in its bounding gaps leave every other group fixed in sensor coordinates.
  const tele = sample(1);
  const travel = internal.map((i, j) => {
    const before = internal[j - 1];
    const shift = reference[i] - tele[i];
    return before === undefined ? shift : Math.max(shift, 0.2 - reference[before]);
  });
  const group = travel.reduce((a, v, i) => Math.abs(v) > Math.abs(travel[a]) ? i : a, 0);
  return (t, mode = 'full') => {
    const f = target(t), g = mode === 'variator' ? reference.slice() : sample(t);
    if (mode === 'variator') {
      const i = internal[group], before = internal[group - 1];
      const shift = Math.max(before === undefined ? -Infinity : 0.2 - reference[before],
        reference[i] - curves[ids.indexOf(i)](t));
      g[i] -= shift;
      if (before !== undefined) g[before] += shift;
    } else {
      g[pivot] = exactGap(p, g, pivot, f);
      g[last] = reference[last];
    }
    const optics = abcd(p, g);
    if (mode === 'full') g[last] = optics.bfd;
    return { ...optics, g, f, stop: mode === 'variator' ? iris(0) : iris(t),
      ttl: g.reduce((a, b) => a + b, 0), drift: optics.bfd - g[last] };
  };
}

export function aim(p, state, angle, wave) {
  const { g, stop } = state, { epl, ym_stop } = abcd(p, g, wave);
  const M = Math.sin(angle), N = Math.cos(angle);
  const hit = y => traceRay(p, g, stop, wave, [0, y, 0, 0, M, N], null, p.stop_idx + 1, false);
  let y = -epl * Math.tan(angle), mag = ym_stop;
  for (let j = 0; j < 10; j++) {
    const a = hit(y), b = hit(y + 0.04);
    if (a.status || b.status || Math.abs(b.y - a.y) < 4e-8) break;
    mag = (b.y - a.y) / 0.04;
    if (Math.abs(a.y) < 1e-5) break;
    y += Math.max(-15, Math.min(15, -a.y / mag));
  }
  const rx = stop / Math.max(1e-6, Math.abs(ym_stop));
  const test = traceRay(p, g, stop, wave, [0.05 * rx, y, 0, 0, M, N], null, p.stop_idx + 1, false);
  const width = test.status || !test.x ? rx : Math.abs(0.05 * rx * stop / test.x);
  return (u, v, path) => traceRay(p, g, stop, wave,
    [u * width, y + v * stop / Math.abs(mag), 0, 0, M, N], path);
}
