import { aim, sag, zoomCam, wavelengths } from '../core/optics_core.js';
import { bind, canvas, colors as C, dot, line, metrics, pills } from '../ui.js';

const spectrum = [[wavelengths.F, C.blue], [wavelengths.e, C.green], [wavelengths.C, C.orange]];
const halfDiagonal = 21.633;

// Both axes use the same scale. Register all vertices relative to the detector.
export function section(el, p, s, span, fans = []) {
  const { c, w, h } = canvas(el);
  const mini = !fans.length;
  const scale = Math.min((w - 32) / (span + 10),
    (h - (mini ? 8 : 46)) / (2 * Math.max(halfDiagonal, ...p.semi_diams)));
  const right = w - (mini ? 5 : 26), mid = h / 2;
  const X = z => right + (z - s.ttl) * scale, Y = y => mid - y * scale;
  let z = 0;
  const vertices = s.g.map(t => { const value = z; z += t; return value; });
  c.setLineDash([4, 5]);
  line(c, [[0, mid], [right, mid]], C.grey);
  c.setLineDash([]);
  for (const [a, b] of p.elements) {
    const n = p.n7[a + 1], abbe = (n[4] - 1) / (n[1] - n[6]);
    c.fillStyle = n[4] >= 1.75 || /LA[KS]/i.test(p.glasses[a]) ? C.high : abbe >= 50 ? C.crown : C.flint;
    c.beginPath();
    for (const i of [a, b]) {
      for (let j = -24; j <= 24; j++) {
        const r = p.semi_diams[i] * j / (i === a ? 24 : -24);
        c.lineTo(X(vertices[i] + sag(p, i, r * r)), Y(r));
      }
    }
    c.closePath();
    c.fill();
    c.strokeStyle = C.muted;
    c.lineWidth = mini ? 0.6 : 0.9;
    c.stroke();
  }
  const iris = X(vertices[p.stop_idx]);
  for (const sign of [-1, 1]) {
    line(c, [[iris, Y(sign * s.stop)], [iris, Y(sign * (s.stop + 5))]], C.ink, 2.5);
  }
  c.globalAlpha = 0.55;
  for (const [path, color] of fans) line(c, path.map(([x, y]) => [X(x), Y(y)]), color, 0.9);
  c.globalAlpha = 1;
  line(c, [[right, Y(halfDiagonal)], [right, Y(-halfDiagonal)]], C.accent, 3);
  if (mini) return;
  c.fillStyle = C.muted;
  c.textAlign = 'right';
  c.fillText('Sensor', right + 15, h - 7);
  c.textAlign = 'left';
  line(c, [[6, h - 12], [6 + 10 * scale, h - 12]], C.muted, 2);
  c.fillText('10 mm', 12 + 10 * scale, h - 7);
}

// On axis the projected direction-cosine pupil is circular by symmetry.
function workingFNumber(p, s) {
  const ray = aim(p, s, 0, wavelengths.d);
  let lo = 0, hi = 1.5, numericalAperture = 0;
  while (hi < 16 && !ray(0, hi).status) hi *= 2;
  for (let j = 0; j < 15; j++) {
    const r = (lo + hi) / 2, hit = ray(0, r);
    if (hit.status) hi = r;
    else { lo = r; numericalAperture = Math.abs(hit.M); }
  }
  return 0.5 / numericalAperture;
}

function spot(el, rays) {
  const { c, w, h } = canvas(el);
  c.textAlign = 'center';
  c.fillText('Sensor intercepts', w / 2, 20);
  if (!rays.length) {
    c.fillText('No rays reach field', w / 2, h / 2);
    return 'Unavailable';
  }
  const mean = key => rays.reduce((sum, r) => sum + r[key], 0) / rays.length;
  const x = mean('x'), y = mean('y');
  const radius = Math.sqrt(rays.reduce((sum, r) => sum + (r.x-x)**2 + (r.y-y)**2, 0) / rays.length);
  const size = Math.min(w - 18, h - 60);
  // Keep a common minimum window so defocus changes the visible spot size.
  const span = Math.max(0.2, 2 ** Math.ceil(Math.log2(5 * radius)));
  const k = size / span;
  line(c, [[(w-size)/2, h/2], [(w+size)/2, h/2]], C.grey);
  line(c, [[w/2, (h-size)/2], [w/2, (h+size)/2]], C.grey);
  c.globalAlpha = 0.74;
  for (const r of rays) {
    if (Math.max(Math.abs(r.x-x), Math.abs(r.y-y)) <= span/2)
      dot(c, w/2 + k*(r.x-x), h/2 - k*(r.y-y), 1.6, r.color);
  }
  c.globalAlpha = 1;
  c.fillStyle = C.muted;
  c.fillText(span < 1 ? `${span*1000} µm wide` : `${span} mm wide`, w/2, h-10);
  return (radius * 1000).toFixed(1) + ' µm';
}

export default async function playground(root, manifest, load) {
  root.innerHTML = `<h2>Lock the sensor and break the zoom</h2>
    <div class="zp-row"><label>Lens<select></select></label>
    ${pills('Zoom mode', { variator:'Variator only', efl:'EFL constrained', full:'Fully compensated' }, 'full')}</div>
    <div class="zp-optics"><canvas aria-label="Lens section and ray fans"></canvas>
    <canvas aria-label="Magnified spot at selected field"></canvas></div>
    <div class="zp-legend"><span>486 nm</span><span>546 nm</span><span>656 nm</span><output></output></div>
    <div class="zp-row"><label>Focal length <output></output><input type="range" min="0" max="1000" value="470"></label>
    <label>Field angle <output></output><input type="range" min="0" max="100" value="65"></label></div>
    <dl></dl>`;
  const select = root.querySelector('select');
  manifest.designs.forEach(d => select.add(new Option(d.label, d.url)));
  const [zoom, field] = root.querySelectorAll('input');
  const [drift, focal, angle] = root.querySelectorAll('output');
  const [layout, inset] = root.querySelectorAll('canvas');
  let p, cam, span;
  function draw() {
    if (!cam) return;
    const s = cam(+zoom.value / 1000, root.querySelector('[aria-pressed=true]').dataset.value);
    const slope = +field.value * halfDiagonal / (100 * s.f);
    focal.value = s.f.toFixed(1) + ' mm';
    angle.value = field.value + '% · ' + (Math.atan(slope)*180/Math.PI).toFixed(1) + '°';
    drift.value = s.g.some(v => v < 0) ? 'Negative spacing' :
      'Focus offset ' + (Math.abs(s.drift) < 0.005 ? '0.00' : s.drift.toFixed(2)) + ' mm';
    const fans = [], spots = [];
    for (const factor of slope ? [0, 0.5, 1] : [1]) {
      for (const [wave, color] of spectrum) {
        const ray = aim(p, s, Math.atan(factor * slope), wave);
        for (let j = -2; j <= 2; j++) {
          const path = [], hit = ray(0, j * 0.4, path);
          if (hit.status) continue;
          path.unshift([-10, path[0][1] - (10 + path[0][0]) * factor * slope]);
          fans.push([path, color]);
        }
        if (factor === 1) {
          for (let x = -5; x <= 5; x++) for (let y = -5; y <= 5; y++) {
            const r = ray(x * 0.23, y * 0.23);
            if (!r.status) spots.push({ ...r, color });
          }
        }
      }
    }
    section(layout, p, s, span, fans);
    const fno = workingFNumber(p, s);
    metrics(root.querySelector('dl'), {
      EFL: s.efl.toFixed(2) + ' mm', 'Working F/#': Number.isFinite(fno) ? 'ƒ/' + fno.toFixed(2) : 'Unavailable',
      TTL: s.ttl.toFixed(1) + ' mm', BFD: s.bfd.toFixed(2) + ' mm',
      'Glass mass': p.mass.toFixed(1) + ' g', 'RMS spot': spot(inset, spots)
    });
  }
  async function change() {
    const url = select.value, next = await load(url);
    if (url !== select.value) return;
    p = next;
    cam = zoomCam(p);
    span = Math.max(...Array.from({length: 41}, (_, i) => Math.max(cam(i/40).ttl, cam(i/40, 'efl').ttl)));
    draw();
  }
  await change();
  select.addEventListener('change', change);
  bind(root, draw);
}
