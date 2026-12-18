import { bind, canvas, colors as C, dot, exposures, line, pills } from '../ui.js';

const hues = [C.blue, C.orange];
const rgbWeight = [0.2126, 0.7152, 0.0722];

// Match classical_wiener_restore's regularizer per sensor channel.
// H* H / (|H|² + lambda) has zero phase, unlike the optical image.
export function response(lens, axis, photons, f) {
  const n = photons * lens.throughput;
  const lambda = 35 * (n + 9) / Math.max(1, n * n);
  let re = 0, im = 0, transfer = 0;
  lens[axis].forEach((curve, i) => {
    const [a, b] = curve[f], power = a*a + b*b;
    re += rgbWeight[i] * a;
    im += rgbWeight[i] * b;
    transfer += rgbWeight[i] * power / (power + lambda);
  });
  return { re, im, mtf: Math.hypot(re, im), transfer };
}

function gratings(el, responses, f, axis) {
  const { c, w, h } = canvas(el);
  const bands = [['Target', 1, 0]];
  responses.forEach(({re, im, transfer}, i) => {
    const label = i ? 'Co-designed' : 'Pure optical';
    bands.push([label, re, im], [label + ' · Wiener', transfer, 0]);
  });
  const width = w - 144, height = (h - 24) / bands.length;
  const period = Math.PI * 2 * f * 0.16 / width;
  bands.forEach(([label, a, b], i) => {
    const y = i * (height + 6);
    c.fillStyle = C.ink;
    c.fillText(label, 0, y + height/2 + 5);
    const horizontal = axis === 'S', length = horizontal ? width : height;
    const step = 1 / window.devicePixelRatio;
    for (let j = 0; j < length; j += step) {
      const phase = period * (j - length/2);
      const v = Math.round(255 * (0.5 + 0.46*(a*Math.cos(phase) - b*Math.sin(phase))));
      c.fillStyle = `rgb(${v},${v},${v})`;
      if (horizontal) c.fillRect(144+j, y, step+0.5, height);
      else c.fillRect(144, y+j, width, step+0.5);
    }
  });
}

function plot(el, curves, f) {
  const { c, w, h } = canvas(el);
  const X = v => 36 + (w-50)*v/110, Y = v => 14 + (h-60)*(1-v);
  c.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    line(c, [[36,Y(i/4)], [w-14,Y(i/4)]], C.grey);
    c.fillText(String(i/4), 31, Y(i/4)+4);
  }
  c.textAlign = 'center';
  for (const x of [0, 25, 50, 75, 100]) c.fillText(String(x), X(x), h-26);
  c.fillText('Spatial frequency (lp/mm)', w/2, h-4);
  line(c, [[X(f), Y(0)], [X(f), Y(1)]], C.accent, 1.5);
  curves.forEach((values, i) => {
    for (const key of ['mtf', 'transfer']) {
      if (key === 'transfer') c.setLineDash([5,4]);
      line(c, values.map((v, j) => [X(j), Y(v[key])]), hues[i], 2);
      c.setLineDash([]);
      dot(c, X(f), Y(values[f][key]), 4, hues[i]);
    }
  });
}

function curtain(root, data, asset) {
  const levels = Object.keys(data.crops);
  if (!levels.length) return;
  const methods = {
    raw: 'Raw Bayer Demosaic', optical: 'Pure-Optical + Restorer',
    light: (data.lightweight === false ? 'Co-Designed' : 'Co-Designed Lightweight') + ' + Restorer',
    gt: 'Ground Truth'
  };
  const box = document.createElement('div');
  box.innerHTML = `<div class="zp-row"><label>Left<select></select></label>
    <label>Right<select></select></label><label>Crop exposure<select>${exposures(levels)}</select></label></div>
    <div class="zp-compare"><div class="zp-curtain">
    <img alt=""><img alt=""><div class="zp-handle"></div>
    <input aria-label="Move comparison curtain" type="range" value="50" min="0" max="100" step="0.1">
    </div><div class="zp-psfs"><figure><img alt="Pure optical RGB point spread"><figcaption>Pure optical PSF</figcaption></figure>
    <figure><img alt="Co-designed RGB point spread"><figcaption>Co-designed PSF</figcaption></figure></div></div>`;
  root.append(box);
  const [left, right, level] = box.querySelectorAll('select');
  const [back, front, a, b] = box.querySelectorAll('img');
  for (const select of [left, right]) {
    for (const [key, label] of Object.entries(methods)) select.add(new Option(label, key));
  }
  right.value = 'light';
  a.src = asset(data.lenses[0].psf);
  b.src = asset(data.lenses[1].psf);
  function update() {
    for (const [select, image] of [[left, front], [right, back]]) {
      image.src = asset(data.crops[level.value][select.value]);
      image.alt = methods[select.value];
    }
  }
  box.addEventListener('change', update);
  const drag = box.querySelector('input');
  drag.addEventListener('input', () => box.style.setProperty('--split', drag.value + '%'));
  update();
}

export default async function comparator(root, manifest, load, asset) {
  const data = await load(manifest.comparator);
  root.innerHTML = '<h2>Can software recover this detail?</h2>';
  if (!data.lenses.length) {
    root.insertAdjacentHTML('beforeend', '<p>Waiting for paired optical and co-designed PSF exports.</p>');
    return;
  }
  const panel = document.createElement('div');
  panel.innerHTML = `<div class="zp-row">
    <label>Spatial frequency <output></output><input type="range" min="5" max="110" value="48"></label>
    <label>Exposure<select>${exposures()}</select></label>
    ${pills('Orientation', {S:'S', T:'T'}, 'S')}</div>
    <div class="zp-two"><canvas aria-label="Sinusoidal gratings"></canvas>
    <canvas aria-label="MTF and Wiener transfer"></canvas></div>
    <div class="zp-legend"><span>Pure optical</span><span>Co-designed</span>
    <output>Solid MTF · Dashed Wiener transfer</output></div>`;
  root.append(panel);
  const [target, graph] = panel.querySelectorAll('canvas');
  bind(panel, () => {
    const f = +panel.querySelector('input').value, photons = +panel.querySelector('select').value;
    const axis = panel.querySelector('[aria-pressed=true]').dataset.value;
    const curves = data.lenses.map(lens => Array.from({length:111}, (_, i) => response(lens, axis, photons, i)));
    panel.querySelector('output').value = f + ' lp/mm';
    gratings(target, curves.map(v => v[f]), f, axis);
    plot(graph, curves, f);
  });
  curtain(root, data, asset);
}
