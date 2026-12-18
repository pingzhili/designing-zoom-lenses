import { zoomCam } from '../core/optics_core.js';
import { section } from './playground.js';
import { bind, canvas, colors as C, dot, exposures, line, metrics, pills } from '../ui.js';

// Rank equal masses together. Exact duplicates are both nondominated.
export function frontier(points) {
  const candidates = points.filter(p => p.feasible).sort((a,b) => a.mass-b.mass || b.value-a.value);
  let best = -Infinity, mass;
  return candidates.filter(p => {
    if (p.value < best || (p.value === best && p.mass !== mass)) return false;
    best = p.value;
    mass = p.mass;
    return true;
  });
}

function scatter(el, points, selected, optical) {
  const { c, w, h } = canvas(el);
  if (!points.length) {
    c.fillText('No measurements at this exposure', 12, h/2);
    return;
  }
  const masses = points.map(p => p.mass), values = points.map(p => p.value);
  const x0 = Math.min(...masses), x1 = Math.max(...masses);
  const y0 = Math.min(...values), y1 = Math.max(...values);
  const X = v => 58 + (w-88)*v, Y = v => h-58 - (h-105)*v;
  c.textAlign = 'left';
  c.fillText(optical ? 'Optical Q30 MTF' : 'Linear RGB PSNR (dB)', 8, 17);
  for (let j = 0; j <= 4; j++) {
    const t = j/4;
    c.textAlign = 'right';
    line(c, [[46, Y(t)], [w-16, Y(t)]], C.grey);
    if (y1 !== y0 || j === 2) c.fillText((y0+(y1-y0)*t).toFixed(optical ? 2 : 1), 40, Y(t)+4);
    c.textAlign = 'center';
    if (x1 !== x0 || j === 2) c.fillText((x0+(x1-x0)*t).toFixed(0), X(t), h-30);
  }
  c.fillText('Bare glass mass (g)', w/2, h-4);
  for (const p of points) {
    p.x = X(x1 === x0 ? 0.5 : (p.mass-x0)/(x1-x0));
    p.y = Y(y1 === y0 ? 0.5 : (p.value-y0)/(y1-y0));
  }
  const edge = frontier(points);
  line(c, edge.map(p => [p.x,p.y]), C.accent, 2);
  const top = new Set(edge);
  for (const p of points) {
    const color = top.has(p) ? C.accent : p.feasible ? C.green : C.grey;
    if (selected === p.url) dot(c, p.x, p.y, 11, C.ink);
    dot(c, p.x, p.y, 7, color);
  }
}

export default async function pareto(root, manifest, load) {
  const {points, gates} = await load(manifest.frontier);
  root.innerHTML = '<h2>Glass mass and image quality</h2>';
  if (!points.length) {
    root.insertAdjacentHTML('beforeend', '<p>Waiting for complete optical evaluations.</p>');
    return;
  }
  root.insertAdjacentHTML('beforeend', `<div class="zp-row">
    ${pills('Quality metric', {q:'Optical Q30', psnr:'Linear RGB PSNR'}, 'q')}
    <label>Exposure<select>${exposures()}</select></label></div>
    <div class="zp-explorer"><div><canvas aria-label="Select a design on the mass and quality plot"></canvas>
    <div class="zp-legend"><span>Frontier</span><span>Feasible</span><span>Infeasible</span></div></div>
    <aside><select aria-label="Selected design"></select><canvas aria-label="Selected lens at mid zoom"></canvas>
    <dl></dl><strong></strong><ul></ul></aside></div>`);
  const [exposure, picker] = root.querySelectorAll('select');
  const [graph, mini] = root.querySelectorAll('canvas');
  points.forEach(p => picker.add(new Option(p.label, p.url)));
  let plotted = [];
  async function draw() {
    const optical = root.querySelector('[aria-pressed=true]').dataset.value === 'q';
    const chosen = points[picker.selectedIndex];
    plotted = points.map(p => ({...p, feasible:p.gates.every(Boolean),
      value: optical ? p.q : p.psnr[exposure.value]})).filter(p => Number.isFinite(p.value));
    scatter(graph, plotted, chosen.url, optical);
    const psnr = chosen.psnr[exposure.value];
    metrics(root.querySelector('dl'), {
      Elements:chosen.count, Mass:chosen.mass.toFixed(1)+' g',
      PSNR:Number.isFinite(psnr) ? psnr.toFixed(2)+' dB' : 'Unavailable', Q30:chosen.q.toFixed(3)
    });
    const passed = chosen.gates.filter(Boolean).length;
    root.querySelector('strong').textContent = `${passed} of ${gates.length} gates passed`;
    root.querySelector('ul').replaceChildren(...gates.map((gate, i) => {
      const item = document.createElement('li');
      item.textContent = gate;
      item.dataset.pass = chosen.gates[i];
      item.setAttribute('aria-label', (chosen.gates[i] ? 'Pass ' : 'Fail ') + gate);
      return item;
    }));
    const lens = await load(chosen.url);
    if (picker.value !== chosen.url) return;
    const s = zoomCam(lens)(0.5);
    section(mini, lens, s, s.ttl);
  }
  const refresh = bind(root, draw);
  graph.addEventListener('click', e => {
    let distance = 18;
    for (const p of plotted) {
      const d = Math.hypot(p.x-e.offsetX, p.y-e.offsetY);
      if (d < distance) { distance = d; picker.value = p.url; }
    }
    refresh();
  });
}
