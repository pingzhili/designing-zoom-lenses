export const colors = {
  paper: '#FAF9F5', surface: '#EFEEE5', crown: '#D4E2DF', flint: '#EED4CB', high: '#E5CDD4',
  accent: '#C46586', ink: '#1D1D1F', muted: '#6C6B67', grey: '#D2CEC4',
  green: '#788D5D', blue: '#689BCC', orange: '#D87756'
};

export function canvas(el) {
  const { width: w, height: h } = el.getBoundingClientRect(), ratio = window.devicePixelRatio || 1;
  if (el.width !== Math.round(w * ratio)) el.width = Math.round(w * ratio);
  if (el.height !== Math.round(h * ratio)) el.height = Math.round(h * ratio);
  const c = el.getContext('2d');
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, w, h);
  c.font = '13px Inter, -apple-system, BlinkMacSystemFont, sans-serif';
  c.fillStyle = colors.muted;
  return { c, w, h };
}

export function line(c, points, color, width = 1) {
  c.beginPath();
  for (const [x, y] of points) c.lineTo(x, y);
  c.strokeStyle = color;
  c.lineWidth = width;
  c.stroke();
}

export function dot(c, x, y, r, color) {
  c.fillStyle = color;
  c.beginPath();
  c.arc(x, y, r, 0, 2 * Math.PI);
  c.fill();
}

export function pills(label, options, value) {
  return `<div class="zp-pills" role="group" aria-label="${label}">${Object.entries(options).map(
    ([id, name]) => `<button type="button" data-value="${id}" aria-pressed="${id === value}">${name}</button>`
  ).join('')}</div>`;
}

export function exposures(values = [100, 1000, 10000]) {
  return values.map(n => `<option value="${n}" ${+n === 1000 ? 'selected' : ''}>${(+n).toLocaleString('en-US')} e⁻</option>`).join('');
}

export function bind(root, draw) {
  let frame;
  const refresh = () => {
    if (!frame) frame = requestAnimationFrame(() => { frame = null; draw(); });
  };
  root.addEventListener('click', e => {
    const button = e.target.closest('button[data-value]');
    if (!button) return;
    for (const b of button.parentElement.children) b.setAttribute('aria-pressed', b === button);
    refresh();
  });
  root.addEventListener('input', refresh);
  new ResizeObserver(refresh).observe(root);
  refresh();
  return refresh;
}

export function metrics(el, entries) {
  if (!el.children.length) {
    for (const name of Object.keys(entries)) {
      const pair = document.createElement('div');
      pair.innerHTML = '<dt></dt><dd></dd>';
      pair.firstChild.textContent = name;
      el.append(pair);
    }
  }
  Object.values(entries).forEach((v, i) => { el.children[i].lastChild.textContent = v; });
}
