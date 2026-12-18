import playground from './demos/playground.js';
import comparator from './demos/comparator.js';
import pareto from './demos/pareto.js';

const cache = new Map();
function json(url) {
  if (!cache.has(url)) cache.set(url, fetch(url).then(response => {
    if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
    return response.json();
  }));
  return cache.get(url);
}

async function mount(root) {
  try {
    const src = root.closest('[data-manifest]')?.dataset.manifest ||
      document.querySelector('[data-manifest]')?.dataset.manifest;
    const url = new URL(src || 'data/manifest.json', document.baseURI);
    const manifest = await json(url.href);
    const asset = path => new URL(path, url).href;
    const load = path => json(asset(path));
    const demo = { playground, comparator, pareto }[root.dataset.zoomDemo];
    await demo(root, manifest, load, asset);
    if (manifest.synthetic) {
      const note = document.createElement('small');
      note.textContent = 'Synthetic preview. Scores and images are illustrative.';
      root.append(note);
    }
  } catch (error) {
    root.textContent = error.message;
    root.setAttribute('role', 'alert');
  }
}

document.querySelectorAll('[data-zoom-demo]').forEach(mount);
