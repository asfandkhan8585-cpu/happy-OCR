const DEFAULTS = {
  enabled: true, autoSolve: true, autoSubmit: true, maxRetries: 3,
  minConfidence: 50, prewarm: true, showPanel: true
};
const ids = ['enabled', 'autoSolve', 'autoSubmit', 'prewarm', 'maxRetries',
             'minConfidence', 'showPanel', 'autoOpen'];

async function load() {
  const cfg = { ...DEFAULTS, ...(await chrome.storage.sync.get(null)) };
  const { portals = [] } = await chrome.storage.local.get('portals');
  const select = document.getElementById('autoOpen');
  // Keep the saved pick listed even if AMS hid it last time, so save() cannot drop it.
  for (const name of new Set([...portals, cfg.autoOpen])) {
    if (name) select.add(new Option(name));
  }
  if (select.length === 1) {
    document.getElementById('toast').textContent = 'Sign in to AMS once to list your portals.';
  }
  for (const id of ids) {
    const el = document.getElementById(id);
    if (!el) continue;
    if (el.type === 'checkbox') el.checked = !!cfg[id];
    else el.value = cfg[id] ?? '';
  }
}

function save() {
  const out = {};
  for (const id of ids) {
    const el = document.getElementById(id);
    if (!el) continue;
    out[id] = el.type === 'checkbox' ? el.checked
      : (el.type === 'number' ? Number(el.value) || 0 : el.value.trim());
  }
  chrome.storage.sync.set(out);
}

document.addEventListener('input', save);
document.addEventListener('change', save);

document.getElementById('solve').onclick = async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !/ams\.nust\.edu\.pk/.test(tab.url || '')) {
    document.getElementById('toast').textContent = 'Open ams.nust.edu.pk/verify.php first.';
    return;
  }
  chrome.tabs.sendMessage(tab.id, { type: 'ncs:solve' });
  document.getElementById('toast').textContent = 'Sent to page.';
};

document.getElementById('selftest').onclick = () => {
  chrome.tabs.create({ url: chrome.runtime.getURL('selftest.html') });
};

load();
