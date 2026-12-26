/* Lists the portals AMS shows this user and opens the chosen one once per sign-in. */
chrome.storage.sync.get(['enabled', 'autoOpen'], ({ enabled, autoOpen }) => {
  if (enabled === false) return;
  let armed = autoOpen && /\/(verify|login)\.php/.test(document.referrer) &&
    performance.getEntriesByType('navigation')[0].type === 'navigate';
  const name = tile => tile.querySelector('.dx-card-name')?.textContent.trim();
  const scan = () => {
    const tiles = [...document.querySelectorAll('a[data-service-tile]:not([hidden])')];
    chrome.storage.local.set({ portals: tiles.map(name).filter(Boolean) });
    const pick = armed && tiles.find(tile => name(tile) === autoOpen);
    if (!pick) return;
    armed = false;
    chrome.runtime.sendMessage({ type: 'ncs:open', url: pick.href });
  };
  scan();
  // AMS reveals tiles late, once it has checked which services the user can access.
  new MutationObserver(scan).observe(document.body, { subtree: true, attributeFilter: ['hidden'] });
  document.addEventListener('click', () => { armed = false; }, true);
  setTimeout(() => { armed = false; }, 15000);
});
