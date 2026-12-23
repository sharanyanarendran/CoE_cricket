/**
 * CricLens Academy — Shared Navigation & Two-State Color-Scheme Controller.
 * Syncs <meta name="color-scheme"> with localStorage and system preference,
 * without flashing or fighting OS auto-switching.
 */
(function () {
  const STORAGE_KEY = 'color-scheme';

  function getSystemScheme() {
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  function getStoredScheme() {
    try {
      const v = localStorage.getItem(STORAGE_KEY);
      return v === 'light' || v === 'dark' ? v : null;
    } catch {
      return null;
    }
  }

  function applyScheme(value) {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      meta.content = value || 'light dark';
    }
    document.documentElement.dataset.theme = value || getSystemScheme();
  }

  function toggleTheme() {
    const stored = getStoredScheme();
    const system = getSystemScheme();
    const current = stored || system;
    const target = current === 'dark' ? 'light' : 'dark';
    try {
      if (target === system) {
        localStorage.removeItem(STORAGE_KEY);
        applyScheme(null);
      } else {
        localStorage.setItem(STORAGE_KEY, target);
        applyScheme(target);
      }
    } catch {
      applyScheme(target);
    }
  }

  window.addEventListener('storage', (ev) => {
    if (ev.key === STORAGE_KEY) {
      applyScheme(getStoredScheme());
    }
  });

  function renderHeader() {
    const mount = document.getElementById('cl-header-mount');
    if (!mount) return;
    const path = window.location.pathname;
    const isHome = path === '/' || path === '/home.html';
    const isLab = path === '/lab' || path === '/index.html';
    const isBatch = path === '/batch' || path === '/batch.html';
    const isPlayers = path === '/players' || path === '/players.html';
    const isExp = path === '/experiments' || path === '/experiments.html';
    const isHistory = path === '/history' || path === '/history.html';

    mount.innerHTML = `
      <header class="cl-header">
        <div class="cl-header-inner">
          <a href="/" class="cl-brand" aria-label="CricLens Academy Home">
            <span class="cl-brand-mark" aria-hidden="true">CL</span>
            <span class="cl-brand-name">CricLens</span>
            <span class="cl-brand-pill">Academy</span>
          </a>

          <nav class="cl-nav" aria-label="Primary">
            <ul class="cl-nav-list">
              <li><a class="cl-nav-link" href="/" ${isHome ? 'aria-current="page"' : ''}>Home</a></li>
              <li><a class="cl-nav-link" href="/lab" ${isLab ? 'aria-current="page"' : ''}>Clip Lab</a></li>
              <li><a class="cl-nav-link" href="/batch" ${isBatch ? 'aria-current="page"' : ''}>Batch Nets</a></li>
              <li><a class="cl-nav-link" href="/players" ${isPlayers ? 'aria-current="page"' : ''}>Players</a></li>
              <li><a class="cl-nav-link" href="/experiments" ${isExp ? 'aria-current="page"' : ''}>Experiments</a></li>
              <li><a class="cl-nav-link" href="/history" ${isHistory ? 'aria-current="page"' : ''}>History</a></li>
            </ul>
          </nav>

          <div class="cl-header-right">
            <span class="cl-status-pill" id="clEngineStatus" title="Backend AI pipeline status">
              <span class="cl-status-dot" aria-hidden="true"></span>
              <span>Connecting…</span>
            </span>
            <button type="button" class="cl-theme-btn" id="clThemeToggle" aria-label="Toggle light and dark theme" title="Switch Light / Dark theme">
              <span class="icon-sun" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
              </span>
              <span class="icon-moon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>
              </span>
              <span>Theme</span>
            </button>
          </div>
        </div>
      </header>
    `;

    const btn = document.getElementById('clThemeToggle');
    if (btn) btn.addEventListener('click', toggleTheme);

    fetch('/api/v1/health')
      .then((r) => r.json())
      .then((d) => {
        const el = document.getElementById('clEngineStatus');
        if (!el) return;
        const mode = d.inference_mode === 'MOCK' ? 'Mock Mode' : 'Live AI Engine';
        el.innerHTML = `<span class="cl-status-dot" aria-hidden="true"></span><span>${mode}</span>`;
      })
      .catch(() => {
        const el = document.getElementById('clEngineStatus');
        if (el) el.innerHTML = `<span class="cl-status-dot" style="background:var(--warn)" aria-hidden="true"></span><span>Offline</span>`;
      });
  }

  applyScheme(getStoredScheme());
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', renderHeader);
  } else {
    renderHeader();
  }

  window.CricLensTheme = { toggle: toggleTheme, apply: applyScheme };
})();
