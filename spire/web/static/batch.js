(() => {
  const byId = (id) => document.getElementById(id);
  const form = byId('batch-form');
  const settings = byId('batch-settings');
  const button = byId('batch-start');
  const status = byId('batch-status');
  const output = byId('batch-export');
  const mode = byId('batch-mode');
  const picker = byId('batch-picker');
  const storageKey = 'spire:last-batch';

  mode?.addEventListener('change', () => {
    const shared = mode.value === 'server';
    byId('batch-server-input').hidden = !shared;
    byId('batch-browser-input').hidden = shared;
  });

  function show(state, title, detail) {
    status.hidden = false;
    status.dataset.state = state;
    status.querySelector('.analysis-status-icon').textContent = {success: '✓', error: '!'}[state] || '';
    byId('batch-status-title').textContent = title;
    byId('batch-status-detail').textContent = detail;
    button.disabled = settings.disabled = state === 'busy';
  }

  async function getJson(url, options) {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || 'SPIRE could not complete the request.');
    return data;
  }

  function postJson(url, data) {
    return getJson(url, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data),
    });
  }

  function showResults(data, statusUrl) {
    const summary = `${data.predicted} predicted · ${data.skipped} other magnification · ${data.unverified} unverified · ${data.error} errors`;
    show('success', 'Batch complete', summary);
    byId('batch-download').href = data.download_url;
    byId('batch-power-bi').textContent = data.warning ||
      `Power BI CSV on the SPIRE computer: ${data.power_bi_path}`;
    output.hidden = false;
    try {
      localStorage.setItem(storageKey, statusUrl);
    } catch (_) {
      // CSV download remains available when browser storage is disabled.
    }
  }

  async function runBrowser(options) {
    const files = Array.from(picker.files).filter((file) => {
      const path = file.webkitRelativePath || file.name;
      return /\.(tiff?|png|jpe?g|bmp)$/i.test(file.name) && (options.recursive || path.split('/').length <= 2);
    });
    if (!files.length) throw new Error('Choose a folder containing TIFF, PNG, JPEG, or BMP images.');
    const batch = await postJson('/api/batches/browser', {...options, total: files.length});
    for (const [index, file] of files.entries()) {
      show('busy', 'Uploading and checking images…', `${index} of ${files.length} checked · ${file.name}`);
      const body = new FormData();
      body.append('file', file);
      body.append('path', file.webkitRelativePath || file.name);
      body.append('index', index);
      await getJson(batch.image_url, {method: 'POST', body});
    }
    show('busy', 'Preparing CSV…', `${files.length} of ${files.length} checked`);
    showResults(await getJson(batch.finish_url, {method: 'POST'}), batch.status_url);
  }

  async function runShared(options) {
    const path = byId('batch-folder').value.trim();
    if (!path) throw new Error('Enter the shared folder path.');
    const batch = await postJson('/api/batches', {...options, folder: path});
    while (true) {
      const data = await getJson(batch.status_url, {cache: 'no-store'});
      if (data.phase === 'failed') throw new Error(data.message);
      if (data.phase === 'complete') {
        showResults(data, batch.status_url);
        return;
      }
      if (data.phase === 'analyzing') {
        show('busy', 'Checking and analyzing images…',
          `${data.completed} of ${data.total} checked · ${data.predicted} predicted`);
      }
      await new Promise((resolve) => setTimeout(resolve, 750));
    }
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    output.hidden = true;
    show('busy', 'Preparing batch…', 'Finding SEM images in the selected folder.');
    const options = {
      threshold: byId('batch-threshold').value,
      recursive: byId('batch-recursive').checked,
      caption_ocr: byId('batch-ocr').checked,
      predictions_only: byId('batch-csv-rows').value === 'predictions',
    };
    try {
      if (mode?.value === 'server') await runShared(options);
      else await runBrowser(options);
    } catch (error) {
      show('error', 'Batch unavailable', error.message);
    }
  });

  async function restoreDownload() {
    try {
      const url = localStorage.getItem(storageKey);
      if (!url || !/^\/api\/batches\/[0-9a-f-]{36}$/.test(url)) return;
      const prior = await getJson(url, {cache: 'no-store'});
      if (prior.phase === 'complete' && status.hidden) showResults(prior, url);
    } catch (_) {
      // A previous run may have been cleared from the server.
    }
  }

  restoreDownload();
})();
