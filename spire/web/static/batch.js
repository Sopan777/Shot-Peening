(() => {
  const byId = (id) => document.getElementById(id);
  const form = byId('batch-form');
  const folder = byId('batch-folder');
  const button = byId('batch-start');
  const status = byId('batch-status');
  const output = byId('batch-export');

  function show(state, title, detail) {
    status.hidden = false;
    status.dataset.state = state;
    status.querySelector('.analysis-status-icon').textContent = {success: '✓', error: '!'}[state] || '';
    byId('batch-status-title').textContent = title;
    byId('batch-status-detail').textContent = detail;
    button.disabled = folder.disabled = state === 'busy';
  }

  async function getJson(url, options) {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || 'SPIRE could not complete the request.');
    return data;
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const selectedFolder = folder.value.trim();
    if (!selectedFolder) return;
    output.hidden = true;
    show('busy', 'Scanning folder…', 'Looking for SEM images in the selected folder and its subfolders.');
    try {
      const batch = await getJson('/api/batches', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({folder: selectedFolder, threshold: byId('param-thr').value}),
      });
      while (true) {
        const data = await getJson(batch.status_url, {cache: 'no-store'});
        if (data.phase === 'failed') throw new Error(data.message);
        if (data.phase === 'complete') {
          const summary = `${data.predicted} predicted · ${data.skipped} other magnification · ${data.unverified} unverified · ${data.error} errors`;
          show('success', 'Batch complete', summary);
          byId('batch-download').href = data.download_url;
          byId('batch-power-bi').textContent = data.warning ||
            `Power BI CSV on the SPIRE computer: ${data.power_bi_path}`;
          output.hidden = false;
          return;
        }
        if (data.phase === 'analyzing') {
          show('busy', 'Checking and analyzing images…',
            `${data.completed} of ${data.total} checked · ${data.predicted} predicted`);
        }
        await new Promise((resolve) => setTimeout(resolve, 750));
      }
    } catch (error) {
      show('error', 'Batch unavailable', error.message);
    }
  });
})();
