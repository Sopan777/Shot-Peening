(() => {
  const byId = (id) => document.getElementById(id);
  const dropzone = byId('dropzone');
  const fileInput = byId('file-input');
  const analyzeButton = byId('btn-run-analysis');
  const sampleButton = byId('btn-sample');
  const status = byId('analysis-status');
  const results = byId('results-card');
  let selectedFile = null;
  let activeRequest = null;

  function showStatus(state, title, detail) {
    status.dataset.state = state;
    status.querySelector('.analysis-status-icon').textContent = {success: '✓', error: '!', warning: '!'}[state] || '';
    status.hidden = false;
    byId('analysis-status-title').textContent = title;
    byId('analysis-status-detail').textContent = detail;
    const busy = state === 'busy';
    analyzeButton.disabled = busy;
    sampleButton.disabled = busy;
    byId('analysis-button-label').textContent = busy ? 'Working…' : state === 'error' ? 'Retry Analysis' : 'Analyze Image';
  }

  function setSelectedFile(file) {
    selectedFile = file;
    byId('selected-file-name').textContent = file.name;
    byId('selected-file-size').textContent = `(${(file.size / 1024).toFixed(0)} KB)`;
    byId('file-info').classList.remove('hidden');
  }

  function renderResults(data) {
    byId('result-filename').textContent = data.filename;
    byId('kpi-mean-pct').textContent = data.mean_pct.toFixed(1);
    byId('kpi-binary-pct').textContent = data.binary_pct.toFixed(1);
    byId('kpi-thr-label').textContent = data.threshold.toFixed(2);
    byId('roi-size').textContent = `${data.width} × ${data.cropped_height} px`;
    byId('red-label').textContent = data.swapped ? 'Deformed' : 'Original';
    byId('green-label').textContent = data.swapped ? 'Original' : 'Deformed';
    byId('img-original').src = data.original_image;
    byId('img-overlay').src = data.overlay_image;
    byId('img-heatmap').src = data.heatmap_image;
    byId('stat-min').textContent = data.patch_stats.min;
    byId('stat-max').textContent = data.patch_stats.max;
    byId('stat-std').textContent = data.patch_stats.std;
    byId('stat-patches').textContent = data.patch_stats.total_patches;
    results.classList.remove('hidden');
  }

  function beginRequest(method, url, responseType, failureTitle) {
    const previous = activeRequest;
    const request = new XMLHttpRequest();
    activeRequest = request;
    previous?.abort();
    results.classList.add('hidden');
    request.open(method, url);
    request.responseType = responseType;
    request.onerror = () => {
      if (request !== activeRequest) return;
      activeRequest = null;
      showStatus('error', failureTitle, 'Check your connection and try again.');
    };
    return request;
  }

  function analyzeSelectedFile() {
    if (!selectedFile) return;
    const form = new FormData();
    form.append('file', selectedFile);
    form.append('thr', byId('param-thr').value);
    form.append('swap', byId('param-swap').checked);
    const failureTitle = 'Analysis failed';
    const request = beginRequest('POST', '/api/analyze', 'json', failureTitle);
    showStatus('busy', 'Uploading image…', selectedFile.name);

    request.upload.onload = () => {
      if (request !== activeRequest) return;
      showStatus('busy', 'Analyzing image…', 'Preparing the deformation map and coverage estimate.');
    };
    request.onload = () => {
      if (request !== activeRequest) return;
      activeRequest = null;
      const data = request.response;
      if (request.status < 200 || request.status >= 300 || !data?.success) {
        showStatus('error', failureTitle, data?.error || 'SPIRE could not complete the request. Try again.');
        return;
      }
      renderResults(data);
      showStatus(data.history_warning ? 'warning' : 'success', 'Analysis complete',
        data.history_warning || data.filename);
      const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      results.scrollIntoView({behavior: reducedMotion ? 'auto' : 'smooth', block: 'start'});
    };
    request.send(form);
  }

  function selectAndAnalyze(file) {
    if (!file) return;
    setSelectedFile(file);
    analyzeSelectedFile();
  }

  for (const event of ['dragenter', 'dragover']) {
    dropzone.addEventListener(event, (e) => {
      e.preventDefault();
      dropzone.classList.add('dropzone-active');
    });
  }
  for (const event of ['dragleave', 'drop']) {
    dropzone.addEventListener(event, (e) => {
      e.preventDefault();
      dropzone.classList.remove('dropzone-active');
    });
  }
  dropzone.addEventListener('drop', (e) => selectAndAnalyze(e.dataTransfer.files[0]));
  fileInput.addEventListener('change', () => {
    selectAndAnalyze(fileInput.files[0]);
    fileInput.value = '';
  });
  analyzeButton.addEventListener('click', analyzeSelectedFile);
  sampleButton.addEventListener('click', () => {
    const filename = sampleButton.dataset.filename;
    const failureTitle = 'Sample could not load';
    const request = beginRequest('GET', '/api/sample/' + encodeURIComponent(filename), 'blob', failureTitle);
    showStatus('busy', 'Loading sample…', filename);
    request.onload = () => {
      if (request !== activeRequest) return;
      activeRequest = null;
      if (request.status < 200 || request.status >= 300 || !request.response) {
        showStatus('error', failureTitle, 'Try loading the sample again or browse for an image.');
        return;
      }
      selectAndAnalyze(new File([request.response], filename, {type: 'image/tiff'}));
    };
    request.send();
  });
})();
