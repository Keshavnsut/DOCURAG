const fileInput = document.querySelector('#file-input');
const dropZone = document.querySelector('#drop-zone');
const documentList = document.querySelector('#document-list');
const documentCount = document.querySelector('#document-count');
const questionForm = document.querySelector('#question-form');
const questionInput = document.querySelector('#question');
const messages = document.querySelector('#messages');
const emptyState = document.querySelector('#empty-state');
const toast = document.querySelector('#toast');
const authGate = document.querySelector('#auth-gate');
const authForm = document.querySelector('#auth-form');
const accessTokenInput = document.querySelector('#access-token');
const authError = document.querySelector('#auth-error');
let apiToken = sessionStorage.getItem('docurag-access-token') || '';
let toastTimer;

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (apiToken) headers.set('X-DocuRAG-Token', apiToken);
  const response = await fetch(path, { ...options, headers });
  const data = response.status === 204 ? null : await response.json().catch(() => ({}));
  if (response.status === 401) authGate.hidden = false;
  if (!response.ok) throw new Error(data?.detail || `Request failed (${response.status})`);
  return data;
}

function showToast(message, isError = false) {
  toast.textContent = message;
  toast.classList.toggle('error', isError);
  toast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('visible'), 3200);
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function refreshDocuments() {
  const { documents } = await api('/api/documents');
  documentList.replaceChildren();
  documentCount.textContent = `${documents.length} ${documents.length === 1 ? 'file' : 'files'}`;
  for (const document of documents) {
    const row = element('div', 'file-row');
    const extension = document.filename.split('.').pop().toUpperCase().slice(0, 4);
    row.append(element('span', 'file-type', extension));
    const meta = element('div', 'file-meta');
    meta.append(element('span', 'file-name', document.filename));
    const indexed = document.indexed_chunk_count || 0;
    const searchMode = indexed === document.chunk_count ? 'semantic' : 'keyword fallback';
    meta.append(element('div', 'file-sub', `${document.chunk_count} chunks · ${searchMode}`));
    row.append(meta);
    if (indexed < document.chunk_count) {
      const reindex = element('button', 'reindex-file', 'Index');
      reindex.type = 'button';
      reindex.title = `Create local semantic embeddings for ${document.filename}`;
      reindex.addEventListener('click', async () => {
        reindex.disabled = true;
        try {
          const result = await api(`/api/documents/${document.id}/reindex`, { method: 'POST' });
          await refreshDocuments();
          showToast(`${document.filename}: ${result.chunks} chunks indexed.`);
        } catch (error) {
          reindex.disabled = false;
          showToast(error.message, true);
        }
      });
      row.append(reindex);
    }
    const remove = element('button', 'delete-file', '×');
    remove.type = 'button';
    remove.title = `Remove ${document.filename}`;
    remove.addEventListener('click', async () => {
      try {
        await api(`/api/documents/${document.id}`, { method: 'DELETE' });
        await refreshDocuments();
        showToast('Document removed.');
      } catch (error) { showToast(error.message, true); }
    });
    row.append(remove);
    documentList.append(row);
  }
}

async function uploadFiles(files) {
  for (const file of files) {
    const form = new FormData();
    form.append('file', file);
    try {
      const result = await api('/api/documents', { method: 'POST', body: form });
      showToast(result.semantic_embeddings ? `${file.name} added with semantic search.` : `${file.name} added. Keyword search is active; local embeddings could not be created.`);
    } catch (error) { showToast(`${file.name}: ${error.message}`, true); }
  }
  await refreshDocuments();
  fileInput.value = '';
}

fileInput.addEventListener('change', () => uploadFiles(fileInput.files));
for (const eventName of ['dragenter', 'dragover']) {
  dropZone.addEventListener(eventName, event => { event.preventDefault(); dropZone.classList.add('dragging'); });
}
for (const eventName of ['dragleave', 'drop']) {
  dropZone.addEventListener(eventName, event => { event.preventDefault(); dropZone.classList.remove('dragging'); });
}
dropZone.addEventListener('drop', event => uploadFiles(event.dataTransfer.files));

authForm.addEventListener('submit', async event => {
  event.preventDefault();
  authError.hidden = true;
  apiToken = accessTokenInput.value.trim();
  try {
    await api('/api/documents');
    sessionStorage.setItem('docurag-access-token', apiToken);
    authGate.hidden = true;
    accessTokenInput.value = '';
    await refreshDocuments();
    questionInput.focus();
  } catch (error) {
    apiToken = '';
    authError.textContent = error.message;
    authError.hidden = false;
    accessTokenInput.focus();
  }
});

document.querySelectorAll('.suggestions button').forEach(button => {
  button.addEventListener('click', () => { questionInput.value = button.textContent; questionInput.focus(); });
});

function addMessage(role, text) {
  emptyState.hidden = true;
  const node = element('div', `message ${role}`);
  if (role === 'assistant') node.append(element('span', 'message-label', 'DOCURAG'));
  node.append(document.createTextNode(text));
  messages.append(node);
  document.querySelector('#conversation').scrollTop = document.querySelector('#conversation').scrollHeight;
  return node;
}

questionForm.addEventListener('submit', async event => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;
  addMessage('user', question);
  questionInput.value = '';
  const button = questionForm.querySelector('button');
  button.disabled = true;
  const pending = addMessage('assistant', 'Searching your documents…');
  try {
    const result = await api('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    });
    pending.replaceChildren(element('span', 'message-label', `DOCURAG · ${result.retrieval.toUpperCase()} RETRIEVAL`));
    pending.append(document.createTextNode(result.answer));
    if (result.sources.length) {
      const sourceList = element('div', 'source-list');
      for (const source of result.sources) {
        const card = element('div', 'source-card');
        const location = source.page ? ` · page ${source.page}` : '';
        card.append(element('strong', '', `[${source.number}] ${source.filename}${location} · chunk ${source.chunk}`));
        card.append(element('p', '', source.excerpt.slice(0, 360) + (source.excerpt.length > 360 ? '…' : '')));
        sourceList.append(card);
      }
      pending.append(sourceList);
    }
  } catch (error) {
    pending.textContent = error.message;
    pending.classList.add('error');
  } finally {
    button.disabled = false;
    questionInput.focus();
    document.querySelector('#conversation').scrollTop = document.querySelector('#conversation').scrollHeight;
  }
});

async function initialize() {
  try {
    const config = await api('/api/config');
    if (config.auth_required && !apiToken) {
      authGate.hidden = false;
      accessTokenInput.focus();
      return;
    }
    await refreshDocuments();
  } catch (error) { showToast(error.message, true); }
}

initialize();
