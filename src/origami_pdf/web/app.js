'use strict';

const $ = (id) => document.getElementById(id);
const asArray = (value) => Array.isArray(value) ? value : [];
const clone = (value) => value == null ? value : JSON.parse(JSON.stringify(value));
const POLL_MS = 2000;
const MAX_RECONNECT_MS = 10000;
// The persisted page states Run attention must explain, most urgent first.
const ATTENTION_ISSUE_STATES = ['failed', 'needs_review'];

const state = {
  app: null,
  runs: [],
  run: null,
  request: null,
  progress: null,
  reviewDraft: null,
  review: null,
  repair: null,
  coordinator: null,
  approval: null,
  selectedFinding: null,
  selectedPage: 0,
  requestDirty: false,
  loadingRun: 0,
  pollTimer: null,
  reconnectMs: POLL_MS,
  pollCount: 0,
  actionBusy: false,
  updatingForm: false,
  stageDraft: null,
  announcedWarnings: new Set(),
  attentionIssueSignature: null,
  receiptSignature: null,
  endpointStatus: {},
  finalDecisionMessage: null,
};

const stageFields = {
  translation: {
    model: ['workflow.translation_model'],
    context: ['workflow.translation_request_context_limit_tokens'],
    output: ['workflow.translation_max_output_tokens'],
    reasoning: ['workflow.translation_reasoning'],
  },
  review: {
    model: ['workflow.review_model'],
    context: ['workflow.review_request_context_limit_tokens'],
    output: ['workflow.review_max_output_tokens'],
    reasoning: ['workflow.review_reasoning'],
  },
  fallback: {
    model: ['workflow.fallback_model'],
    context: ['workflow.translation_request_context_limit_tokens'],
    output: ['workflow.translation_max_output_tokens'],
    reasoning: ['workflow.translation_reasoning'],
  },
};

const projectModelProfiles = {
  'deepseek/deepseek-v4-flash-0731': {
    maxOutputTokens: 8192,
    reasoning: { mode: 'effort', effort: 'low', max_tokens: null },
    note: 'Project compatibility profile: selecting this model sets 8,192 output tokens and low reasoning; saved settings are not changed on load.',
  },
};

function projectProfileWarnings(request) {
  return ['translation', 'review'].flatMap((stage) => {
    const config = stageFields[stage];
    const model = getPath(request, config.model[0]);
    const profile = projectModelProfiles[model];
    if (!profile) return [];
    const output = getPath(request, config.output[0]);
    const reasoning = getPath(request, config.reasoning[0]);
    if (output === profile.maxOutputTokens && JSON.stringify(reasoning) === JSON.stringify(profile.reasoning)) return [];
    const effort = reasoning && reasoning.mode === 'effort' ? reasoning.effort : reasoning && reasoning.mode || 'unset';
    return [`${humanize(stage)} uses ${formatNumber(output)} output tokens with ${effort} reasoning; the tested ${model} profile is ${formatNumber(profile.maxOutputTokens)} with ${profile.reasoning.effort} reasoning`];
  });
}

function confirmProjectProfileOverrides(request) {
  const warnings = projectProfileWarnings(request);
  if (!warnings.length) return true;
  return window.confirm(
    `These settings are outside a tested project profile and can create long, expensive limit failures:\n\n- ${warnings.join('\n- ')}\n\nCancel to change Advanced settings. OK dispatches them unchanged.`,
  );
}

const pricePolicies = [
  ['Translation', 'workflow.translation_price_policy'],
  ['Semantic review', 'workflow.review_price_policy'],
  ['Corrective fallback', 'workflow.fallback_price_policy'],
];

function text(element, value) {
  if (element) element.textContent = value == null ? '' : String(value);
}

function show(element, visible) {
  if (element) element.hidden = !visible;
}

function humanize(value) {
  return String(value == null ? 'unknown' : value).replaceAll('_', ' ');
}

function statusText(value) {
  const exact = String(value || 'unknown');
  return exact === 'blocked_glossary' ? 'blocked_glossary — terminology review required' : exact;
}

function runId(run) {
  return run && (run.id || run.run_id || run.document_id);
}

function runLabel(run) {
  return run && (run.source_label || run.filename || run.name || run.document_id || runId(run)) || 'Unnamed run';
}

function currentRunId() {
  return runId(state.run);
}

function runApi(id, suffix = '') {
  return `/api/runs/${encodeURIComponent(id)}${suffix}`;
}

function getPath(object, path) {
  return path.split('.').reduce((value, key) => value == null ? undefined : value[key], object);
}

function hasPath(object, path) {
  const parts = path.split('.');
  let value = object;
  for (const part of parts) {
    if (value == null || !Object.prototype.hasOwnProperty.call(value, part)) return false;
    value = value[part];
  }
  return true;
}

function setPath(object, path, value) {
  const parts = path.split('.');
  let target = object;
  parts.slice(0, -1).forEach((part) => {
    if (!target[part] || typeof target[part] !== 'object' || Array.isArray(target[part])) target[part] = {};
    target = target[part];
  });
  target[parts.at(-1)] = value;
}

function deletePath(object, path) {
  const parts = path.split('.');
  const parent = parts.slice(0, -1).reduce((value, key) => value && value[key], object);
  if (parent && typeof parent === 'object') delete parent[parts.at(-1)];
}

function firstExistingPath(object, paths) {
  return paths.find((path) => hasPath(object, path)) || null;
}

function formatNumber(value) {
  return typeof value === 'number' && Number.isFinite(value) ? new Intl.NumberFormat().format(value) : 'Unknown';
}

function formatExactCost(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unknown';
  if (value === 0) return '$0';
  // Measured OpenRouter cost is compared against a per-call spending rule, so
  // it is shown at full persisted precision instead of a rounded headline.
  return `$${value.toFixed(9).replace(/0+$/, '').replace(/\.$/, '')}`;
}

function formatElapsed(value) {
  if (typeof value === 'string' && value.trim()) return value;
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  const seconds = Math.max(0, Math.floor(value));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const rest = seconds % 60;
  return hours ? `${hours}h ${minutes}m` : minutes ? `${minutes}m ${rest}s` : `${rest}s`;
}

function formatTimestamp(value) {
  const parsed = new Date(value);
  return value && Number.isFinite(parsed.getTime())
    ? parsed.toLocaleString([], { dateStyle: 'medium', timeStyle: 'medium' })
    : 'Unknown';
}

function textIfChanged(element, value) {
  if (!element) return;
  const next = value == null ? '' : String(value);
  if (element.textContent !== next) element.textContent = next;
}

function showError(message) {
  text($('global-error-text'), message || 'The request could not be completed.');
  show($('global-error'), true);
}

function clearError() {
  show($('global-error'), false);
  text($('global-error-text'), '');
}

let actionStatusTimer = null;
function announce(message, timeout = 4500) {
  const element = $('action-status');
  text(element, message);
  show(element, true);
  clearTimeout(actionStatusTimer);
  if (timeout) actionStatusTimer = setTimeout(() => show(element, false), timeout);
}

async function api(url, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set('Accept', 'application/json');
  headers.set('Cache-Control', 'no-store');
  const response = await fetch(url, { ...options, headers, cache: 'no-store', credentials: 'same-origin' });
  const contentType = response.headers.get('Content-Type') || '';
  if (!contentType.toLowerCase().includes('application/json')) {
    throw new Error(response.ok ? 'The server returned an unexpected response.' : `Request failed (${response.status}).`);
  }
  const payload = await response.json();
  if (!response.ok || payload.ok === false) throw new Error(payload.error || `Request failed (${response.status}).`);
  return payload;
}

function hashSelection() {
  const values = new URLSearchParams(location.hash.slice(1));
  const page = Number(values.get('page'));
  return {
    id: values.get('run'),
    page: Number.isSafeInteger(page) && page >= 0 ? page : 0,
    finding: values.get('finding'),
  };
}

function persistSelection() {
  const id = currentRunId();
  if (!id) return;
  const fields = { run: id, page: String(state.selectedPage) };
  if (state.selectedFinding) fields.finding = state.selectedFinding;
  const values = new URLSearchParams(fields);
  history.replaceState(null, '', `${location.pathname}${location.search}#${values}`);
}

function setConnection(label, status) {
  const element = $('connection-status');
  text(element, label);
  element.dataset.state = status;
}

function renderCredentials() {
  const available = state.app && state.app.credential_available;
  text($('credentials-status'), available === true ? 'Credentials: available to server' : available === false ? 'Credentials: unavailable' : 'Credentials: unknown');
}

function renderModelOptions() {
  const list = $('model-options');
  list.replaceChildren();
  asArray(state.app && state.app.models).forEach((model) => {
    const id = model.model || model.id || model.name;
    if (typeof id !== 'string' || !id) return;
    const option = document.createElement('option');
    option.value = id;
    list.append(option);
  });
}

function renderLibrary() {
  const list = $('run-list');
  list.replaceChildren();
  show($('library-loading'), false);
  show($('library-empty'), state.runs.length === 0);
  const selectedId = currentRunId();
  state.runs.forEach((run) => {
    const item = document.createElement('li');
    const button = document.createElement('button');
    const title = document.createElement('strong');
    const meta = document.createElement('span');
    const id = runId(run);
    button.type = 'button';
    button.className = 'run-choice';
    button.dataset.runId = id || '';
    button.setAttribute('aria-current', id === selectedId ? 'true' : 'false');
    text(title, runLabel(run));
    text(meta, [statusText(run.status || run.state), run.page_count != null ? `${run.page_count} pages` : null].filter(Boolean).join(' · '));
    button.append(title, meta);
    button.addEventListener('click', () => selectRun(id));
    item.append(button);
    list.append(item);
  });
}

async function loadApp({ select = true, refreshModels = false } = {}) {
  const payload = await api(`/api/app${refreshModels ? '?refresh_models=1' : ''}`);
  state.app = payload;
  state.runs = asArray(payload.runs);
  renderCredentials();
  renderModelOptions();
  renderLibrary();
  if (state.request && !state.requestDirty) renderRequest();
  asArray(payload.warnings).forEach((warning) => {
    const message = String(warning);
    if (state.announcedWarnings.has(message)) return;
    state.announcedWarnings.add(message);
    announce(message);
  });
  if (!select || state.run) return;
  const selection = hashSelection();
  const wanted = selection.id;
  const first = state.runs.find((run) => runId(run) === wanted) || state.runs[0];
  if (first) await selectRun(runId(first), { page: wanted ? selection.page : 0, finding: wanted ? selection.finding : null });
}

async function importPdf(file) {
  if (!file) return;
  $('pdf-input').value = '';
  text($('upload-status'), `Importing ${file.name}…`);
  $('drop-zone').setAttribute('aria-busy', 'true');
  clearError();
  try {
    const payload = await api('/api/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/pdf', 'X-Origami-Filename': encodeURIComponent(file.name) },
      body: file,
    });
    if (!payload.run) throw new Error('The server did not return the imported run.');
    state.run = payload.run;
    state.request = payload.request || null;
    state.progress = payload.progress || null;
    const id = runId(payload.run);
    if (!id) throw new Error('The imported run has no identifier.');
    text($('upload-status'), 'Import complete.');
    announce('PDF imported. Preflight artifacts remain authoritative.');
    await loadApp({ select: false });
    await selectRun(id);
  } catch (error) {
    text($('upload-status'), 'Import failed.');
    showError(error.message);
  } finally {
    $('drop-zone').removeAttribute('aria-busy');
  }
}
async function trackedEndpoint(name, promise, fallback) {
  state.endpointStatus[name] = { state: 'loading', error: null };
  try {
    const value = await promise;
    state.endpointStatus[name] = { state: 'loaded', error: null };
    return value;
  } catch (error) {
    state.endpointStatus[name] = { state: 'error', error: error.message };
    return fallback;
  }
}



async function selectRun(id, { page = 0, finding = null } = {}) {
  if (!id) return;
  const token = ++state.loadingRun;
  clearTimeout(state.pollTimer);
  state.requestDirty = false;
  state.selectedPage = page;
  state.selectedFinding = finding;
  state.finalDecisionMessage = null;
  show($('no-run'), false);
  show($('run-workspace'), true);
  $('settings-disabled').disabled = true;
  text($('save-state'), 'Reading request…');
  setConnection('Connecting', 'loading');
  try {
    const [payload, draftPayload, reviewPayload, repairPayload, coordinatorPayload, approvalPayload] = await Promise.all([
      api(runApi(id)),
      trackedEndpoint('reviewDraft', api(runApi(id, '/review-draft')), { review_draft: null }),
      trackedEndpoint('review', api(runApi(id, '/review')), null),
      trackedEndpoint('repair', api(runApi(id, '/repair')), { repair: null }),
      trackedEndpoint('coordinator', api(runApi(id, '/coordinator')), { coordinator: null }),
      trackedEndpoint('approval', api(runApi(id, '/approval')), { approval: null }),
    ]);
    if (token !== state.loadingRun) return;
    state.run = payload.run;
    state.request = payload.request;
    state.progress = payload.progress;
    state.reviewDraft = draftPayload.review_draft || null;
    state.review = reviewPayload;
    state.repair = repairPayload.repair || null;
    state.coordinator = coordinatorPayload.coordinator || null;
    state.approval = approvalPayload.approval || null;
    let linkedFinding = queueItems().find((item) => findingKey(item) === state.selectedFinding);
    if (state.selectedFinding && !linkedFinding) {
      state.selectedFinding = null;
      announce('The linked finding is no longer current; page selection was preserved.');
    }
    if (linkedFinding) {
      state.selectedPage = linkedFinding.page_index;
    }
    if (state.review && state.review.selected_page?.page_index !== state.selectedPage) {
      state.review = await api(`/runs/${encodeURIComponent(id)}/api/review/pages/${state.selectedPage}`);
      linkedFinding = queueItems().find((item) => findingKey(item) === state.selectedFinding);
    }
    if (!state.run || !state.request) throw new Error('Run detail is incomplete.');
    asArray(state.run.warnings).forEach((warning) => announce(warning));
    const pageCount = getPageCount();
    if (pageCount && state.selectedPage >= pageCount) state.selectedPage = pageCount - 1;
    $('settings-disabled').disabled = false;
    setConnection('Connected', 'complete');
    state.reconnectMs = POLL_MS;
    renderAll();
    persistSelection();
    schedulePoll();
  } catch (error) {
    if (token !== state.loadingRun) return;
    setConnection('Reconnect needed', 'error');
    showError(error.message);
    schedulePoll();
  }
}

function getPageCount() {
  return Number(state.request && state.request.page_count || state.run && state.run.page_count || asArray(state.progress && state.progress.pages).length) || 0;
}

function getPages() {
  const pages = asArray(state.progress && state.progress.pages);
  if (pages.length) return pages;
  return asArray(state.run && state.run.pages);
}

function pageIndex(page, fallback) {
  return Number.isSafeInteger(page && page.page_index) ? page.page_index : Number.isSafeInteger(page && page.index) ? page.index : fallback;
}

function pageState(page) {
  return String(page && (page.state || page.status || page.ledger_state) || 'pending');
}

function renderAll({ preserveRequest = false } = {}) {
  renderLibrary();
  renderRunHeader();
  renderProgress();
  renderContactSheet();
  renderSelectedPage();
  renderReviewWorkbench();
  if (!preserveRequest) renderRequest();
}

function projectedUrl(...values) {
  for (const value of values) {
    const candidate = value && typeof value === 'object' ? value.url || value.href || value.preview_url : value;
    if (typeof candidate !== 'string' || !candidate) continue;
    try {
      const url = new URL(candidate, location.origin);
      if (url.origin === location.origin) return url.pathname + url.search + url.hash;
    } catch (_) {
      continue;
    }
  }
  return null;
}

function artifactUrl(descriptor) {
  if (!descriptor) return null;
  if (descriptor && typeof descriptor === 'object' && descriptor.artifact) return artifactUrl(descriptor.artifact);
  if (typeof descriptor === 'string') {
    if (descriptor.startsWith('/') || /^[a-z][a-z0-9+.-]*:/i.test(descriptor)) return projectedUrl(descriptor);
    const base = projectedUrl(state.run && state.run.artifact_base);
    return base ? `${base}${encodeURIComponent(descriptor)}` : runApi(currentRunId(), `/artifact/${encodeURIComponent(descriptor)}`);
  }
  const direct = projectedUrl(descriptor);
  if (direct) return direct;
  const path = descriptor.path || descriptor.relative_path;
  return typeof path === 'string' && path ? artifactUrl(path) : null;
}

function effectiveProgressState(progress = state.progress || {}, run = state.run || {}) {
  const jobState = String(progress.job && progress.job.state || progress.state || progress.status || '');
  if (state.approval?.acceptance) return 'accepted';
  if (['starting', 'running', 'repairing', 'stopping'].includes(jobState)) return jobState;
  const blockedKind = progress.blocked && (progress.blocked.kind || progress.blocked.reason);
  if (blockedKind) return String(blockedKind);
  const finish = asArray(progress.document).find((entry) => entry && entry.name === 'finish');
  if (finish && finish.state === 'complete' && finish.artifact) return 'finalized';
  return String(progress.document_state || jobState || run.state || run.status || 'unknown');
}

function renderRunHeader() {
  const progress = state.progress || {};
  const run = state.run || {};
  const status = effectiveProgressState(progress, run);
  text($('run-document-id'), state.request.document_id || run.document_id || currentRunId());
  text($('run-title'), runLabel(run));
  const blocked = progress.blocked && typeof progress.blocked === 'object' ? progress.blocked : progress.job && progress.job.blocked || {};
  const detail = blocked.detail || blocked.message || progress.detail || progress.message || progress.job && progress.job.message;
  text($('run-state-line'), `${statusText(status)}${detail ? ` · ${detail}` : ''}`);

  const immutable = status === 'accepted';
  const active = ['starting', 'running', 'repairing', 'stopping'].includes(status);
  const resumable = !immutable && ['stopped', 'blocked_credentials', 'blocked_route', 'blocked_glossary', 'needs_review'].includes(status);
  const retryable = !immutable && (status === 'failed' || Boolean(progress.retry_eligible || progress.eligible_failure_count > 0 || asArray(progress.retry_eligible_entries).length));
  show($('start-run'), !immutable && !active && !resumable && !['complete', 'finalized', 'needs_review', 'draft', 'review_draft'].includes(status));
  show($('stop-run'), active && !immutable);
  text($('stop-run'), status === 'stopping' ? 'Stop requested' : 'Stop after current work');
  $('stop-run').disabled = immutable || status === 'stopping' || state.actionBusy;
  show($('resume-run'), resumable);
  show($('retry-run'), retryable);
  $('save-request').disabled = immutable || state.actionBusy || active;
  ['start-run', 'resume-run', 'retry-run'].forEach((id) => { $(id).disabled = immutable || state.actionBusy; });

  const terminology = projectedUrl(
    blocked.review_url,
    progress.review_terminology_url,
    progress.glossary_review_url,
    progress.actions && progress.actions.review_terminology,
    run.review_terminology_url,
    run.glossary_review_url,
    run.review_url,
    run.actions && run.actions.review_terminology,
  );
  $('terminology-link').href = terminology || '#';
  text($('terminology-link'), status === 'blocked_glossary' && blocked.action ? blocked.action : 'Review terminology');
  show($('terminology-link'), status === 'blocked_glossary' && Boolean(terminology));

  const review = projectedUrl(progress.review_url, progress.actions && progress.actions.review, run.review_url, run.actions && run.actions.review, currentRunId() && `/runs/${encodeURIComponent(currentRunId())}/review`);
  $('review-link').href = review || '#';
  show($('review-link'), Boolean(review) && ['needs_review', 'draft', 'review_draft', 'complete', 'finalized', 'accepted'].includes(status));

  const acceptance = state.approval?.acceptance;
  const acceptedUrl = acceptance ? artifactUrl(acceptance.translated_pdf) : null;
  $('download-link').href = acceptedUrl || '#';
  text($('download-link'), 'Download accepted PDF');
  show($('download-link'), Boolean(acceptedUrl && acceptance?.translated_pdf_sha256));

  const draft = state.reviewDraft || progress.review_draft || {};
  const draftArtifact = draft.existing_draft_pdf || draft.artifact || draft.pdf;
  const draftUrl = artifactUrl(draftArtifact);
  $('draft-download-link').href = draftUrl || '#';
  text($('draft-download-link'), 'Download review draft');
  show($('draft-download-link'), Boolean(draftUrl));
  show($('build-draft'), Boolean(draft.available) && !draftUrl);
  $('build-draft').disabled = state.actionBusy;
  renderFinalDecision();
}

function renderFinalDecision() {
  const approval = state.approval;
  const accepted = approval?.acceptance;
  const preflight = approval?.preflight;
  const status = effectiveProgressState();
  const visible = Boolean(
    accepted
    || approval?.finalization_status
    || ['complete', 'finalized', 'failed', 'needs_review'].includes(status)
  );
  const bar = $('final-decision-bar');
  show(bar, visible);
  if (!visible) return;

  const canAccept = Boolean(approval?.can_accept && preflight && !accepted);
  const preview = accepted?.translated_pdf || preflight?.translated_pdf;
  const previewUrl = artifactUrl(preview);
  const previewAction = $('final-preview-action');
  previewAction.href = previewUrl || '#';
  text(previewAction, accepted ? 'Download accepted PDF' : 'Open final PDF');
  show(previewAction, Boolean(previewUrl));

  show($('looks-good'), !accepted);
  $('looks-good').disabled = !canAccept || state.actionBusy;
  show($('final-retry'), !accepted);
  $('final-retry').disabled = state.actionBusy;

  if (accepted) {
    bar.dataset.state = 'accepted';
    text($('final-decision-title'), 'Looks good — accepted');
    text($('final-decision-note'), 'The accepted PDF is locked. Download it here.');
  } else if (canAccept) {
    bar.dataset.state = 'ready';
    text($('final-decision-title'), 'Does the final PDF look good?');
    text($('final-decision-note'), 'Open it once. Looks good accepts this exact PDF and locks the run. Retry runs the strict final check again.');
  } else {
    bar.dataset.state = 'retry';
    text($('final-decision-title'), 'Final check needs a retry');
    text($('final-decision-note'), `${approval?.reason || 'The exact final PDF is not ready to accept.'} Retry refreshes the strict final check.`);
  }

  const message = state.finalDecisionMessage;
  const messageNode = $('final-decision-status');
  messageNode.dataset.kind = message?.kind || '';
  text(messageNode, message?.text || '');
}

function normalizeStageEntries() {
  const progress = state.progress || {};
  if (Array.isArray(progress.stages)) {
    return new Map(progress.stages.map((entry) => [entry.key || entry.stage || entry.name || entry.id, entry]));
  }
  if (progress.stages && typeof progress.stages === 'object') return new Map(Object.entries(progress.stages));
  if (progress.stage_progress && typeof progress.stage_progress === 'object') return new Map(Object.entries(progress.stage_progress));
  return new Map();
}

function countSummary(entry) {
  if (!entry) return 'Waiting';
  const counts = entry.counts && typeof entry.counts === 'object' ? entry.counts : entry;
  const preferred = ['complete', 'accepted', 'running', 'needs_review', 'failed', 'pending', 'skipped'];
  const numericKeys = Object.keys(counts).filter((key) => key !== 'total' && Number.isFinite(counts[key]) && counts[key] > 0);
  const ordered = [...preferred.filter((key) => numericKeys.includes(key)), ...numericKeys.filter((key) => !preferred.includes(key)).sort()];
  const parts = ordered.map((key) => `${counts[key]} ${key}`);
  if (parts.length) return parts.join(' · ');
  if (Number.isFinite(entry.complete) && Number.isFinite(entry.total)) return `${entry.complete} complete · ${Math.max(0, entry.total - entry.complete)} pending`;
  return statusText(entry.state || entry.status || entry.value || entry);
}

function progressStageLabel(stage, entries, documents) {
  if (!stage) return 'Work';
  const entry = entries.get(stage)
    || (stage === 'vision_correct' ? entries.get('vision_corrective') : null)
    || (stage === 'vision_corrective' ? entries.get('vision_correct') : null)
    || documents.get(stage);
  return entry && entry.label || humanize(stage);
}

function activeProviderCallText(progress, entries, documents) {
  const calls = asArray(progress.active_provider_calls);
  if (!calls.length) return null;
  const call = calls[0];
  const startedAt = new Date(call.started_at);
  const elapsedSeconds = Number.isFinite(startedAt.getTime())
    ? Math.max(0, (Date.now() - startedAt.getTime()) / 1000)
    : null;
  const detail = [
    progressStageLabel(call.stage, entries, documents),
    `page ${Number(call.page_index) + 1}`,
    `chunk ${Number(call.chunk_index) + 1}/${call.chunk_count}`,
    call.model,
    `${formatNumber(call.region_count)} region${call.region_count === 1 ? '' : 's'}`,
    elapsedSeconds == null ? 'waiting for provider' : `waiting ${formatElapsed(elapsedSeconds)}`,
  ];
  if (calls.length > 1) detail.unshift(`${formatNumber(calls.length)} provider calls active · oldest`);
  return detail.join(' · ');
}

function currentProgressWork(progress, entries, documents) {
  const providerCall = activeProviderCallText(progress, entries, documents);
  if (providerCall) return providerCall;
  const pages = asArray(progress.pages);
  const runningPage = pages.find((page) => pageState(page) === 'running');
  if (runningPage) {
    const index = pageIndex(runningPage, pages.indexOf(runningPage));
    return `${progressStageLabel(runningPage.stage, entries, documents)} · page ${index + 1}`;
  }
  const runningStage = [...entries.values(), ...documents.values()]
    .find((entry) => entry && (entry.state || entry.status) === 'running');
  return runningStage ? runningStage.label || humanize(runningStage.stage || runningStage.name) : 'None';
}

function pageIssueGroups(progress) {
  const grouped = new Map();
  asArray(progress.pages).forEach((page, fallback) => {
    const status = pageState(page);
    if (!ATTENTION_ISSUE_STATES.includes(status)) return;
    const recorded = typeof page.detail === 'string' ? page.detail.trim() : '';
    const detail = recorded
      || (status === 'failed' ? 'No failure detail was recorded.' : 'No review detail was recorded.');
    const key = `${status}\u0000${detail}`;
    if (!grouped.has(key)) grouped.set(key, { state: status, detail, pages: new Set(), stages: new Set(), labels: new Set() });
    const group = grouped.get(key);
    const index = pageIndex(page, fallback);
    if (Number.isSafeInteger(index)) group.pages.add(index);
    if (page.stage) group.stages.add(page.stage);
    if (page.label) group.labels.add(page.label);
  });
  return [...grouped.values()]
    .map((group) => ({
      state: group.state,
      detail: group.detail,
      pages: [...group.pages].sort((left, right) => left - right),
      stages: [...group.stages],
      labels: [...group.labels].sort(),
    }))
    .sort((left, right) => ATTENTION_ISSUE_STATES.indexOf(left.state) - ATTENTION_ISSUE_STATES.indexOf(right.state)
      || left.pages[0] - right.pages[0]);
}

function attentionIssuePageCount(groups, issueState) {
  return groups.reduce((total, group) => total + (group.state === issueState ? group.pages.length : 0), 0);
}

function attentionIssueSummary(failed, reviews, active) {
  const parts = [];
  if (failed) parts.push(`${failed} ${active ? 'prior ' : ''}page failure${failed === 1 ? '' : 's'}`);
  if (reviews) parts.push(`${reviews} page${reviews === 1 ? '' : 's'} needing review`);
  return parts.join(' · ');
}

function attentionIssueRow(group, entries, documents) {
  const item = document.createElement('li');
  const affected = document.createElement('p');
  const detail = document.createElement('p');
  const stages = [...new Set(group.stages.map((stage) => progressStageLabel(stage, entries, documents)))];
  const scope = group.labels.length === 1 && group.labels[0] === 'prerequisite' ? ' · prerequisite' : '';
  item.dataset.state = group.state;
  affected.className = 'attention-issue-pages';
  detail.className = 'attention-issue-detail';
  text(
    affected,
    `${group.state === 'failed' ? 'Failed' : 'Needs review'} · ${group.pages.length === 1 ? 'page' : 'pages'} `
    + `${formatPageRanges(group.pages)}${stages.length ? ` · ${stages.join(', ')}` : ''}${scope}`,
  );
  text(detail, group.detail);
  item.append(affected, detail);
  return item;
}

function renderRunAttention(progress, entries, documents, overall) {
  const job = progress.job || {};
  const jobState = String(job.state || overall || 'unknown');
  const active = ['starting', 'running', 'stopping'].includes(jobState);
  const issueGroups = pageIssueGroups(progress);
  const failedPageCount = attentionIssuePageCount(issueGroups, 'failed');
  const reviewPageCount = attentionIssuePageCount(issueGroups, 'needs_review');
  const hasFailures = failedPageCount > 0;
  const attention = $('run-attention');
  const attentionState = active && hasFailures ? 'running-with-failures' : jobState;
  attention.dataset.state = attentionState;
  $('attention-state').dataset.state = jobState;
  textIfChanged($('attention-state'), statusText(jobState));

  let title = `Run ${humanize(jobState)}`;
  if (active && hasFailures) title = 'Active work with prior failures';
  else if (active) title = 'Active work';
  else if (hasFailures) title = 'Page failures need attention';
  else if (jobState.startsWith('blocked')) title = 'Run blocked';
  else if (reviewPageCount) title = 'Pages need review';
  else if (['complete', 'accepted'].includes(jobState)) title = 'Run complete';
  else if (jobState === 'stopped') title = 'Run paused';
  else if (jobState === 'ready') title = 'Ready to start';
  textIfChanged($('attention-title'), title);
  const activeCalls = asArray(progress.active_provider_calls);
  const stoppingDetail = jobState === 'stopping' && activeCalls.length
    ? ` ${formatNumber(activeCalls.length)} submitted provider call${activeCalls.length === 1 ? ' is' : 's are'} still waiting for a response. Stop prevents new calls but preserves each billable response before the run pauses.`
    : '';
  textIfChanged($('attention-message'), `${job.message || 'No job message recorded.'}${stoppingDetail}`);
  textIfChanged($('attention-generation'), `Invocation ${formatNumber(job.generation)} · ${statusText(jobState)}`);
  textIfChanged($('attention-current'), currentProgressWork(progress, entries, documents));

  const updated = $('attention-updated');
  const updatedAt = job.updated_at || progress.usage && progress.usage.updated_at;
  textIfChanged(updated, formatTimestamp(updatedAt));
  const parsedUpdatedAt = new Date(updatedAt);
  updated.dateTime = updatedAt && Number.isFinite(parsedUpdatedAt.getTime()) ? parsedUpdatedAt.toISOString() : '';

  const issueHost = $('attention-issues');
  const issueList = $('attention-issue-list');
  show(issueHost, issueGroups.length > 0);
  if (!issueGroups.length) {
    if (state.attentionIssueSignature !== null) issueList.replaceChildren();
    state.attentionIssueSignature = null;
    return;
  }

  textIfChanged(
    $('attention-issues-title'),
    attentionIssueSummary(failedPageCount, reviewPageCount, active),
  );
  const signature = JSON.stringify(issueGroups);
  if (state.attentionIssueSignature === signature) return;
  issueList.replaceChildren();
  issueGroups.forEach((group) => issueList.append(attentionIssueRow(group, entries, documents)));
  state.attentionIssueSignature = signature;
}

function renderProgress() {
  const progress = state.progress || {};
  const entries = normalizeStageEntries();
  const overall = effectiveProgressState(progress);
  const documents = new Map(asArray(progress.document).map((entry) => [entry.name, entry]));
  $('stage-rail').querySelectorAll('li[data-stage]').forEach((item) => {
    const name = item.dataset.stage;
    let entry = entries.get(name);
    if (!entry && name === 'vision_correct') entry = entries.get('vision_corrective');
    if (!entry && ['prepare', 'audit', 'finish'].includes(name)) entry = documents.get(name);
    const configured = entry && typeof entry.configured === 'boolean' ? entry.configured : name !== 'vision_correct' || Boolean(getPath(state.request, 'workflow.vision_corrective'));
    let stageStatus = configured ? String(entry && (entry.state || entry.status) || 'pending') : 'not_configured';
    let summary = configured ? countSummary(entry) : 'Not configured';
    if (name === 'translate' && overall === 'blocked_glossary') {
      stageStatus = overall;
      summary = `${countSummary(entry)} · blocked_glossary`;
    } else if (name === 'translate' && ['blocked_credentials', 'blocked_route'].includes(overall)) {
      stageStatus = overall;
      summary = `${countSummary(entry)} · ${overall}`;
    }
    item.dataset.state = stageStatus;
    text(item.querySelector('.stage-value'), summary);
  });

  renderRunAttention(progress, entries, documents, overall);

  const usage = progress.usage || {};
  const totals = usage.totals || {};
  const currentWork = currentProgressWork(progress, entries, documents)
    || progress.job && progress.job.message
    || 'None';
  text($('metric-current'), currentWork);
  text($('metric-elapsed'), formatElapsed(usage.elapsed_seconds));
  text($('metric-retries'), formatNumber(usage.retries));
  text($('metric-cache'), formatNumber(usage.cache_hits));
  text($('metric-requests'), `${formatNumber(totals.requests)}${totals.unmetered_receipts ? ` · ${formatNumber(totals.unmetered_receipts)} unmetered` : ''}`);
  text($('metric-receipts'), `${formatNumber(totals.receipts)}${totals.failed_receipts ? ` · ${formatNumber(totals.failed_receipts)} failed` : ''}${totals.rejected_receipts ? ` · ${formatNumber(totals.rejected_receipts)} rejected` : ''}`);
  text($('metric-prompt-tokens'), formatNumber(totals.prompt_tokens));
  text($('metric-completion-tokens'), formatNumber(totals.completion_tokens));
  text($('metric-reasoning-tokens'), formatNumber(totals.reasoning_tokens));
  text($('metric-tokens'), formatNumber(totals.total_tokens));
  text($('metric-cost'), measuredCostText(totals));
  text($('metric-max-call'), totals.max_receipt_cost == null ? 'None recorded' : formatExactCost(totals.max_receipt_cost));
  text($('metric-max-price'), maxPriceText());
  renderReceipts(usage, totals);
  text($('poll-status'), `Updated ${new Date().toLocaleTimeString()} · ${statusText(overall)}`);
}

function measuredCostText(totals) {
  if (totals.receipts == null || totals.receipts === 0) return 'No paid call recorded';
  const unpriced = totals.unpriced_receipts || 0;
  const parts = [formatExactCost(totals.measured_cost)];
  if (totals.failed_receipts) parts.push(`${formatExactCost(totals.failed_cost)} on ${formatNumber(totals.failed_receipts)} failed call(s)`);
  if (unpriced) parts.push(`${formatNumber(unpriced)} call(s) unpriced`);
  return parts.join(' · ');
}

function maxPriceText() {
  if (!state.request) return 'Unknown until the saved request loads';
  const configured = pricePolicies
    .map(([label, path]) => {
      const policy = getPath(state.request, path);
      if (!policy) return null;
      return `${label} prompt=${policy.input_usd_per_million_tokens}/M, completion=${policy.output_usd_per_million_tokens}/M`;
    })
    .filter(Boolean);
  return configured.length ? configured.join(' · ') : 'not sent';
}

function receiptStageLabel(stage) {
  const labels = { translate: 'Translate', revise: 'Review', vision_correct: 'Correct' };
  return labels[stage] || humanize(stage);
}

function receiptSourceLabel(source) {
  if (source === 'page_evidence') return 'Settled page';
  if (source === 'failed_call') return 'Invalid response';
  return 'Partial chunk';
}

function renderReceipts(usage, totals) {
  const receipts = asArray(usage.receipts);
  const table = $('receipts-table');
  const body = $('receipts-body');
  const foot = $('receipts-foot');
  const counted = totals.receipts || 0;
  show($('receipts-empty'), receipts.length === 0);
  show(table, receipts.length > 0);
  const stages = asArray(usage.stage_totals);
  const note = receipts.length === 0
    ? 'No paid response recorded yet.'
    : `${formatNumber(counted)} paid call${counted === 1 ? '' : 's'} · ${formatNumber(totals.requests)} billed response${totals.requests === 1 ? '' : 's'} · ${measuredCostText(totals)}`;
  textIfChanged($('receipts-note'), note);
  textIfChanged(
    $('receipts-caption'),
    receipts.length < counted
      ? `Persisted paid calls, most expensive first. Showing ${formatNumber(receipts.length)} of ${formatNumber(counted)}; every total above counts all of them.`
      : 'Persisted paid calls, most expensive first. Every recorded call is listed.',
  );
  const signature = JSON.stringify([receipts, stages]);
  if (state.receiptSignature === signature) return;
  state.receiptSignature = signature;
  body.replaceChildren();
  receipts.forEach((receipt) => {
    const row = document.createElement('tr');
    const tokens = receipt.usage || {};
    const cells = [
      receiptStageLabel(receipt.stage),
      formatNumber(receipt.page_index + 1),
      receipt.chunk_count > 1 ? `${receipt.chunk_index + 1} of ${receipt.chunk_count}` : '1',
      formatNumber(tokens.requests),
      formatNumber(tokens.prompt_tokens),
      formatNumber(tokens.completion_tokens),
      formatNumber(tokens.reasoning_tokens),
      receipt.measured_cost == null ? 'Not reported' : formatExactCost(receipt.measured_cost),
      receipt.estimated_cost == null ? 'Not recorded' : formatExactCost(receipt.estimated_cost),
      receiptSourceLabel(receipt.source),
    ];
    cells.forEach((value, column) => {
      const cell = document.createElement(column === 0 ? 'th' : 'td');
      if (column === 0) cell.scope = 'row';
      text(cell, value);
      row.append(cell);
    });
    row.dataset.stage = receipt.stage;
    row.dataset.outcome = receipt.outcome || 'settled';
    body.append(row);
  });
  foot.replaceChildren();
  stages.forEach((entry) => {
    const stageTotals = entry.totals || {};
    const row = document.createElement('tr');
    const header = document.createElement('th');
    header.scope = 'row';
    text(header, `${receiptStageLabel(entry.stage)} subtotal`);
    row.append(header);
    [
      '',
      '',
      formatNumber(stageTotals.requests),
      formatNumber(stageTotals.prompt_tokens),
      formatNumber(stageTotals.completion_tokens),
      formatNumber(stageTotals.reasoning_tokens),
      formatExactCost(stageTotals.measured_cost),
      stageTotals.unestimated_receipts === stageTotals.receipts ? 'Not recorded' : formatExactCost(stageTotals.estimated_cost),
      `${formatNumber(stageTotals.receipts)} call(s)`,
    ].forEach((value) => {
      const cell = document.createElement('td');
      text(cell, value);
      row.append(cell);
    });
    foot.append(row);
  });
}

function requestedSet() {
  const requested = state.request && state.request.requested_pages;
  return Array.isArray(requested) ? new Set(requested) : null;
}

function prerequisiteSet() {
  return new Set(asArray(state.request && state.request.prerequisite_pages));
}

function previewUrl(index, size = 'page') {
  const base = projectedUrl(state.run && state.run.preview_base);
  const path = base ? `${base}${index}` : runApi(currentRunId(), `/preview/${index}`);
  return `${path}?size=${encodeURIComponent(size)}`;
}

function makePreviewImage(url, alt, onError) {
  const image = document.createElement('img');
  image.src = url;
  image.alt = alt;
  image.decoding = 'async';
  image.addEventListener('error', onError, { once: true });
  return image;
}

function scopedPageGroups() {
  const total = getPageCount();
  const requested = requestedSet();
  const prerequisites = prerequisiteSet();
  return {
    deliverables: requested ? [...requested].sort((a, b) => a - b) : Array.from({ length: total }, (_, index) => index),
    prerequisites: [...prerequisites].filter((index) => !requested || !requested.has(index)).sort((a, b) => a - b),
  };
}

function renderContactSheet() {
  const pages = getPages();
  const groups = scopedPageGroups();
  const list = $('contact-sheet');
  list.replaceChildren();
  show($('contact-loading'), false);
  show($('contact-empty'), !groups.deliverables.length);
  const byIndex = new Map(pages.map((page, index) => [pageIndex(page, index), page]));
  asArray(state.review?.pages).forEach((summary) => {
    const prior = byIndex.get(summary.page_index) || {};
    byIndex.set(summary.page_index, {
      ...prior,
      ...summary,
      artifacts: { ...(prior.artifacts || {}), ...(summary.artifacts || {}) },
    });
  });
  const appendGroup = (label, indexes, prerequisite) => {
    if (!indexes.length) return;
    const heading = document.createElement('li');
    heading.className = 'contact-group-label';
    text(heading, label);
    list.append(heading);
    indexes.forEach((index) => {
      const page = byIndex.get(index) || { page_index: index, state: 'pending' };
      const item = document.createElement('li');
      const button = document.createElement('button');
      const thumb = document.createElement('span');
      const meta = document.createElement('span');
      const number = document.createElement('strong');
      const status = document.createElement('span');
      button.type = 'button';
      button.className = 'contact-button';
      button.dataset.state = pageState(page);
      button.dataset.prerequisite = String(prerequisite);
      if (index === state.selectedPage) button.setAttribute('aria-current', 'page');
      thumb.className = 'contact-thumb contact-pair';
      const source = makePreviewImage(previewUrl(index, 'thumb'), `Source page ${index + 1}`, () => {});
      source.loading = 'lazy';
      const proofUrl = projectedUrl(page.artifacts?.proof?.preview_url);
      const proof = proofUrl ? makePreviewImage(proofUrl, `English proof page ${index + 1}`, () => {}) : null;
      thumb.append(source);
      if (proof) thumb.append(proof);
      meta.className = 'contact-meta';
      text(number, `Page ${index + 1}`);
      text(status, `${prerequisite ? 'Context prerequisite' : 'Deliverable'} · ${statusText(pageState(page))}`);
      meta.append(number, status);
      button.append(thumb, meta);
      button.addEventListener('click', () => selectPage(index));
      item.append(button);
      list.append(item);
    });
  };
  appendGroup('Deliverable scope', groups.deliverables, false);
  appendGroup('Context prerequisites — not accepted deliverables', groups.prerequisites, true);
  text($('page-selection-note'), `${groups.deliverables.length} deliverables · ${groups.prerequisites.length} context prerequisites`);
}

function findPage(index) {
  return getPages().find((page, fallback) => pageIndex(page, fallback) === index) || null;
}

function renderArtifact(host, descriptor, emptyCopy, label) {
  host.replaceChildren();
  const url = artifactUrl(descriptor);
  if (!url) {
    const empty = document.createElement('p');
    empty.className = 'viewer-empty';
    text(empty, emptyCopy);
    host.append(empty);
    return false;
  }
  if (label) {
    const marker = document.createElement('span');
    marker.className = 'viewer-label';
    text(marker, label);
    host.append(marker);
  }
  const mime = descriptor && typeof descriptor === 'object' && (descriptor.mime || descriptor.mime_type || descriptor.artifact && (descriptor.artifact.mime || descriptor.artifact.mime_type)) || '';
  if (mime === 'application/pdf' || String(url).toLowerCase().includes('.pdf')) {
    const object = document.createElement('object');
    object.data = url;
    object.type = 'application/pdf';
    object.setAttribute('aria-label', label || 'Persisted PDF artifact');
    const fallback = document.createElement('p');
    fallback.className = 'viewer-empty';
    const link = document.createElement('a');
    link.href = url;
    text(link, 'Open persisted PDF');
    fallback.append('This browser cannot show the PDF. ', link);
    object.append(fallback);
    host.append(object);
  } else {
    const image = makePreviewImage(url, label || 'Persisted page artifact', () => {
      host.replaceChildren();
      const empty = document.createElement('p');
      empty.className = 'viewer-empty';
      text(empty, 'The persisted artifact preview is unavailable.');
      host.append(empty);
    });
    host.append(image);
  }
  return true;
}

function renderSelectedPage() {
  const scopePages = scopedPageGroups().deliverables;
  const page = findPage(state.selectedPage) || { page_index: state.selectedPage, state: 'pending' };
  const index = state.selectedPage;
  const scopePosition = scopePages.indexOf(index);
  text($('page-position'), scopePosition >= 0 ? `Deliverable ${scopePosition + 1} of ${scopePages.length} · source page ${index + 1}` : `Context prerequisite · source page ${index + 1}`);
  const status = pageState(page);
  text($('selected-page-state'), statusText(status));
  $('selected-page-state').dataset.state = status;
  $('previous-page').disabled = scopePosition <= 0;
  $('next-page').disabled = scopePosition < 0 || scopePosition >= scopePages.length - 1;

  const sourceHost = $('source-preview');
  sourceHost.replaceChildren();
  const sourceImage = makePreviewImage(previewUrl(index), `Immutable source page ${index + 1}`, () => {
    sourceHost.replaceChildren();
    const empty = document.createElement('p');
    empty.className = 'viewer-empty';
    text(empty, 'Source preview is still pending or unavailable.');
    sourceHost.append(empty);
  });
  sourceHost.append(sourceImage);

  const artifacts = page.artifacts || {};
  const reviewProof = state.review?.selected_page?.page_index === index
    ? state.review.selected_page.artifacts?.proof
    : null;
  const outputArtifact = typeof page.output_artifact === 'string' && /\.(?:pdf|png|jpe?g|webp)$/i.test(page.output_artifact) ? page.output_artifact : null;
  const proof = reviewProof || page.best_available_english || page.proof || artifacts.best_available_english || artifacts.proof || artifacts.working_overlay || outputArtifact;
  const proofKind = reviewProof ? 'persisted proof' : page.proof_kind || page.preview_kind || proof && proof.kind || (proof ? 'working proof' : 'no draft');
  const fallback = page.source_fallback === true || page.source_fallback && page.source_fallback.active;
  if (proof) {
    text($('proof-label'), humanize(proofKind));
    renderArtifact($('proof-preview'), proof, 'No English artifact has been persisted.', humanize(proofKind));
  } else if (fallback) {
    text($('proof-label'), 'Source fallback — not translated');
    renderArtifact($('proof-preview'), previewUrl(index), 'Source fallback is unavailable.', 'Source fallback — not translated');
  } else {
    text($('proof-label'), 'No draft');
    renderArtifact($('proof-preview'), null, 'A labeled working proof appears when persisted.');
  }
}

async function selectPage(index) {
  const groups = scopedPageGroups();
  if (!Number.isSafeInteger(index) || ![...groups.deliverables, ...groups.prerequisites].includes(index)) return;
  state.selectedPage = index;
  state.selectedFinding = null;
  $('queue-page-filter').value = String(index);
  try {
    if (state.review) {
      state.review = await api(`/runs/${encodeURIComponent(currentRunId())}/api/review/pages/${index}`);
    }
  } catch (error) {
    showError(`Page evidence could not load: ${error.message}`);
  }
  persistSelection();
  renderContactSheet();
  renderSelectedPage();
  renderFindingQueue();
  renderFindingEvidence();
  $('preview-title').focus?.();
}

function selectAdjacentPage(offset) {
  const pages = scopedPageGroups().deliverables;
  const position = pages.indexOf(state.selectedPage);
  const target = pages[position + offset];
  if (target !== undefined) selectPage(target);
}

function formValue(element, previous) {
  if (element.type === 'checkbox') return element.checked;
  if (element.type === 'number') return element.value === '' ? previous == null ? null : '' : Number(element.value);
  if (element.value === '' && previous === null) return null;
  return element.value;
}

function populateBoundFields() {
  document.querySelectorAll('[data-path]').forEach((element) => {
    const value = getPath(state.request, element.dataset.path);
    if (element.type === 'checkbox') element.checked = Boolean(value);
    else element.value = value == null ? '' : String(value);
  });
}

function collectBoundFields(request) {
  document.querySelectorAll('[data-path]').forEach((element) => {
    const path = element.dataset.path;
    if (path.startsWith('workflow.vision_corrective.') && !$('vision-toggle').checked) return;
    const previous = getPath(request, path);
    const value = formValue(element, previous);
    if (value === '' && previous === undefined) return;
    setPath(request, path, value);
  });
}

function parsePageRanges(value, label, maximum, allowEmpty) {
  const source = value.trim();
  if (!source) {
    if (allowEmpty) return null;
    throw new Error(`${label} cannot be empty.`);
  }
  const pages = new Set();
  source.split(',').map((part) => part.trim()).filter(Boolean).forEach((part) => {
    const match = part.match(/^(\d+)(?:\s*-\s*(\d+))?$/);
    if (!match) throw new Error(`${label} must use page numbers and ranges such as 1-8, 12.`);
    const first = Number(match[1]);
    const last = Number(match[2] || match[1]);
    if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last) || first < 1 || last < first) throw new Error(`${label} contains an invalid range: ${part}.`);
    if (maximum && last > maximum) throw new Error(`${label} cannot exceed page ${maximum}.`);
    for (let page = first; page <= last; page += 1) pages.add(page - 1);
  });
  return [...pages].sort((a, b) => a - b);
}

function formatPageRanges(pages) {
  if (!Array.isArray(pages)) return '';
  const oneBased = [...new Set(pages)].sort((a, b) => a - b).map((page) => page + 1);
  const ranges = [];
  for (let index = 0; index < oneBased.length;) {
    const start = oneBased[index];
    let end = start;
    while (oneBased[index + 1] === end + 1) end = oneBased[++index];
    ranges.push(start === end ? String(start) : `${start}-${end}`);
    index += 1;
  }
  return ranges.join(', ');
}

function modelMetadata(stage) {
  const path = firstExistingPath(state.request, stageFields[stage].model);
  const id = path && getPath(state.request, path);
  const snapshot = asArray(state.request && state.request.model_snapshots).find((model) => model.model === id || model.id === id || model.name === id);
  const models = state.app && state.app.models;
  const observed = Array.isArray(models)
    ? models.find((model) => model.id === id || model.model === id || model.name === id) || null
    : models && typeof models === 'object' ? models[id] || null : null;
  if (!snapshot) return observed;
  if (!observed) return snapshot;
  const snapshotTime = Date.parse(snapshot.observed_at || '');
  const observedTime = Date.parse(observed.observed_at || '');
  return Number.isFinite(observedTime) && (!Number.isFinite(snapshotTime) || observedTime > snapshotTime) ? observed : snapshot;
}

function reasoningCapability(stage) {
  const metadata = modelMetadata(stage);
  if (!metadata || metadata.capability_verified !== true) return { verified: false, available: true, required: false, efforts: [], budget: true };
  const reasoning = metadata.reasoning;
  const explicitSupport = reasoning === false || metadata.supports_reasoning === false || reasoning === true || metadata.supports_reasoning === true || reasoning && typeof reasoning.supported === 'boolean';
  if (!explicitSupport) return { verified: false, available: true, required: false, efforts: [], budget: true };
  if (reasoning === false || metadata.supports_reasoning === false || reasoning && reasoning.supported === false) return { verified: true, available: false, required: false, efforts: [], budget: false };
  const efforts = asArray(reasoning && (reasoning.efforts || reasoning.supported_efforts) || metadata.reasoning_efforts).filter((effort) => effort !== 'none');
  return {
    verified: true,
    available: true,
    required: Boolean(reasoning && (reasoning.mandatory || reasoning.required) || metadata.reasoning_required),
    defaultEnabled: reasoning && reasoning.default_enabled,
    defaultEffort: reasoning && reasoning.default_effort,
    efforts,
    budget: reasoning && reasoning.supports_max_tokens !== false,
    minimumBudget: reasoning && reasoning.minimum_budget_tokens,
    maximumBudget: reasoning && reasoning.maximum_budget_tokens,
  };
}

function reasoningMode(value) {
  if (!value) return 'unavailable';
  if (['unavailable', 'disabled', 'effort', 'budget'].includes(value.mode)) return value.mode;
  if (value.max_tokens != null || value.budget_tokens != null) return 'budget';
  if (value.effort === 'none') return 'disabled';
  if (value.effort) return 'effort';
  return 'unavailable';
}

function saveVisibleStageControls() {
  if (!state.stageDraft || !state.request) return;
  const config = stageFields[state.stageDraft];
  const contextPath = firstExistingPath(state.request, config.context);
  const outputPath = firstExistingPath(state.request, config.output);
  const reasoningPath = firstExistingPath(state.request, config.reasoning);
  if (contextPath && $('context-limit').value !== '') setPath(state.request, contextPath, Number($('context-limit').value));
  if (outputPath && $('output-limit').value !== '') setPath(state.request, outputPath, Number($('output-limit').value));
  if (reasoningPath) {
    const mode = $('reasoning-mode').value;
    if (mode === 'unavailable') setPath(state.request, reasoningPath, { mode: 'unavailable', effort: null, max_tokens: null });
    if (mode === 'disabled') setPath(state.request, reasoningPath, { mode: 'disabled', effort: null, max_tokens: null });
    if (mode === 'effort') setPath(state.request, reasoningPath, { mode: 'effort', effort: $('reasoning-effort').value, max_tokens: null });
    if (mode === 'budget') setPath(state.request, reasoningPath, { mode: 'budget', effort: null, max_tokens: Number($('reasoning-budget').value) });
  }
}

function projectModelProfile(stage) {
  const config = ['translation', 'review'].includes(stage) ? stageFields[stage] : null;
  if (!config || !state.request) return null;
  const modelPath = firstExistingPath(state.request, config.model);
  return modelPath ? projectModelProfiles[getPath(state.request, modelPath)] || null : null;
}

function applyProjectModelProfile(stage) {
  const profile = projectModelProfile(stage);
  if (!profile) return false;
  const config = stageFields[stage];
  const outputPath = firstExistingPath(state.request, config.output);
  const reasoningPath = firstExistingPath(state.request, config.reasoning);
  if (outputPath) setPath(state.request, outputPath, profile.maxOutputTokens);
  if (reasoningPath) setPath(state.request, reasoningPath, { ...profile.reasoning });
  return true;
}

function defaultVerifiedReasoning(capability) {
  if (!capability.available) return { mode: 'unavailable', effort: null, max_tokens: null };
  if (!capability.required && capability.defaultEnabled === false) return { mode: 'disabled', effort: null, max_tokens: null };
  const preferred = capability.defaultEffort && capability.defaultEffort !== 'none' && (!capability.efforts.length || capability.efforts.includes(capability.defaultEffort))
    ? capability.defaultEffort
    : capability.efforts[0];
  if (preferred) return { mode: 'effort', effort: preferred, max_tokens: null };
  if (!capability.required) return { mode: 'disabled', effort: null, max_tokens: null };
  if (capability.budget !== false) return { mode: 'budget', effort: null, max_tokens: capability.minimumBudget || 1 };
  return null;
}

function compatibleVerifiedReasoning(persisted, capability) {
  if (!capability.verified) return persisted;
  const mode = reasoningMode(persisted);
  if (!capability.available) return defaultVerifiedReasoning(capability);
  if (mode === 'unavailable' || capability.required && mode === 'disabled') return defaultVerifiedReasoning(capability);
  if (mode === 'effort' && capability.efforts.length && !capability.efforts.includes(persisted && persisted.effort)) return defaultVerifiedReasoning(capability);
  if (mode === 'budget' && capability.budget === false) return defaultVerifiedReasoning(capability);
  if (mode === 'budget' && persisted) {
    const budget = persisted.max_tokens ?? persisted.budget_tokens;
    const bounded = Math.max(capability.minimumBudget || 1, Math.min(capability.maximumBudget || Number.MAX_SAFE_INTEGER, budget));
    if (bounded !== budget) return { mode: 'budget', effort: null, max_tokens: bounded };
  }
  return persisted;
}

function reconcileVerifiedRequestControls() {
  ['translation', 'review'].forEach((stage) => {
    const config = stageFields[stage];
    const metadata = modelMetadata(stage);
    const contextPath = firstExistingPath(state.request, config.context);
    const observedContext = metadata && metadata.capability_verified === true && Number(metadata.context_length_tokens);
    const contextValue = contextPath && getPath(state.request, contextPath);
    if (contextPath && Number.isSafeInteger(observedContext) && observedContext > 0 && (contextValue == null || Number.isFinite(contextValue) && contextValue > observedContext)) {
      setPath(state.request, contextPath, observedContext);
      state.requestDirty = true;
    }
    const reasoningPath = firstExistingPath(state.request, config.reasoning);
    const persisted = reasoningPath && getPath(state.request, reasoningPath);
    const corrected = compatibleVerifiedReasoning(persisted, reasoningCapability(stage));
    if (reasoningPath && corrected && JSON.stringify(corrected) !== JSON.stringify(persisted)) {
      setPath(state.request, reasoningPath, corrected);
      state.requestDirty = true;
    }
  });
}


function renderStageControls(stage = $('limit-stage').value) {
  state.stageDraft = stage;
  const config = stageFields[stage];
  const contextPath = firstExistingPath(state.request, config.context);
  const outputPath = firstExistingPath(state.request, config.output);
  const reasoningPath = firstExistingPath(state.request, config.reasoning);
  const metadata = modelMetadata(stage);
  const profile = projectModelProfile(stage);
  const observedContext = metadata && metadata.capability_verified === true && Number(metadata.context_length_tokens);
  let adjustment = null;

  $('context-limit').disabled = !contextPath;
  $('output-limit').disabled = !outputPath;
  let contextValue = contextPath ? getPath(state.request, contextPath) : null;
  if (contextPath && Number.isSafeInteger(observedContext) && observedContext > 0) {
    $('context-limit').max = String(observedContext);
    $('context-limit').placeholder = `Provider max ${formatNumber(observedContext)}`;
    if (contextValue == null || Number.isFinite(contextValue) && contextValue > observedContext) {
      const missing = contextValue == null;
      contextValue = observedContext;
      setPath(state.request, contextPath, contextValue);
      state.requestDirty = true;
      adjustment = missing
        ? `The verified provider context of ${formatNumber(observedContext)} tokens was added to the unsaved form.`
        : `The persisted context limit exceeded the observed provider maximum and was changed to ${formatNumber(observedContext)} in the unsaved form.`;
    }
  } else {
    $('context-limit').removeAttribute('max');
    $('context-limit').placeholder = contextPath && contextValue == null ? 'No verified planning bound' : '';
  }
  $('context-limit').value = contextPath ? contextValue ?? '' : '';
  $('output-limit').value = outputPath ? getPath(state.request, outputPath) ?? '' : '';
  $('output-limit').placeholder = outputPath && getPath(state.request, outputPath) == null ? `Default ${getPath(state.request, 'workflow.max_output_tokens') ?? ''}`.trim() : '';

  let persisted = reasoningPath ? getPath(state.request, reasoningPath) : null;
  const capability = reasoningCapability(stage);
  if (reasoningPath && capability.verified) {
    const corrected = compatibleVerifiedReasoning(persisted, capability);
    if (corrected && JSON.stringify(corrected) !== JSON.stringify(persisted)) {
      setPath(state.request, reasoningPath, corrected);
      persisted = corrected;
      state.requestDirty = true;
      adjustment = `The persisted reasoning control is not supported by the observed model metadata and was changed to ${corrected.mode === 'effort' ? corrected.effort : corrected.mode} in the unsaved form.`;
    }
  }

  const select = $('reasoning-mode');
  const modes = new Set(['unavailable']);
  if (capability.available) {
    if (!capability.required) modes.add('disabled');
    modes.add('effort');
    if (capability.budget !== false) modes.add('budget');
  }
  if (!capability.verified && persisted) modes.add(reasoningMode(persisted));
  [...select.options].forEach((option) => { option.disabled = !modes.has(option.value); });
  select.disabled = !reasoningPath || (capability.verified && modes.size === 1);
  select.value = modes.has(reasoningMode(persisted)) ? reasoningMode(persisted) : 'unavailable';
  $('reasoning-effort').disabled = !reasoningPath || (capability.verified && !capability.available);
  $('reasoning-budget').disabled = !reasoningPath || (capability.verified && (!capability.available || capability.budget === false));
  [...$('reasoning-effort').options].forEach((option) => { option.disabled = capability.efforts.length > 0 && !capability.efforts.includes(option.value); });
  $('reasoning-effort').value = persisted && persisted.effort && persisted.effort !== 'none' ? persisted.effort : capability.defaultEffort || capability.efforts[0] || 'minimal';
  $('reasoning-budget').value = persisted && (persisted.max_tokens ?? persisted.budget_tokens) || '';
  $('reasoning-budget').min = String(capability.minimumBudget || 1);
  if (capability.maximumBudget) $('reasoning-budget').max = String(capability.maximumBudget); else $('reasoning-budget').removeAttribute('max');
  show($('reasoning-effort-field'), select.value === 'effort');
  show($('reasoning-budget-field'), select.value === 'budget');
  const reasoningNote = !reasoningPath
    ? 'This request schema does not expose separate reasoning controls for this stage.'
    : adjustment || (!capability.verified
      ? 'Capability unverified. You may persist an explicit control, but the selected route can reject one it does not support.'
      : !capability.available
        ? 'Model metadata reports reasoning unavailable.'
        : capability.required
          ? 'Model metadata requires reasoning; disabled mode is unavailable.'
          : 'Reasoning is sent only in the persisted stage request.');
  text($('reasoning-note'), `${stage === 'fallback' ? 'Fallback shares translation limits and reasoning. ' : ''}${profile ? `${profile.note} ` : ''}${reasoningNote}`);
}

function renderModelNotes() {
  ['translation', 'review', 'fallback'].forEach((stage) => {
    const metadata = modelMetadata(stage);
    const note = document.querySelector(`[data-model-note="${stage}"]`);
    if (!metadata) {
      text(note, 'Capability unverified. Entering a manual model ID does not claim route support.');
      return;
    }
    const context = metadata.context_length_tokens || metadata.context_length || metadata.context_window || metadata.max_context_tokens;
    const zdr = Boolean(getPath(state.request, 'workflow.zdr'));
    const route = zdr ? metadata.zdr_route_available : metadata.route_available;
    const verification = metadata.capability_verified === true ? 'capability observed' : 'capability unverified';
    const availability = route === false ? 'route unavailable' : route === true ? 'route available' : 'route availability unverified';
    text(note, [verification, context ? `${formatNumber(context)} token context` : null, availability, metadata.pricing && metadata.pricing.as_of || metadata.pricing_snapshot_utc || metadata.pricing_as_of].filter(Boolean).join(' · '));
  });
}

function renderPricePolicies() {
  const host = $('price-policies');
  host.replaceChildren();
  pricePolicies.forEach(([label, path]) => {
    const value = getPath(state.request, path);
    const section = document.createElement('section');
    const heading = document.createElement('h5');
    const toggle = document.createElement('label');
    const toggleText = document.createElement('span');
    const enabled = document.createElement('input');
    const fields = document.createElement('div');
    section.className = 'price-policy';
    text(heading, label);
    toggle.className = 'toggle-field compact-toggle';
    text(toggleText, 'Use this explicit ceiling');
    enabled.type = 'checkbox';
    enabled.checked = Boolean(value);
    enabled.dataset.priceToggle = path;
    fields.className = 'field-grid halves';
    fields.dataset.priceFields = path;
    fields.hidden = !enabled.checked;
    [['Input USD / million', 'input_usd_per_million_tokens', 'number'], ['Output USD / million', 'output_usd_per_million_tokens', 'number'], ['Source', 'source', 'text'], ['As of', 'as_of', 'text']].forEach(([fieldLabel, key, type]) => {
      const field = document.createElement('label');
      const caption = document.createElement('span');
      const input = document.createElement('input');
      field.className = 'field';
      text(caption, fieldLabel);
      input.type = type;
      if (type === 'number') { input.min = '0'; input.step = 'any'; }
      input.value = value && value[key] != null ? String(value[key]) : '';
      input.dataset.pricePath = `${path}.${key}`;
      field.append(caption, input);
      fields.append(field);
    });
    enabled.addEventListener('change', () => { fields.hidden = !enabled.checked; markRequestDirty(); });
    toggle.append(toggleText, enabled);
    section.append(heading, toggle, fields);
    host.append(section);
  });
}

function collectPricePolicies(request) {
  pricePolicies.forEach(([, path]) => {
    const enabled = document.querySelector(`[data-price-toggle="${path}"]`);
    if (!enabled || !enabled.checked) {
      setPath(request, path, null);
      return;
    }
    const policy = {};
    document.querySelectorAll(`[data-price-path^="${path}."]`).forEach((input) => {
      const key = input.dataset.pricePath.split('.').at(-1);
      policy[key] = input.type === 'number' ? Number(input.value) : input.value;
    });
    setPath(request, path, policy);
  });
}

function fieldLabel(path) {
  return humanize(path.split('.').at(-1)).replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function appendGeneratedField(host, path, value) {
  const field = document.createElement('label');
  const label = document.createElement('span');
  let input;
  field.className = 'field';
  text(label, fieldLabel(path));
  if (typeof value === 'boolean') {
    input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = value;
    field.classList.add('boolean-field');
    if (path.startsWith('finalizer.require_')) input.disabled = true;
  } else if (typeof value === 'number' || value === null && /(?:tokens|seconds|usd_per|ratio|dpi|margin|pixels|tolerance|fraction|percent|distance|size|scale|leading|padding)/.test(path)) {
    input = document.createElement('input');
    input.type = 'number';
    input.step = typeof value === 'number' && Number.isInteger(value) ? '1' : 'any';
    input.value = value == null ? '' : String(value);
  } else if (Array.isArray(value)) {
    input = document.createElement('textarea');
    input.rows = 3;
    input.value = JSON.stringify(value);
    field.classList.add('wide');
  } else if (path.endsWith('.image_token_model')) {
    input = document.createElement('select');
    [['', 'Choose token accounting'], ['gemini3_fixed', 'Gemini fixed'], ['qwen_32px_grid', 'Qwen 32 px grid'], ['openai56_32px_grid', 'OpenAI 32 px grid']].forEach(([optionValue, optionLabel]) => {
      const option = document.createElement('option');
      option.value = optionValue;
      text(option, optionLabel);
      input.append(option);
    });
    input.value = value == null ? '' : String(value);
  } else if (path.endsWith('.output_token_parameter')) {
    input = document.createElement('select');
    [['', 'Choose output parameter'], ['max_tokens', 'max_tokens'], ['max_completion_tokens', 'max_completion_tokens']].forEach(([optionValue, optionLabel]) => {
      const option = document.createElement('option');
      option.value = optionValue;
      text(option, optionLabel);
      input.append(option);
    });
    input.value = value == null ? '' : String(value);
  } else {
    input = document.createElement('input');
    input.type = 'text';
    input.value = value == null ? '' : String(value);
  }
  input.dataset.generatedPath = path;
  input.dataset.generatedKind = Array.isArray(value) ? 'array' : value === null ? 'null' : typeof value;
  field.append(label, input);
  host.append(field);
}

function renderGeneratedObject(hostId, rootPath) {
  const host = $(hostId);
  host.replaceChildren();
  const root = getPath(state.request, rootPath);
  if (!root || typeof root !== 'object') {
    const note = document.createElement('p');
    note.className = 'field-note wide';
    text(note, `No ${humanize(rootPath)} configuration is present in this request.`);
    host.append(note);
    return;
  }
  function walk(value, path) {
    Object.entries(value).forEach(([key, child]) => {
      const childPath = `${path}.${key}`;
      if (key === 'schema_version') return;
      if (child && typeof child === 'object' && !Array.isArray(child)) walk(child, childPath);
      else appendGeneratedField(host, childPath, child);
    });
  }
  walk(root, rootPath);
}

function collectGeneratedFields(request) {
  document.querySelectorAll('[data-generated-path]').forEach((input) => {
    const path = input.dataset.generatedPath;
    let value;
    if (input.type === 'checkbox') value = input.checked;
    else if (input.type === 'number') value = Number(input.value);
    else if (input.dataset.generatedKind === 'array') {
      try { value = JSON.parse(input.value); } catch (_) { throw new Error(`${fieldLabel(path)} must be a JSON array.`); }
      if (!Array.isArray(value)) throw new Error(`${fieldLabel(path)} must be a JSON array.`);
    } else if (input.dataset.generatedKind === 'null' && input.value === '') value = null;
    else value = input.value;
    setPath(request, path, value);
  });
}

function emptyVisionConfig() {
  const template = getPath(state.app, 'templates.vision_corrective');
  if (template) return clone(template);
  return {
    candidate: {
      model: '',
      provider: '',
      endpoint_tag: '',
      pricing_snapshot_utc: '',
      input_usd_per_million_tokens: null,
      output_usd_per_million_tokens: null,
      internal_reasoning_usd_per_million_tokens: null,
      image_token_model: '',
      output_token_parameter: '',
    },
    fallback_candidate: null,
    zdr: false,
    max_output_tokens: 1024,
    timeout_seconds: 60,
    prompt_version: 'origami-crop-vision-v2',
  };
}

function validateVisionConfig(request) {
  const config = getPath(request, 'workflow.vision_corrective');
  if (!config) return;
  const routes = [['primary', config.candidate]];
  if (config.fallback_candidate) routes.push(['fallback', config.fallback_candidate]);
  routes.forEach(([label, candidate]) => {
    const requiredStrings = ['model', 'provider', 'endpoint_tag', 'pricing_snapshot_utc', 'image_token_model', 'output_token_parameter'];
    if (!candidate || requiredStrings.some((key) => typeof candidate[key] !== 'string' || !candidate[key].trim())) {
      throw new Error(`Complete every corrective vision ${label} route identity field before saving.`);
    }
    const positivePrices = ['input_usd_per_million_tokens', 'output_usd_per_million_tokens'];
    if (positivePrices.some((key) => typeof candidate[key] !== 'number' || !Number.isFinite(candidate[key]) || candidate[key] <= 0)) {
      throw new Error(`Corrective vision ${label} input and output prices must be positive numbers.`);
    }
    if (typeof candidate.internal_reasoning_usd_per_million_tokens !== 'number' || !Number.isFinite(candidate.internal_reasoning_usd_per_million_tokens) || candidate.internal_reasoning_usd_per_million_tokens < 0) {
      throw new Error(`Corrective vision ${label} reasoning price must be a non-negative number.`);
    }
  });
}

function containsSecretField(value) {
  if (!value || typeof value !== 'object') return false;
  return Object.entries(value).some(([key, child]) => /(?:api[_-]?key|secret|credential|authorization|bearer|password)/i.test(key) || containsSecretField(child));
}

function collectRequest() {
  if (!state.request) throw new Error('No persisted request is loaded.');
  saveVisibleStageControls();
  const request = clone(state.request);
  collectBoundFields(request);
  request.requested_pages = parsePageRanges($('requested-pages').value, 'Requested pages', getPageCount(), true);
  request.workflow.reference_pages = parsePageRanges($('reference-pages').value, 'Reference pages', getPageCount(), false);
  delete request.prerequisite_pages;
  collectPricePolicies(request);
  collectGeneratedFields(request);
  if (!$('vision-toggle').checked) request.workflow.vision_corrective = null;
  validateVisionConfig(request);
  if (containsSecretField(request)) throw new Error('Request JSON cannot contain credentials or secrets. Configure credentials only in the server environment.');
  return request;
}

function renderRequest() {
  if (!state.request) return;
  state.updatingForm = true;
  reconcileVerifiedRequestControls();
  populateBoundFields();
  text($('request-version'), `schema ${state.request.schema_version ?? 'unknown'}`);
  $('requested-pages').value = formatPageRanges(state.request.requested_pages);
  $('reference-pages').value = formatPageRanges(getPath(state.request, 'workflow.reference_pages'));
  const prerequisites = asArray(state.request.prerequisite_pages);
  text($('prerequisite-pages'), prerequisites.length ? `Prerequisites: ${formatPageRanges(prerequisites)}. These are derived separately from requested pages.` : 'No separate prerequisite pages are currently derived.');
  $('vision-toggle').checked = Boolean(getPath(state.request, 'workflow.vision_corrective'));
  show($('vision-settings'), $('vision-toggle').checked);
  renderModelNotes();
  renderStageControls();
  renderPricePolicies();
  if ($('vision-toggle').checked) renderGeneratedObject('vision-fields', 'workflow.vision_corrective');
  renderGeneratedObject('proof-fields', 'proof');
  renderGeneratedObject('finalizer-fields', 'finalizer');
  $('request-json').value = JSON.stringify(state.request, null, 2);
  text($('save-state'), state.requestDirty ? 'Unsaved changes' : 'Saved to run.request.json');
  text($('estimator-note'), `Context estimator: ${getPath(state.app, 'defaults.input_token_estimator_version') || 'recorded in request provenance'}.`);
  state.updatingForm = false;
}

function markRequestDirty() {
  if (state.updatingForm || !state.request) return;
  state.requestDirty = true;
  text($('save-state'), 'Unsaved changes');
}

function applyJson() {
  try {
    const request = JSON.parse($('request-json').value);
    if (!request || typeof request !== 'object' || Array.isArray(request)) throw new Error('Request JSON must be an object.');
    if (containsSecretField(request)) throw new Error('Request JSON cannot contain credentials or secrets.');
    state.request = request;
    state.requestDirty = true;
    renderRequest();
    announce('JSON applied in the browser. Save settings before starting.');
  } catch (error) {
    showError(`Request JSON was not applied: ${error.message}`);
  }
}

async function persistRequest() {
  clearError();
  try {
    const request = collectRequest();
    const payload = await api(runApi(currentRunId(), '/request'), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    state.request = payload.request;
    state.requestDirty = false;
    renderRequest();
    renderContactSheet();
    announce('Settings saved to the authoritative run request.');
    return true;
  } catch (error) {
    showError(`Settings were not saved: ${error.message}`);
    text($('save-state'), 'Save failed');
    return false;
  }
}

async function saveRequest() {
  if (!currentRunId() || state.actionBusy) return false;
  state.actionBusy = true;
  renderRunHeader();
  try {
    return await persistRequest();
  } finally {
    state.actionBusy = false;
    renderRunHeader();
  }
}

async function runAction(action) {
  if (!currentRunId() || state.actionBusy) return;
  clearError();
  state.actionBusy = true;
  renderRunHeader();
  try {
    if (action !== 'stop') {
      const candidate = collectRequest();
      if (!confirmProjectProfileOverrides(candidate)) return;
    }
    if (action === 'start' && state.requestDirty) {
      const saved = await persistRequest();
      if (!saved) return;
    }
    const payload = await api(runApi(currentRunId(), `/${action}`), { method: 'POST' });
    if (Object.prototype.hasOwnProperty.call(payload, 'progress')) state.progress = payload.progress;
    if (payload.job) state.run = { ...state.run, job: payload.job, state: payload.job.state || state.run.state };
    announce(action === 'stop' ? 'Stop requested. Current submitted work will settle.' : `${action[0].toUpperCase()}${action.slice(1)} request persisted.`);
    renderRunHeader();
    renderProgress();
    await pollProgress(true);
  } catch (error) {
    showError(`${humanize(action)} failed: ${error.message}`);
  } finally {
    state.actionBusy = false;
    renderRunHeader();
  }
}

async function buildReviewDraft() {
  if (!currentRunId() || state.actionBusy) return;
  clearError();
  state.actionBusy = true;
  renderRunHeader();
  try {
    const payload = await api(runApi(currentRunId(), '/review-draft'), { method: 'POST' });
    state.reviewDraft = payload.review_draft || null;
    announce('Review draft built from persisted page artifacts.');
  } catch (error) {
    showError(`Review draft could not be built: ${error.message}`);
  } finally {
    state.actionBusy = false;
    renderRunHeader();
  }
}


function queueItems() {
  return asArray(state.review && state.review.queue && state.review.queue.items);
}

function findingKey(item) {
  return item && (item.finding_id || [item.page_index, item.region_id, item.category, item.stage].join(':'));
}

function selectedFinding() {
  return queueItems().find((item) => findingKey(item) === state.selectedFinding) || null;
}

function pageRole(index) {
  const prerequisites = new Set(asArray(state.request && state.request.prerequisite_pages));
  return prerequisites.has(index) ? 'context_prerequisite' : 'deliverable';
}

function selectedRegion() {
  const finding = selectedFinding();
  const selected = state.review && state.review.selected_page;
  return asArray(selected && selected.regions).find((region) => region.region_id === (finding && finding.region_id)) || null;
}

function selectedRepairAttempt() {
  const finding = selectedFinding();
  if (!finding || !state.repair) return null;
  const page = asArray(state.repair.pages).find((candidate) => candidate.page_index === finding.page_index);
  const attempts = asArray(page && page.attempts).filter((attempt) => {
    const proposal = attempt.proposal || {};
    return proposal.finding_id === findingKey(finding) || (
      proposal.page_index === finding.page_index
      && asArray(proposal.source_geometry).some((geometry) => geometry.region_id === finding.region_id)
    );
  });
  return attempts.at(-1) || asArray(page && page.attempts).at(-1) || null;
}

function setOptions(select, values, allLabel = 'All') {
  if (!select) return;
  const current = select.value;
  select.replaceChildren(new Option(allLabel, ''), ...values.map((value) => new Option(humanize(value), value)));
  if ([...select.options].some((option) => option.value === current)) select.value = current;
}

function filteredFindings() {
  const page = $('queue-page-filter').value;

  const priority = $('queue-priority-filter').value;
  const category = $('queue-category-filter').value;
  const status = $('queue-status-filter').value;
  const role = $('queue-role-filter').value;
  return queueItems().filter((item) => (
    (!page || String(item.page_index) === page)
    && (!priority || item.priority === priority)
    && (!category || item.category === category)
    && (!status || item.stage === status || item.status === status)
    && (!role || pageRole(item.page_index) === role)
  ));
}
function applyFindingFilters() {
  renderFindingQueue();
  const visible = filteredFindings();
  const current = visible.find((item) => findingKey(item) === state.selectedFinding);
  if (current) return;
  if (visible[0]) {
    selectFindingItem(visible[0]);
    return;
  }
  state.selectedFinding = null;
  persistSelection();
  renderFindingEvidence();
  text($('review-workbench-note'), 'No finding matches the current filters. Editing is disabled.');
}

function renderFindingQueue() {
  const items = queueItems();
  setOptions($('queue-page-filter'), [...new Set(items.map((item) => String(item.page_index)))].sort((a, b) => Number(a) - Number(b)), 'All pages');
  [...$('queue-page-filter').options].forEach((option) => {
    if (option.value) option.textContent = `Page ${Number(option.value) + 1}`;
  });
  setOptions($('queue-category-filter'), [...new Set(items.map((item) => item.category).filter(Boolean))].sort());
  setOptions($('queue-status-filter'), [...new Set(items.flatMap((item) => [item.stage, item.status]).filter(Boolean))].sort());
  text($('queue-digest'), state.review && state.review.queue_sha256 ? state.review.queue_sha256.slice(0, 12) : 'No digest');
  const visible = filteredFindings();
  show($('queue-empty'), !visible.length);
  $('finding-list').replaceChildren(...visible.map((item) => {
    const row = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'finding-choice';
    button.dataset.priority = item.priority || 'P2';
    button.setAttribute('aria-current', String(findingKey(item) === state.selectedFinding));
    const priority = document.createElement('span');
    priority.className = 'finding-priority';
    text(priority, item.priority || 'P2');
    const copy = document.createElement('span');
    copy.className = 'finding-copy';
    const title = document.createElement('b');
    text(title, `Page ${Number(item.page_index) + 1} · ${humanize(item.category)}`);
    const detail = document.createElement('span');
    text(detail, `${pageRole(item.page_index) === 'deliverable' ? 'Deliverable' : 'Context prerequisite'} · ${item.region_id || 'page-level'} · ${item.rationale || 'No rationale'}`);
    copy.append(title, detail);
    button.append(priority, copy);
    button.addEventListener('click', () => selectFindingItem(item));
    row.append(button);
    const evidenceLinks = document.createElement('span');
    evidenceLinks.className = 'finding-evidence-links';
    asArray(item.evidence).forEach((evidence) => {
      const url = artifactUrl(evidence.artifact);
      if (!url) return;
      const link = document.createElement('a');
      link.href = url;
      text(link, `${evidence.label || evidence.detail || 'Evidence'} · ${String(evidence.sha256 || '').slice(0, 12)}`);
      evidenceLinks.append(link);
    });
    if (evidenceLinks.childElementCount) row.append(evidenceLinks);
    return row;
  }));
}

async function selectFindingItem(item) {
  state.selectedFinding = findingKey(item);
  state.selectedPage = Number(item.page_index);
  $('queue-page-filter').value = String(state.selectedPage);
  if (!state.review || state.review.selected_page?.page_index !== state.selectedPage) {
    try {
      state.review = await api(`/runs/${encodeURIComponent(currentRunId())}/api/review/pages/${state.selectedPage}`);
    } catch (error) {
      showError(`Finding evidence could not load: ${error.message}`);
      return;
    }
  }
  persistSelection();
  renderFindingQueue();
  renderContactSheet();
  renderSelectedPage();
  renderFindingEvidence();
  $('selected-finding-title').focus();
}

function artifactBinding(descriptor) {
  if (!descriptor || !descriptor.path || !descriptor.sha256) return null;
  return { artifact: descriptor.path, sha256: descriptor.sha256 };
}

function proposalPiece(proposal) {
  return ['translation_revision', 'layout_revision', 'false_positive'].find((key) => proposal && proposal[key]) || null;
}

function renderRerunPlans() {
  const rerun = state.review?.selected_page?.rerun || {};
  const plans = asArray(rerun.plans);
  const select = $('rerun-plan');
  const previous = select.value;
  select.replaceChildren(...plans.map((plan) => {
    const option = new Option(
      `${plan.label}${plan.network_review ? ' · network' : ''}${plan.available ? '' : ` · unavailable: ${plan.unavailable_reason}`}`,
      plan.id,
    );
    option.disabled = !plan.available;
    return option;
  }));
  const chosen = plans.find((plan) => plan.id === previous && plan.available)
    || plans.find((plan) => plan.available);
  select.value = chosen?.id || '';
  const last = rerun.last_record || {};
  text(
    $('rerun-hashes'),
    last.status === 'persisted'
      ? `Persisted ${last.record?.state || 'unknown'} · ${last.artifact?.sha256 || 'no record hash'}`
      : `No persisted rerun record. ${chosen?.unavailable_reason || ''}`,
  );
  $('fresh-preview').disabled = !chosen;
}
function renderSourceCrop(region) {
  const host = $('selected-crop');


  host.replaceChildren();
  const source = state.review && state.review.selected_page && state.review.selected_page.artifacts && state.review.selected_page.artifacts.source_image;
  const url = artifactUrl(source);
  if (!region || !url) {
    const empty = document.createElement('p');
    empty.className = 'viewer-empty';
    text(empty, region ? 'The source image artifact is unavailable.' : 'Choose a region-bound finding.');
    host.append(empty);
    return;
  }
  const frame = document.createElement('span');
  frame.className = 'image-overlay-frame';
  const image = makePreviewImage(url, `Source page ${state.selectedPage + 1}, selected region ${region.region_id}`);
  const box = document.createElement('span');
  box.className = 'source-region-box';
  box.dataset.label = region.region_id;
  Object.assign(box.style, {
    left: `${region.box.left * 100}%`,
    top: `${region.box.top * 100}%`,
    width: `${(region.box.right - region.box.left) * 100}%`,
    height: `${(region.box.bottom - region.box.top) * 100}%`,
  });
  frame.append(image, box);
  host.append(frame);
}

function registerPaneOverlay(host, box, label, className) {
  const image = host.querySelector(':scope > img');
  if (!image || !box) return;
  const frame = document.createElement('span');
  frame.className = 'image-overlay-frame';
  host.insertBefore(frame, image);
  frame.append(image);
  const overlay = document.createElement('span');
  overlay.className = className;
  overlay.dataset.label = label;
  Object.assign(overlay.style, {
    left: `${box.left * 100}%`,
    top: `${box.top * 100}%`,
    width: `${(box.right - box.left) * 100}%`,
    height: `${(box.bottom - box.top) * 100}%`,
  });
  frame.append(overlay);
}

function renderProposal() {
  const attempt = selectedRepairAttempt();
  const proposal = attempt && attempt.proposal;
  const decision = attempt && attempt.decision;
  const panel = $('proposal-review');
  const piece = proposalPiece(proposal);
  panel.dataset.state = decision ? decision.disposition === 'approve' ? 'approved' : 'rejected' : 'pending';
  text($('proposal-title'), proposal ? `${humanize(piece || (proposal.request_vision_review ? 'request vision review' : 'escalate'))} · attempt ${proposal.attempt_number}` : 'No proposal selected');
  text($('proposal-state'), decision ? humanize(decision.disposition) : proposal ? 'Proposed · inert' : 'Separate from current');
  $('proposal-state').dataset.state = decision && decision.disposition === 'approve' ? 'complete' : decision ? 'error' : 'pending';
  text($('proposal-rationale'), proposal ? proposal.rationale : 'A model proposal appears here without changing canonical English or layout.');
  const action = piece && proposal[piece];
  text($('proposal-changes'), action ? JSON.stringify(action, null, 2) : proposal && proposal.request_vision_review ? 'Evidence request only; no canonical edit.' : '—');
  text($('proposal-validation'), proposal ? `${humanize(attempt.validation?.outcome || proposal.validation?.outcome)}${asArray(attempt.validation?.errors).length ? ` · ${attempt.validation.errors.join('; ')}` : ' · preserve-token and geometry policy recorded'}` : '—');
  text($('proposal-evidence'), proposal ? asArray(proposal.evidence_artifacts).map((item) => `${item.artifact} ${item.sha256.slice(0, 12)}`).join('\n') || proposal.repair_request_sha256 : '—');
  text($('proposal-route'), proposal ? `${proposal.model?.requested_model || 'unknown'} → ${proposal.model?.resolved_model || 'unknown'} / ${proposal.model?.provider || 'unknown'} · confidence ${proposal.confidence}` : '—');
  const callCost = attempt?.receipt?.provenance?.actual_cost_usd ?? attempt?.receipt?.provenance?.predicted_cost_usd;
  text($('proposal-cost'), attempt ? formatExactCost(callCost) : '—');
  const allowed = new Set(asArray(attempt?.allowed_actions));
  $('approve-proposal').disabled = !allowed.has('approve_proposal') || state.actionBusy;
  $('approve-piece').disabled = !allowed.has('approve_piece') || state.actionBusy;
  $('reject-proposal').disabled = !allowed.has('reject') || state.actionBusy;
  $('escalate-proposal').disabled = !allowed.has('escalate') || state.actionBusy;
  panel.setAttribute('aria-busy', String(state.actionBusy));
}

function renderFindingEvidence() {
  const finding = selectedFinding();
  const region = selectedRegion();
  const selected = state.review && state.review.selected_page;
  text($('selected-finding-kicker'), finding ? `Page ${finding.page_index + 1} · ${finding.priority}` : 'No selection');
  text($('selected-finding-title'), finding ? humanize(finding.category) : 'Select a queue finding');
  text($('selected-finding-status'), finding ? finding.priority : 'Pending');
  $('selected-finding-status').dataset.state = finding && ['P0', 'P1'].includes(finding.priority) ? 'error' : finding ? 'needs_review' : 'pending';
  text($('trace-finding'), finding ? findingKey(finding).slice(0, 12) : '—');
  text($('trace-source'), region ? region.region_id : 'Page-level');
  const attempt = selectedRepairAttempt();
  text($('trace-proposal'), attempt && attempt.proposal_artifact ? attempt.proposal_artifact.sha256?.slice(0, 12) : 'None');
  text($('trace-audit'), region?.proof?.disposition?.disposition || selected?.status || '—');
  renderSourceCrop(region);
  if (region) {
    registerPaneOverlay($('source-preview'), region.box, `Source ${region.region_id}`, 'source-region-box');
    const proofBox = region.proof?.placement?.replacement_box || region.proof?.placement?.box || region.box;
    registerPaneOverlay($('proof-preview'), proofBox, `Proof ${region.region_id}`, 'proof-region-box');
  }
  text($('crop-caption'), region ? `${Object.values(region.box).map((value) => Number(value).toFixed(4)).join(', ')}` : 'Normalized geometry');
  text($('evidence-ocr'), region?.ocr_text || '—');
  text($('evidence-alternatives'), asArray(finding?.ocr_adjudication?.readings).join('\n') || asArray(attempt?.proposal?.alternatives).join('\n') || 'None recorded');
  text($('evidence-glossary'), asArray(region?.glossary_terms).join(', ') || 'None matched');
  text($('evidence-english'), region?.english || 'No current English');
  text($('evidence-dependency'), finding ? `${humanize(pageRole(finding.page_index))}; ${finding.consumer || finding.stage || 'no named consumer'}` : '—');
  text($('evidence-validation'), [finding?.rationale, region?.review?.rationale, region?.scorecard?.rationale].filter(Boolean).join('\n') || '—');
  text($('geometry-evidence'), region ? JSON.stringify({ source_polygon: region.polygon, replacement: region.proof?.placement, disposition: region.proof?.disposition }, null, 2) : 'No geometry selected.');
  const provenance = attempt?.proposal?.model || selected?.evidence?.review?.data?.result?.provenance || {};
  text($('evidence-model'), `${provenance.resolved_model || provenance.model || '—'} / ${provenance.provider || '—'}`);
  text($('evidence-prompt'), `${provenance.prompt_version || '—'} / ${JSON.stringify(provenance.reasoning || {})}`);
  text($('evidence-privacy'), `${provenance.zdr === true ? 'ZDR' : provenance.zdr === false ? 'non-ZDR' : 'unknown ZDR'} / ${provenance.vision_input_mode || 'text only'}`);
  text($('evidence-cost'), attempt ? `${attempt.call?.artifact || 'receipt'} · ${formatExactCost(attempt.receipt?.provenance?.actual_cost_usd ?? attempt.receipt?.provenance?.predicted_cost_usd)}` : '—');
  text($('evidence-hashes'), `${selected?.artifacts?.proof?.sha256 || 'no proof'}\n${selected?.artifacts?.proof_audit?.sha256 || 'no audit'}\n${state.review?.queue_sha256 || 'no queue'}`);
  const form = $('translation-decision-form');
  form.elements.english.value = region?.english || '';
  const layoutForm = $('layout-decision-form');
  const bookDecision = state.review?.editable?.book_decision?.artifact || {};
  const currentLayout = asArray(bookDecision.layout_revisions).find((revision) => (
    revision.page_index === finding?.page_index
    && revision.region_id === region?.region_id
  ));
  const boxLine = (box) => box ? [box.left, box.top, box.right, box.bottom].join(', ') : '';
  const boxLines = (boxes) => asArray(boxes).map(boxLine).join('\n');
  const replacement = currentLayout?.replacement_box || region?.proof?.placement?.replacement_box || region?.box;
  layoutForm.elements.replacement_box.value = boxLine(replacement);
  layoutForm.elements.cleanup_exclusions.value = boxLines(currentLayout?.cleanup_excluded_boxes);
  layoutForm.elements.marker_cleanup.value = boxLines(currentLayout?.marker_cleanup_boxes);
  layoutForm.elements.marker_reinclude.value = '';
  layoutForm.elements.reviewer.value = bookDecision.reviewer || '';
  layoutForm.elements.reason.value = currentLayout?.reason || '';
  text($('pixel-box-readout'), region ? `Normalized: ${Object.values(region.box).map((value) => Number(value).toFixed(4)).join(', ')} · pixels are derived at the renderer boundary` : 'Pixels: select a region');
  renderRerunPlans();
  renderProposal();
}

function renderGovernance() {
  const scope = getPath(state.request || {}, 'privacy.vision_upload_scope') || 'none';
  const repairConfig = getPath(state.request || {}, 'workflow.repair') || {};
  text($('vision-scope-summary'), `Saved for this document only: ${humanize(scope)}. PDF and multipage uploads remain prohibited.`);
  const attempt = selectedRepairAttempt();
  const proposal = attempt?.proposal;
  const provenance = proposal?.model;
  const imageEvidence = asArray(proposal?.image_evidence);
  const inputKinds = [...new Set(imageEvidence.map((item) => item.kind))];
  text($('vision-actual-scope'), inputKinds.length ? inputKinds.map(humanize).join(', ') : 'No image input persisted for this call');
  text($('vision-input-mode'), provenance?.vision_input_mode ? `${humanize(provenance.vision_input_mode)} actual request mode; configured policy ${humanize(repairConfig.vision_input_mode || 'crops')}` : `No vision call; configured policy ${humanize(repairConfig.vision_input_mode || 'crops')}`);
  const callGate = proposal?.request_vision_review?.full_page_gate;
  const gateProjection = state.repair?.vision_gate;
  const gateResults = asArray(gateProjection?.results).map((result) => `${result.candidate?.model || 'unknown model'} / ${result.candidate?.provider || 'unknown provider'} · repair ${result.repair_evidence} · OCR/layout ${result.ocr_layout_adapter}`);
  text($('vision-gate'), callGate ? `Actual call matched ${callGate.artifact} · ${callGate.sha256}\n${gateResults.join('\n')}` : gateProjection?.status === 'available' ? `${gateProjection.artifact?.path || 'gate.decision.json'} · ${gateProjection.artifact?.sha256 || 'no hash'}\n${gateResults.join('\n')}` : gateProjection?.reason || 'Disabled: no current measured gate.');
  text($('vision-crops'), imageEvidence.filter((item) => item.kind === 'crop').map((item) => `${item.image?.artifact || 'missing crop path'} · ${item.image?.sha256 || 'no hash'} · ${item.width_px}×${item.height_px}`).join('\n') || 'No crop input persisted');
  text($('vision-receipt'), attempt ? `${attempt.call?.artifact || 'receipt'} · ${formatExactCost(attempt.receipt?.provenance?.actual_cost_usd ?? attempt.receipt?.provenance?.predicted_cost_usd)}` : '—');

  const coordinator = state.coordinator && state.coordinator.record;
  text($('coordinator-summary'), coordinator ? `${humanize(coordinator.phase)} · ${humanize(coordinator.repair_state || coordinator.finalization_status || 'pending')}` : 'No coordinator record.');
  const activity = asArray(state.repair?.pages).flatMap((page) => asArray(page.attempts).map((entry) => (
    `p${page.page_number} · ${entry.finding_id.slice(0, 10)} · c${entry.cycle_number}/a${entry.attempt_number} · ${humanize(entry.role)} · ${humanize(entry.validation?.outcome)} · ${entry.cache_hit ? 'cache hit' : entry.reconciled_reuse ? 'reconciled reuse' : entry.persisted_reusable ? 'persisted reusable' : 'fresh'} · ${formatNumber(entry.receipt?.provenance?.usage?.total_tokens)} tokens · ${formatExactCost(entry.receipt?.provenance?.actual_cost_usd ?? entry.receipt?.provenance?.predicted_cost_usd)}`
  )));
  text($('repair-page-states'), activity.join('\n') || (coordinator ? `Pending ${asArray(coordinator.pending_pages).map((page) => page + 1).join(', ') || 'none'} · settled ${asArray(coordinator.settled_pages).map((page) => page + 1).join(', ') || 'none'} · caps ${repairConfig.max_attempts_per_finding || '—'} attempts / ${repairConfig.max_page_repair_cycles || '—'} cycles` : '—'));
  text($('repair-stop-state'), state.repair?.session?.cooperative_stop?.requested ? state.repair.session.cooperative_stop.reason : 'Not requested');
  text($('repair-queue-digest'), coordinator?.queue_sha256 || state.review?.queue_sha256 || '—');
  text($('repair-cost-summary'), coordinator ? `${formatExactCost(coordinator.totals?.measured_cost_usd)} measured · ${formatExactCost(coordinator.totals?.estimated_cost_usd)} estimated` : '—');

  const approval = state.approval;
  const accepted = Boolean(state.approval?.acceptance);
  show($('accepted-export-form'), accepted);
  const repairConfigured = repairConfig.enabled === true;
  const repairActive = ['repairing', 'running'].includes(state.approval?.job_state);
  const repairResumable = state.repair?.session?.state === 'needs_review' || state.repair?.session?.state === 'running';
  text($('start-repair'), repairResumable ? 'Resume bounded repair' : 'Repair current blockers');
  if (approval?.residue_eligible_only) {
    text($('review-link'), 'Record scoped residue waiver');
    show($('review-link'), true);
  }
  show($('start-repair'), repairConfigured && !accepted);
  $('start-repair').disabled = !repairConfigured || repairActive || accepted || state.actionBusy;
  $('start-repair').title = !repairConfigured ? 'Repair is not configured for this request.' : repairActive ? 'Repair is already active.' : accepted ? 'Immutable acceptance freezes canonical mutations.' : '';

  const preflight = approval?.preflight;
  show($('accept-run'), Boolean(approval?.can_accept));
  $('accept-run').disabled = !approval?.can_accept;
  $('acceptance-fields').disabled = !approval?.can_accept;
  $('acceptance-form').dataset.ready = String(Boolean(approval?.can_accept));
  text($('acceptance-reason'), approval?.residue_eligible_only ? `${approval.reason} Exact residue evidence is shown below. Record the scoped waiver in advanced review, rerun proof/finalization, then return to approve only after pass.` : approval?.reason || 'Acceptance is unavailable until the strict current finalization passes.');
  text($('approval-summary'), preflight ? JSON.stringify({
    scope: preflight.scope,
    scope_id: preflight.scope_id,
    deliverable_pages: asArray(preflight.ordered_deliverable_pages).map((page) => page + 1),
    snapshot_sha256: preflight.snapshot_sha256,
    run_request_sha256: preflight.run_request_sha256,
    queue_sha256: preflight.queue_sha256,
    finalization_result_sha256: preflight.finalization_result_sha256,
    translated_pdf_sha256: preflight.translated_pdf_sha256,
    audit_sha256: preflight.audit_sha256,
    report_sha256: preflight.report_sha256,
  }, null, 2) : approval?.residue_eligible_only ? JSON.stringify({ blockers: approval.blockers, residue_eligibility: approval.residue_eligibility }, null, 2) : 'No passing approval snapshot.');
  text($('acceptance-status'), accepted ? `Accepted transaction ${approval.acceptance.transaction_id} · version ${approval.acceptance.version}` : '');

  const authorityError = ['review', 'repair', 'approval'].some((name) => state.endpointStatus[name]?.state === 'error');
  const frozen = accepted;
  const mutationDisabled = frozen || authorityError;
  $('settings-disabled').disabled = mutationDisabled;
  ['translation-decision-form', 'layout-decision-form'].forEach((id) => {
    $(id).querySelectorAll('input, textarea, select, button').forEach((control) => { control.disabled = mutationDisabled || !selectedRegion(); });
  });
  $('fresh-preview').disabled = mutationDisabled || $('fresh-preview').disabled;
  if (mutationDisabled) {
    ['approve-proposal', 'approve-piece', 'reject-proposal', 'escalate-proposal', 'start-repair'].forEach((id) => { $(id).disabled = true; });
    ['save-request', 'start-run', 'resume-run', 'retry-run', 'build-draft'].forEach((id) => {
      $(id).disabled = true;
      if (frozen) show($(id), false);
    });
  }
}

function renderReviewWorkbench() {
  const errors = Object.entries(state.endpointStatus)
    .filter(([, value]) => value.state === 'error')
    .map(([name, value]) => `${humanize(name)}: ${value.error}`);
  const loading = Object.values(state.endpointStatus).some((value) => value.state === 'loading');
  text(
    $('review-workbench-note'),
    errors.length
      ? `Showing last good evidence where available. Refresh required before mutation. ${errors.join(' · ')}`
      : loading
      ? 'Loading persisted review, repair, coordinator, and approval evidence…'
      : queueItems().length
      ? 'Current canonical evidence loaded. Browser state has no decision authority.'
      : 'Loaded successfully: the current canonical queue is empty.',
  );
  renderFindingQueue();
  renderFindingEvidence();
  renderGovernance();
}

async function refreshWorkbench() {
  const id = currentRunId();
  if (!id) return;
  try {
    const [review, repair, coordinator, approval] = await Promise.all([
      trackedEndpoint('review', api(runApi(id, '/review')), null),
      trackedEndpoint('repair', api(runApi(id, '/repair')), { repair: null }),
      trackedEndpoint('coordinator', api(runApi(id, '/coordinator')), { coordinator: null }),
      trackedEndpoint('approval', api(runApi(id, '/approval')), { approval: null }),
    ]);
    if (review) state.review = review;
    if (repair.repair) state.repair = repair.repair;
    if (coordinator.coordinator) state.coordinator = coordinator.coordinator;
    if (approval.approval) state.approval = approval.approval;
    const selectedItem = queueItems().find((item) => findingKey(item) === state.selectedFinding);
    const selectedIndex = selectedItem ? selectedItem.page_index : state.selectedPage;
    if (state.review && state.review.selected_page?.page_index !== selectedIndex) {
      const pageReview = await trackedEndpoint(
        'reviewPage',
        api(`/runs/${encodeURIComponent(id)}/api/review/pages/${selectedIndex}`),
        null,
      );
      if (pageReview) state.review = pageReview;
    }
    renderReviewWorkbench();
  } catch (error) {
    showError(`Evidence refresh failed: ${error.message}`);
  }
}

async function saveTranslationDecision(form) {
  const finding = selectedFinding();
  const region = selectedRegion();
  const descriptor = state.review?.editable?.translation_revision;
  const status = $('translation-decision-status');
  try {
    if (!finding || !region || !descriptor || !(descriptor.artifact || descriptor.template)) throw new Error('No strict region decision template is available.');
    const reviewer = form.elements.reviewer.value.trim();
    const reason = form.elements.reason.value.trim();
    if (!reviewer || !reason) throw new Error('Reviewer and reason are required.');
    const artifact = clone(descriptor.artifact || descriptor.template);
    const disposition = form.elements.disposition.value;
    artifact.reviewer = reviewer;
    artifact.reviewed_at = new Date().toISOString();
    artifact.revisions = asArray(artifact.revisions).filter((entry) => entry.region_id !== region.region_id);
    artifact.accepted_region_ids = asArray(artifact.accepted_region_ids).filter((id) => id !== region.region_id);
    if (disposition === 'accepted') artifact.accepted_region_ids.push(region.region_id);
    else artifact.revisions.push({
      region_id: region.region_id,
      english: disposition === 'revised' ? form.elements.english.value.trim() : null,
      disposition,
      severity: ['P0', 'P1'].includes(finding.priority) ? 'error' : 'warning',
      category: finding.category || 'translation',
      rationale: reason,
    });
    await api(`/runs/${encodeURIComponent(currentRunId())}/api/review/pages/${finding.page_index}/revision`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ expected_sha256: descriptor.sha256, artifact }) });
    status.dataset.kind = 'success';
    text(status, 'Strict region decision persisted. Run a fresh proof before judging success.');
    await refreshWorkbench();
  } catch (error) {
    status.dataset.kind = 'error';
    text(status, error.message);
  }
}

function parseBoxes(value, label) {
  return value.split('\n').map((line) => line.trim()).filter(Boolean).map((line, index) => {
    const numbers = line.split(/[,\s]+/).map(Number);
    if (numbers.length !== 4 || numbers.some((number) => !Number.isFinite(number) || number < 0 || number > 1)) throw new Error(`${label} ${index + 1} needs four normalized values from 0 to 1.`);
    if (numbers[0] >= numbers[2] || numbers[1] >= numbers[3]) throw new Error(`${label} ${index + 1} has inverted bounds.`);
    return { left: numbers[0], top: numbers[1], right: numbers[2], bottom: numbers[3] };
  });
}

async function saveLayoutDecision(form) {
  const finding = selectedFinding();
  const region = selectedRegion();
  const descriptor = state.review?.editable?.book_decision;
  const status = $('layout-decision-status');
  try {
    if (!finding || !region || !descriptor || !(descriptor.artifact || descriptor.template)) throw new Error('No strict layout decision template is available.');
    const artifact = clone(descriptor.artifact || descriptor.template);
    const reason = form.elements.reason.value.trim();
    const reviewer = form.elements.reviewer.value.trim();
    if (!reviewer || !reason) throw new Error('Layout reviewer and reason are required.');
    const replacement = parseBoxes(form.elements.replacement_box.value, 'Replacement box');
    artifact.reviewer = reviewer;
    artifact.reviewed_at = new Date().toISOString();
    artifact.layout_revisions = asArray(artifact.layout_revisions).filter((entry) => !(entry.page_index === finding.page_index && entry.region_id === region.region_id));
    artifact.layout_revisions.push({
      page_index: finding.page_index,
      region_id: region.region_id,
      replacement_box: replacement[0] || null,
      cleanup_excluded_boxes: [
        ...parseBoxes(form.elements.cleanup_exclusions.value, 'Cleanup exclusion'),
        ...parseBoxes(form.elements.marker_reinclude.value, 'Marker reinclude preservation'),
      ],
      marker_cleanup_boxes: parseBoxes(form.elements.marker_cleanup.value, 'Marker cleanup'),
      supplemental_cleanup_boxes: [],
      orientation: null,
      reason,
    });
    await api(`/runs/${encodeURIComponent(currentRunId())}/api/review/book-decision`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ expected_sha256: descriptor.sha256, artifact }) });
    status.dataset.kind = 'success';
    text(status, 'Strict layout decision persisted. Font size remains renderer evidence; the 6 pt floor was not changed.');
    await refreshWorkbench();
  } catch (error) {
    status.dataset.kind = 'error';
    text(status, error.message);
  }
}

async function rerunFreshPreview() {
  const selected = state.review?.selected_page;
  const plan = asArray(selected?.rerun?.plans).find((item) => item.id === $('rerun-plan').value && item.available);
  try {
    const reviewer = $('rerun-reviewer').value.trim();
    const reason = $('rerun-reason').value.trim();
    if (!plan || !reviewer || !reason) throw new Error('A runnable plan, reviewer, and reason are required.');
    const request = { schema_version: 1, page_index: selected.page_index, reviewer, reason, requested_at: new Date().toISOString(), actions: plan.actions, expected_queue_sha256: plan.expected_queue_sha256, expected_ledger_sha256: plan.expected_ledger_sha256, expected_inputs: plan.expected_inputs };
    const result = await api(`/runs/${encodeURIComponent(currentRunId())}/api/review/pages/${selected.page_index}/rerun`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request) });
    text($('rerun-hashes'), `Persisted ${result.record_sha256 || 'record'} · state ${result.record?.state || 'unknown'} · queue/proof are read back, never inferred.`);
    await refreshWorkbench();
  } catch (error) {
    text($('rerun-hashes'), `Rerun unavailable: ${error.message}`);
  }
}

async function decideProposal(disposition, approvalScope = 'proposal') {
  const attempt = selectedRepairAttempt();
  const status = $('proposal-action-status');
  const action = disposition === 'approve'
    ? approvalScope === 'independent_piece' ? 'approve_piece' : 'approve_proposal'
    : disposition;
  try {
    if (!asArray(attempt?.allowed_actions).includes(action)) throw new Error('The server did not validate this proposal action.');
    const proposal = attempt?.proposal;
    const proposalBinding = artifactBinding(attempt?.proposal_artifact);
    const sessionBinding = artifactBinding(state.repair?.session_artifact);
    const reviewer = $('proposal-reviewer').value.trim();
    const feedback = $('proposal-feedback').value.trim();
    if (!proposal || !proposalBinding || !sessionBinding) throw new Error('No exact proposal/session binding is selected.');
    if (!reviewer || !feedback) throw new Error('Reviewer and nonempty feedback or approval reason are required.');
    state.actionBusy = true;
    renderProposal();
    const body = {
      schema_version: 1,
      proposal: proposalBinding,
      session: sessionBinding,
      disposition,
      approval_scope: approvalScope,
      approved_piece: approvalScope === 'independent_piece' ? attempt.allowed_piece : null,
      reviewer,
      feedback,
      requested_at: new Date().toISOString(),
    };
    const result = await api(runApi(currentRunId(), '/repair/proposals/decision'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    status.dataset.kind = 'success';
    text(status, disposition === 'approve' ? `Approved and rerun persisted: ${result.rerun?.record_artifact?.sha256 || result.decision?.decision_sha256}` : `${humanize(disposition)} feedback persisted for the next bounded attempt.`);
    await refreshWorkbench();
  } catch (error) {
    status.dataset.kind = 'error';
    text(status, error.message);
  } finally {
    state.actionBusy = false;
    renderProposal();
  }
}

async function startRepairReview() {
  try {
    await api(runApi(currentRunId(), '/repair'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ schema_version: 1 }) });
    announce('Bounded repair started or resumed. Stop remains cooperative.');
    await refreshWorkbench();
  } catch (error) {
    showError(`Repair could not start: ${error.message}`);
  }
}

async function retryFinalDecision() {
  if (!currentRunId() || state.actionBusy || state.approval?.acceptance) return;
  const id = currentRunId();
  const page = state.selectedPage;
  const finding = state.selectedFinding;
  state.actionBusy = true;
  state.finalDecisionMessage = { kind: 'loading', text: 'Retrying the next strict check…' };
  renderFinalDecision();
  try {
    const repairConfigured = getPath(state.request, 'workflow.repair.enabled') === true;
    const blockers = asArray(state.approval?.blockers);
    const progress = state.progress || {};
    const retryEligible = Boolean(
      progress.retry_eligible
      || progress.eligible_failure_count > 0
      || asArray(progress.retry_eligible_entries).length
    );
    if (repairConfigured && blockers.length) {
      await api(runApi(id, '/repair'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ schema_version: 1 }),
      });
    } else if (retryEligible) {
      await api(runApi(id, '/retry'), { method: 'POST' });
    } else {
      await api(runApi(id, '/finalize'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ schema_version: 1 }),
      });
    }
    await selectRun(id, { page, finding });
    state.finalDecisionMessage = state.approval?.can_accept
      ? { kind: 'success', text: 'Retry finished. Review the final PDF, then choose Looks good or Retry.' }
      : { kind: 'warning', text: state.approval?.reason || 'Retry finished, but the final PDF still needs another pass.' };
  } catch (error) {
    state.finalDecisionMessage = { kind: 'error', text: `Retry failed: ${error.message}` };
  } finally {
    state.actionBusy = false;
    renderRunHeader();
  }
}

async function approveCurrentRun(form = $('acceptance-form')) {
  if (!currentRunId() || state.actionBusy) return;
  const id = currentRunId();
  const page = state.selectedPage;
  const finding = state.selectedFinding;
  const status = $('acceptance-status');
  state.actionBusy = true;
  state.finalDecisionMessage = { kind: 'loading', text: 'Accepting this exact PDF…' };
  renderFinalDecision();
  try {
    if (!state.approval?.preflight) throw new Error('The final PDF changed. Choose Retry first.');
    const body = {
      schema_version: 1,
      selected_output_roles: state.approval.preflight.selected_output_roles,
      expected_preflight: clone(state.approval.preflight),
      acknowledge_immutable_transaction: true,
      delivery_destination: null,
      acknowledge_external_destination: false,
    };
    const reviewer = form?.elements?.reviewer?.value.trim();
    const comment = form?.elements?.comment?.value.trim();
    if (reviewer) body.reviewer = reviewer;
    if (comment) body.comment = comment;
    const result = await api(runApi(id, '/acceptance'), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    status.dataset.kind = 'success';
    text(status, `Accepted transaction ${result.acceptance.transaction_id} · version ${result.acceptance.version}`);
    await selectRun(id, { page, finding });
    state.finalDecisionMessage = { kind: 'success', text: 'Accepted. The PDF is locked and ready to download.' };
  } catch (error) {
    status.dataset.kind = 'error';
    text(status, error.message);
    state.finalDecisionMessage = { kind: 'error', text: `Looks good failed: ${error.message}` };
  } finally {
    state.actionBusy = false;
    renderRunHeader();
  }
}

async function exportAcceptedPdf(form) {
  const status = $('accepted-export-status');
  try {
    const acceptance = state.approval?.acceptance;
    const destination = form.elements.destination.value.trim();
    if (!acceptance) throw new Error('No current immutable acceptance is available.');
    if (!destination) throw new Error('An explicit absolute destination path is required.');
    if (!form.elements.acknowledge_external_destination.checked) throw new Error('Acknowledge the external destination.');
    const result = await api(runApi(currentRunId(), '/export'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        schema_version: 1,
        transaction_id: acceptance.transaction_id,
        translated_pdf_sha256: acceptance.translated_pdf_sha256,
        destination,
        acknowledge_external_destination: true,
      }),
    });
    status.dataset.kind = 'success';
    text(status, `Exported ${result.export.exported_sha256} · result ${result.export.result_sidecar}`);
  } catch (error) {
    status.dataset.kind = 'error';
    text(status, error.message);
  }
}

async function enterReview(label) {
  if (!currentRunId() || state.actionBusy) return;
  clearError();
  state.actionBusy = true;
  renderRunHeader();
  try {
    const payload = await api(runApi(currentRunId(), '/review-queue'), { method: 'POST' });
    const url = projectedUrl(payload.review_url);
    if (!url) throw new Error('The server did not return a same-origin review route.');
    announce(`${label} queue prepared. Opening the persisted review workspace.`, 0);
    location.assign(url);
  } catch (error) {
    showError(`${label} could not open: ${error.message}`);
  } finally {
    state.actionBusy = false;
    renderRunHeader();
  }
}

async function pollProgress(immediate = false) {
  clearTimeout(state.pollTimer);
  const id = currentRunId();
  if (!id) {
    try {
      await loadApp();
      setConnection('Connected', 'complete');
      state.reconnectMs = POLL_MS;
    } catch (error) {
      setConnection('Reconnecting', 'error');
      state.reconnectMs = Math.min(MAX_RECONNECT_MS, Math.round(state.reconnectMs * 1.6));
    }
    if (!currentRunId()) schedulePoll(state.reconnectMs);
    return;
  }
  try {
    const payload = await api(runApi(id, '/progress'));
    if (id !== currentRunId()) return;
    state.progress = payload.progress;
    state.reconnectMs = POLL_MS;
    state.pollCount += 1;
    setConnection('Connected', 'complete');
    renderRunHeader();
    renderProgress();
    renderContactSheet();
    renderSelectedPage();
    if (state.pollCount % 5 === 0) {
      const detail = await api(runApi(id));
      if (id !== currentRunId()) return;
      state.run = detail.run;
      state.progress = detail.progress;
      if (!state.requestDirty) state.request = detail.request;
      renderAll({ preserveRequest: state.requestDirty });
      await refreshWorkbench();
    }
    if (state.pollCount % 15 === 0) await loadApp({ select: false });
  } catch (error) {
    if (id !== currentRunId()) return;
    setConnection('Reconnecting', 'error');
    text($('poll-status'), `Reconnect pending · ${error.message}`);
    state.reconnectMs = Math.min(MAX_RECONNECT_MS, Math.round(state.reconnectMs * 1.6));
  }
  schedulePoll(immediate ? POLL_MS : state.reconnectMs);
}

function schedulePoll(delay = state.reconnectMs) {
  clearTimeout(state.pollTimer);
  state.pollTimer = setTimeout(() => pollProgress(), delay);
}

function bindEvents() {
  let syncingPanes = false;
  const syncPane = (source, target) => {
    if (syncingPanes) return;
    syncingPanes = true;
    const xRange = Math.max(1, source.scrollWidth - source.clientWidth);
    const yRange = Math.max(1, source.scrollHeight - source.clientHeight);
    target.scrollLeft = (source.scrollLeft / xRange) * Math.max(0, target.scrollWidth - target.clientWidth);
    target.scrollTop = (source.scrollTop / yRange) * Math.max(0, target.scrollHeight - target.clientHeight);
    requestAnimationFrame(() => { syncingPanes = false; });
  };
  $('source-preview').addEventListener('scroll', () => syncPane($('source-preview'), $('proof-preview')), { passive: true });
  $('proof-preview').addEventListener('scroll', () => syncPane($('proof-preview'), $('source-preview')), { passive: true });
  $('dismiss-error').addEventListener('click', clearError);
  $('refresh-runs').addEventListener('click', () => loadApp({ select: false, refreshModels: true }).catch((error) => showError(error.message)));
  $('pdf-input').addEventListener('change', (event) => importPdf(event.target.files[0]));
  const drop = $('drop-zone');
  ['dragenter', 'dragover'].forEach((type) => drop.addEventListener(type, (event) => { event.preventDefault(); drop.dataset.dragging = 'true'; }));
  ['dragleave', 'drop'].forEach((type) => drop.addEventListener(type, (event) => { event.preventDefault(); drop.dataset.dragging = 'false'; }));
  drop.addEventListener('drop', (event) => importPdf(event.dataTransfer.files[0]));
  drop.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); $('pdf-input').click(); }
  });
  $('previous-page').addEventListener('click', () => selectAdjacentPage(-1));
  $('next-page').addEventListener('click', () => selectAdjacentPage(1));
  $('save-request').addEventListener('click', saveRequest);
  $('start-run').addEventListener('click', () => runAction('start'));
  $('stop-run').addEventListener('click', () => runAction('stop'));
  $('resume-run').addEventListener('click', () => runAction('resume'));
  $('retry-run').addEventListener('click', () => runAction('retry'));
  $('final-retry').addEventListener('click', retryFinalDecision);
  $('looks-good').addEventListener('click', () => approveCurrentRun());
  $('build-draft').addEventListener('click', buildReviewDraft);
  $('terminology-link').addEventListener('click', (event) => { event.preventDefault(); enterReview('Terminology review'); });
  $('review-link').addEventListener('click', (event) => { event.preventDefault(); enterReview('Review'); });
  $('apply-json').addEventListener('click', applyJson);
  $('refresh-review').addEventListener('click', refreshWorkbench);
  $('start-repair').addEventListener('click', startRepairReview);
  ['queue-page-filter', 'queue-priority-filter', 'queue-category-filter', 'queue-status-filter', 'queue-role-filter'].forEach((id) => $(id).addEventListener('change', applyFindingFilters));
  $('translation-decision-form').addEventListener('submit', (event) => { event.preventDefault(); saveTranslationDecision(event.currentTarget); });
  $('layout-decision-form').addEventListener('submit', (event) => { event.preventDefault(); saveLayoutDecision(event.currentTarget); });
  $('fresh-preview').addEventListener('click', rerunFreshPreview);
  $('approve-proposal').addEventListener('click', () => decideProposal('approve'));
  $('approve-piece').addEventListener('click', () => decideProposal('approve', 'independent_piece'));
  $('reject-proposal').addEventListener('click', () => decideProposal('reject'));
  $('escalate-proposal').addEventListener('click', () => decideProposal('escalate'));
  $('acceptance-form').addEventListener('submit', (event) => { event.preventDefault(); approveCurrentRun(event.currentTarget); });
  $('accepted-export-form').addEventListener('submit', (event) => { event.preventDefault(); exportAcceptedPdf(event.currentTarget); });
  $('request-form').addEventListener('input', markRequestDirty);
  $('request-form').addEventListener('change', markRequestDirty);
  $('request-form').addEventListener('change', (event) => {
    const path = event.target && event.target.dataset && event.target.dataset.path;
    if (!path || (path !== 'workflow.zdr' && !path.endsWith('_model'))) return;
    saveVisibleStageControls();
    setPath(state.request, path, formValue(event.target, getPath(state.request, path)));
    const stage = ['translation', 'review'].find((candidate) => stageFields[candidate].model.includes(path));
    if (stage && applyProjectModelProfile(stage)) {
      $('limit-stage').value = stage;
    }
    renderModelNotes();
    renderStageControls();
  });
  $('limit-stage').addEventListener('change', () => {
    saveVisibleStageControls();
    renderStageControls($('limit-stage').value);
    markRequestDirty();
  });
  $('reasoning-mode').addEventListener('change', () => {
    show($('reasoning-effort-field'), $('reasoning-mode').value === 'effort');
    show($('reasoning-budget-field'), $('reasoning-mode').value === 'budget');
  });
  $('vision-toggle').addEventListener('change', () => {
    if ($('vision-toggle').checked && !getPath(state.request, 'workflow.vision_corrective')) {
      setPath(state.request, 'workflow.vision_corrective', emptyVisionConfig());
    }
    show($('vision-settings'), $('vision-toggle').checked);
    if ($('vision-toggle').checked) renderGeneratedObject('vision-fields', 'workflow.vision_corrective');
    markRequestDirty();
  });
  document.addEventListener('keydown', (event) => {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target;
    if (target && target.matches('input, textarea, select, button, a, summary')) return;
    if (event.key === 'ArrowLeft') selectAdjacentPage(-1);
    if (event.key === 'ArrowRight') selectAdjacentPage(1);
  });
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && currentRunId()) pollProgress(true);
  });
  window.addEventListener('hashchange', () => {
    const selection = hashSelection();
    if (selection.id && selection.id !== currentRunId()) selectRun(selection.id, { page: selection.page, finding: selection.finding });
    else if (selection.id && selection.finding && selection.finding !== state.selectedFinding) {
      const item = queueItems().find((candidate) => findingKey(candidate) === selection.finding);
      if (item) selectFindingItem(item);
    } else if (selection.id && selection.page !== state.selectedPage) selectPage(selection.page);
  });

}

async function initialize() {
  bindEvents();
  try {
    await loadApp({ refreshModels: true });
    setConnection('Connected', 'complete');
  } catch (error) {
    show($('library-loading'), false);
    setConnection('Reconnecting', 'error');
    showError(error.message);
    schedulePoll();
  }
}

initialize();
