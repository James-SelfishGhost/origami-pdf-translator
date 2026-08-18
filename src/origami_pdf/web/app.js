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
  };
}

function persistSelection() {
  const id = currentRunId();
  if (!id) return;
  const values = new URLSearchParams({ run: id, page: String(state.selectedPage) });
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
  const wanted = hashSelection().id;
  const first = state.runs.find((run) => runId(run) === wanted) || state.runs[0];
  if (first) await selectRun(runId(first), { page: wanted ? hashSelection().page : 0 });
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

async function selectRun(id, { page = 0 } = {}) {
  if (!id) return;
  const token = ++state.loadingRun;
  clearTimeout(state.pollTimer);
  state.requestDirty = false;
  state.selectedPage = page;
  show($('no-run'), false);
  show($('run-workspace'), true);
  $('settings-disabled').disabled = true;
  text($('save-state'), 'Reading request…');
  setConnection('Connecting', 'loading');
  try {
    const [payload, draftPayload] = await Promise.all([
      api(runApi(id)),
      api(runApi(id, '/review-draft')).catch(() => ({ review_draft: null })),
    ]);
    if (token !== state.loadingRun) return;
    state.run = payload.run;
    state.request = payload.request;
    state.progress = payload.progress;
    state.reviewDraft = draftPayload.review_draft || null;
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
  if (['starting', 'running', 'stopping'].includes(jobState)) return jobState;
  const blockedKind = progress.blocked && (progress.blocked.kind || progress.blocked.reason);
  if (blockedKind) return String(blockedKind);
  const finish = asArray(progress.document).find((entry) => entry && entry.name === 'finish');
  if (finish && finish.state === 'complete' && finish.artifact) return 'accepted';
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

  const active = ['starting', 'running', 'stopping'].includes(status);
  const resumable = ['stopped', 'blocked_credentials', 'blocked_route', 'blocked_glossary'].includes(status);
  const retryable = status === 'failed' || Boolean(progress.retry_eligible || progress.eligible_failure_count > 0 || asArray(progress.retry_eligible_entries).length);
  show($('start-run'), !active && !resumable && !['complete', 'accepted', 'needs_review', 'draft', 'review_draft'].includes(status));
  show($('stop-run'), active);
  text($('stop-run'), status === 'stopping' ? 'Stop requested' : 'Stop after current work');
  $('stop-run').disabled = status === 'stopping' || state.actionBusy;
  show($('resume-run'), resumable);
  show($('retry-run'), retryable);
  $('save-request').disabled = state.actionBusy || active;
  ['start-run', 'resume-run', 'retry-run'].forEach((id) => { $(id).disabled = state.actionBusy; });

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
  show($('review-link'), Boolean(review) && ['needs_review', 'draft', 'review_draft', 'complete', 'accepted'].includes(status));

  const finish = asArray(progress.document).find((entry) => entry && entry.name === 'finish');
  const accepted = progress.accepted_artifact || progress.accepted_pdf || progress.final_pdf || progress.download || run.accepted_artifact || run.accepted_pdf || run.final_pdf || progress.artifacts && (progress.artifacts.accepted_pdf || progress.artifacts.accepted || progress.artifacts.final_pdf) || finish && finish.artifact;
  const acceptedUrl = artifactUrl(accepted);
  $('download-link').href = acceptedUrl || '#';
  show($('download-link'), Boolean(acceptedUrl) && finish && finish.state === 'complete');

  const draft = state.reviewDraft || progress.review_draft || {};
  const draftArtifact = draft.existing_draft_pdf || draft.artifact || draft.pdf;
  const draftUrl = artifactUrl(draftArtifact);
  $('draft-download-link').href = draftUrl || '#';
  show($('draft-download-link'), Boolean(draftUrl));
  show($('build-draft'), Boolean(draft.available) && !draftUrl);
  $('build-draft').disabled = state.actionBusy;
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

function renderContactSheet() {
  const pages = getPages();
  const count = getPageCount();
  const list = $('contact-sheet');
  list.replaceChildren();
  show($('contact-loading'), false);
  show($('contact-empty'), !pages.length && !count);
  const byIndex = new Map(pages.map((page, index) => [pageIndex(page, index), page]));
  const runLabels = new Map(asArray(state.run && state.run.pages).map((page, index) => [pageIndex(page, index), page.label]));
  const requested = requestedSet();
  const prerequisites = prerequisiteSet();
  const total = count || pages.length;
  for (let index = 0; index < total; index += 1) {
    const page = byIndex.get(index) || { page_index: index, state: 'pending' };
    const label = page.label || runLabels.get(index) || (requested && !requested.has(index) && !prerequisites.has(index) ? 'unselected' : 'requested');
    const stateName = label === 'unselected' ? 'unselected' : pageState(page);
    const prerequisite = label === 'prerequisite' || prerequisites.has(index) && (!requested || !requested.has(index));
    const item = document.createElement('li');
    const button = document.createElement('button');
    const thumb = document.createElement('span');
    const meta = document.createElement('span');
    const number = document.createElement('strong');
    const status = document.createElement('span');
    button.type = 'button';
    button.className = 'contact-button';
    button.dataset.state = stateName;
    button.dataset.prerequisite = String(prerequisite);
    if (index === state.selectedPage) button.setAttribute('aria-current', 'page');
    thumb.className = 'contact-thumb';
    text(thumb, 'Loading source');
    const image = makePreviewImage(previewUrl(index, 'thumb'), `Source page ${index + 1}`, () => text(thumb, 'Preview pending'));
    image.loading = 'lazy';
    thumb.replaceChildren(image);
    meta.className = 'contact-meta';
    text(number, `Page ${index + 1}`);
    text(status, prerequisite ? `Prerequisite · ${statusText(stateName)}` : statusText(stateName));
    meta.append(number, status);
    button.append(thumb, meta);
    button.addEventListener('click', () => selectPage(index));
    item.append(button);
    list.append(item);
  }
  const requestedCount = requested ? requested.size : total;
  text($('page-selection-note'), requested ? `${requestedCount} requested · ${prerequisites.size} prerequisites` : `${total} pages requested`);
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
  const total = getPageCount();
  const page = findPage(state.selectedPage) || { page_index: state.selectedPage, state: 'pending' };
  const index = state.selectedPage;
  text($('page-position'), total ? `Source page ${index + 1} of ${total}` : 'No page selected');
  const status = pageState(page);
  text($('selected-page-state'), statusText(status));
  $('selected-page-state').dataset.state = status;
  $('previous-page').disabled = index <= 0;
  $('next-page').disabled = !total || index >= total - 1;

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
  const outputArtifact = typeof page.output_artifact === 'string' && /\.(?:pdf|png|jpe?g|webp)$/i.test(page.output_artifact) ? page.output_artifact : null;
  const proof = page.best_available_english || page.proof || artifacts.best_available_english || artifacts.proof || artifacts.working_overlay || outputArtifact;
  const proofKind = page.proof_kind || page.preview_kind || proof && proof.kind || (proof ? 'working proof' : 'no draft');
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

function selectPage(index) {
  const total = getPageCount();
  if (!Number.isSafeInteger(index) || index < 0 || (total && index >= total)) return;
  state.selectedPage = index;
  persistSelection();
  renderContactSheet();
  renderSelectedPage();
  $('preview-title').focus?.();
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
  $('previous-page').addEventListener('click', () => selectPage(state.selectedPage - 1));
  $('next-page').addEventListener('click', () => selectPage(state.selectedPage + 1));
  $('save-request').addEventListener('click', saveRequest);
  $('start-run').addEventListener('click', () => runAction('start'));
  $('stop-run').addEventListener('click', () => runAction('stop'));
  $('resume-run').addEventListener('click', () => runAction('resume'));
  $('retry-run').addEventListener('click', () => runAction('retry'));
  $('build-draft').addEventListener('click', buildReviewDraft);
  $('terminology-link').addEventListener('click', (event) => { event.preventDefault(); enterReview('Terminology review'); });
  $('review-link').addEventListener('click', (event) => { event.preventDefault(); enterReview('Review'); });
  $('apply-json').addEventListener('click', applyJson);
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
    if (event.key === 'ArrowLeft') selectPage(state.selectedPage - 1);
    if (event.key === 'ArrowRight') selectPage(state.selectedPage + 1);
  });
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && currentRunId()) pollProgress(true);
  });
  window.addEventListener('hashchange', () => {
    const selection = hashSelection();
    if (selection.id && selection.id !== currentRunId()) selectRun(selection.id, { page: selection.page });
    else if (selection.id && selection.page !== state.selectedPage) selectPage(selection.page);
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
