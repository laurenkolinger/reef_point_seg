/* release_panel.js: the Decide + Release panel of VEGA's main window.
 *
 * Drives templates/_release_panel.html against the routes of
 * release_panel.py under /release/api: lists the questionable records of a
 * person's projects and the training sets in a table, one row per record with
 * its allowed decisions as a select, keeps the person's changes until Save
 * decisions sends them, builds releases from ticked sources, makes a freeze
 * from ticked releases and classes, and verifies a freeze. Every refusal the
 * server answers is shown as its own sentence in the section's result line.
 *
 * Initials: "Your initials" starts on the initials the person signed in with
 * (the initials URL parameter the desktop appends, two to four capital
 * letters), else the ones remembered from the last save, and is upper-cased
 * as it is typed. "Projects of" starts on the open project's initials.
 *
 * Exposes window.VegaRelease.onShow(), called by switchStep('release').
 */
(function () {
  'use strict';

  const API = '/release/api';
  const PAGE_SIZE = 50;
  const REMEMBERED_KEY = 'vega_release_initials';
  const INITIALS_RE = /^[A-Z]{2,4}$/;
  // What a code the platform species table does not name reads beside it (questionable_records.UNNAMED).
  const UNNAMED = 'no name in the species table';
  const S = { data: null, edits: new Map(), page: 0, shown: [], releases: [], freezes: [], started: false };
  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------- initials
  /** The initials VICARIUS passed as ?initials=XX, or '' for anything else. */
  function passedInitials() {
    try {
      const raw = new URLSearchParams(window.location.search).getAll('initials');
      const v = String(raw.length === 1 ? raw[0] : '').trim().toUpperCase();
      return INITIALS_RE.test(v) ? v : '';
    } catch (e) { return ''; }
  }

  function remembered() {
    try {
      const v = String(window.localStorage.getItem(REMEMBERED_KEY) || '');
      return INITIALS_RE.test(v) ? v : '';
    } catch (e) { return ''; }
  }

  /** The open project's owner: project.json initials, its creator, or the initials in its id. */
  function projectInitials() {
    const st = (typeof state !== 'undefined' && state) ? state : null;  // orchestrator.js's open project
    if (!st) return '';
    let v = String(st.initials || '').toUpperCase();
    if (!INITIALS_RE.test(v)) {
      const made = (st.access_log || []).find((e) => e && e.action === 'create');
      v = String((made && made.initials) || '').toUpperCase();
    }
    if (!INITIALS_RE.test(v)) {
      const m = String(st.id || '').match(/(?:^|[_-])([A-Z]{2,4})(?:[_-]|$)/);
      v = m ? m[1] : '';
    }
    return INITIALS_RE.test(v) ? v : '';
  }

  /** Upper-case an initials field as it is typed, keeping letters only. */
  function upperAsTyped(el) {
    el.addEventListener('input', () => {
      const at = el.selectionStart;
      const v = el.value.toUpperCase().replace(/[^A-Z]/g, '').slice(0, 4);
      if (v !== el.value) { el.value = v; try { el.setSelectionRange(at, at); } catch (e) { /* no caret */ } }
    });
  }

  function seedInitials() {
    const by = $('rel-by'), owner = $('rel-owner');
    if (!by.value) by.value = passedInitials() || remembered();
    if (!owner.value) owner.value = projectInitials() || by.value;
  }

  // ---------------------------------------------------------------- requests
  async function call(path, opts) {
    let r;
    try {
      r = await fetch(API + path, Object.assign({ headers: { 'Accept': 'application/json' } }, opts || {}));
    } catch (e) {
      return { ok: false, data: { error: 'VEGA did not answer: ' + e.message + '.' } };
    }
    let data = {};
    try { data = await r.json(); } catch (e) { data = { error: 'VEGA answered ' + r.status + ' without a reason.' }; }
    return { ok: r.ok, status: r.status, data: data };
  }

  function post(path, body) {
    return call(path, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
                        body: JSON.stringify(body) });
  }

  /**
   * Show a result: a chip (Refused, Problems, Working or Done) and its line, given as text or
   * as a list of text and elements (a code with its name).
   */
  function result(id, content, kind) {
    const el = $(id);
    el.textContent = '';
    el.classList.toggle('result-error', kind === 'error' || kind === 'problems');
    el.classList.toggle('result-warn', kind === 'warn');
    if (!content || (Array.isArray(content) && !content.length)) return;
    const mark = document.createElement('span');
    mark.className = 'ok';
    mark.textContent = kind === 'error' ? 'Refused'
      : (kind === 'problems' ? 'Problems' : (kind === 'busy' ? 'Working' : 'Done'));
    const line = document.createElement('span');
    line.append(...(Array.isArray(content) ? content : [content]));
    el.append(mark, line);
  }

  function busy(btn, on) {
    btn.disabled = on;
    btn.classList.toggle('is-busy', on);
  }

  const n = (x) => Number(x || 0).toLocaleString('en-US');
  const plural = (k, one, many) => n(k) + ' ' + (k === 1 ? one : (many || one + 's'));

  // ---------------------------------------------------------------- the table
  function named(code, name) {
    const span = document.createElement('span');
    span.className = 'rel-named';
    if (name) {
      const i = document.createElement('i');
      i.textContent = name;
      span.append(i);
    }
    const chip = document.createElement('span');
    chip.className = 'rel-chip';
    chip.textContent = code;
    span.append(chip);
    if (!name) {
      const gap = document.createElement('span');
      gap.className = 'rel-unnamed';
      gap.textContent = UNNAMED;
      span.append(gap);
    }
    return span;
  }

  /** 'Porites astreoides (PA)', or 'GORG (no name in the species table)', for a select option. */
  function optionText(code, name) {
    return name ? name + ' (' + code + ')' : code + ' (' + UNNAMED + ')';
  }

  function current(rec) {
    return S.edits.get(rec.key) || { decision: rec.decision, relabel_to: rec.relabel_to, note: rec.note };
  }

  function edit(rec, patch) {
    const now = Object.assign({}, current(rec), patch);
    const same = now.decision === rec.decision && now.relabel_to === rec.relabel_to && now.note === rec.note;
    if (same) S.edits.delete(rec.key); else S.edits.set(rec.key, now);
    unsavedLine();
  }

  function unsavedLine() {
    $('rel-unsaved').textContent = S.edits.size ? plural(S.edits.size, 'unsaved change') : '';
  }

  function decisionCell(rec) {
    const td = document.createElement('td');
    td.className = 'rel-decision-col';
    const kind = S.data.kinds[rec.kind];
    const now = current(rec);
    const sel = document.createElement('select');
    sel.className = 'rel-decision';
    sel.setAttribute('aria-label', 'Decision for ' + (rec.image || rec.scope));
    sel.title = 'Pick what VEGA does with this record when a release is built. ' +
                'VEGA proposes ' + wordsOf(kind, rec.proposed) + '.';
    sel.append(new Option('Undecided', ''));
    kind.choices.forEach((c) => sel.append(new Option(c.words, c.value)));
    sel.value = now.decision || '';
    td.append(sel);
    let target = null;
    if (kind.choices.some((c) => c.value === 'relabel')) {
      target = document.createElement('select');
      target.className = 'rel-target';
      target.setAttribute('aria-label', 'Label to relabel as');
      target.title = 'Pick the label these outlines train as.';
      target.append(new Option('Pick a label', ''));
      (S.data.labels[rec.scope] || []).forEach((l) => target.append(new Option(optionText(l.code, l.name), l.code)));
      target.value = now.relabel_to || '';
      target.hidden = sel.value !== 'relabel';
      target.addEventListener('change', () => edit(rec, { relabel_to: target.value }));
      td.append(target);
    }
    sel.addEventListener('change', () => {
      if (target) target.hidden = sel.value !== 'relabel';
      edit(rec, { decision: sel.value, relabel_to: sel.value === 'relabel' && target ? target.value : '' });
      td.parentElement.classList.toggle('is-undecided', !sel.value);
    });
    td.append(noteInput(rec));
    if (rec.decided_by && !S.edits.has(rec.key)) {
      const who = document.createElement('div');
      who.className = 'rel-signed';
      who.textContent = rec.decided_by + ', ' + rec.decided_at;
      td.append(who);
    }
    return td;
  }

  function wordsOf(kind, value) {
    const c = kind.choices.find((x) => x.value === value);
    return c ? c.words : value;
  }

  /** The note typed beside a decision; it sits in the decision cell, under the choice. */
  function noteInput(rec) {
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'rel-note';
    input.maxLength = 500;
    input.value = current(rec).note || '';
    input.setAttribute('aria-label', 'Note for ' + (rec.image || rec.scope));
    input.title = 'Type why, in a few words. VEGA keeps the note beside the decision in the saved file.';
    input.placeholder = 'Note';
    input.addEventListener('change', () => edit(rec, { note: input.value.trim() }));
    return input;
  }

  /** An image name that may wrap after each underscore, so its site and transect are never cut. */
  function breakable(name) {
    const frag = document.createDocumentFragment();
    const parts = name.split('_');
    parts.forEach((part, i) => {
      const last = i === parts.length - 1;
      frag.append(last ? part : part + '_');
      if (!last) frag.append(document.createElement('wbr'));
    });
    return frag;
  }

  function textCell(text, cls, tip) {
    const td = document.createElement('td');
    const div = document.createElement('div');
    div.className = cls;
    div.textContent = text;
    if (tip) div.title = tip;
    td.append(div);
    return td;
  }

  function row(rec) {
    const tr = document.createElement('tr');
    tr.classList.toggle('is-undecided', !current(rec).decision);
    const where = textCell(rec.scope, 'rel-scope', rec.scope);
    const image = document.createElement('div');
    image.className = 'rel-image';
    if (rec.image) image.append(breakable(rec.image));
    else image.textContent = 'whole source';
    where.append(image);
    tr.append(where);
    tr.append(textCell(S.data.kinds[rec.kind].words, 'rel-kind'));
    const label = document.createElement('td');
    if (rec.label) label.append(named(rec.label, rec.label_name));
    tr.append(label);
    tr.append(textCell(rec.evidence + (rec.model_hint ? ' Model: ' + rec.model_hint + '.' : ''), 'rel-clamp',
                       rec.evidence));
    const prop = document.createElement('td');
    const word = document.createElement('div');
    word.className = 'rel-proposal';
    word.textContent = wordsOf(S.data.kinds[rec.kind], rec.proposed);
    const why = document.createElement('div');
    why.className = 'rel-clamp rel-why';
    why.textContent = rec.reason;
    why.title = rec.reason;
    prop.append(word, why);
    tr.append(prop, decisionCell(rec));
    return tr;
  }

  function matches(rec) {
    const scope = $('rel-f-scope').value, kind = $('rel-f-kind').value, st = $('rel-f-state').value;
    const decided = !!current(rec).decision;
    return (!scope || rec.scope === scope) && (!kind || rec.kind === kind)
      && (!st || (st === 'decided' ? decided : !decided));
  }

  function render() {
    if (!S.data) return;
    S.shown = S.data.records.filter(matches);
    const pages = Math.max(1, Math.ceil(S.shown.length / PAGE_SIZE));
    S.page = Math.min(S.page, pages - 1);
    const body = $('rel-tbody');
    body.textContent = '';
    const start = S.page * PAGE_SIZE;
    S.shown.slice(start, start + PAGE_SIZE).forEach((rec) => body.append(row(rec)));
    $('rel-page').textContent = S.shown.length
      ? 'Records ' + n(start + 1) + ' to ' + n(Math.min(start + PAGE_SIZE, S.shown.length)) + ' of ' + n(S.shown.length)
      : 'No record matches.';
    $('rel-prev-btn').disabled = S.page === 0;
    $('rel-next-btn').disabled = S.page >= pages - 1;
  }

  function fillFilters() {
    const scope = $('rel-f-scope'), kind = $('rel-f-kind');
    const keepScope = scope.value, keepKind = kind.value;
    scope.textContent = '';
    scope.append(new Option('Every source', ''));
    S.data.sources.forEach((s) => scope.append(new Option(s.scope + ' (' + n(s.records) + ')', s.scope)));
    const counts = {};
    S.data.records.forEach((r) => { counts[r.kind] = (counts[r.kind] || 0) + 1; });
    kind.textContent = '';
    kind.append(new Option('Every kind', ''));
    Object.keys(S.data.kinds).filter((k) => counts[k])
      .forEach((k) => kind.append(new Option(S.data.kinds[k].words + ' (' + n(counts[k]) + ')', k)));
    scope.value = keepScope; if (scope.value !== keepScope) scope.value = '';
    kind.value = keepKind; if (kind.value !== keepKind) kind.value = '';
  }

  function fillSources() {
    const box = $('rel-sources');
    box.textContent = '';
    if (!S.data || !S.data.sources.length) { box.append(hint('Not started.')); return; }
    S.data.sources.forEach((s) => {
      const label = document.createElement('label');
      label.className = 'opt';
      const tick = document.createElement('input');
      tick.type = 'checkbox';
      tick.value = s.scope;
      tick.checked = s.records > 0 && s.decided === s.records;
      const name = document.createElement('span');
      name.textContent = s.scope;
      const count = document.createElement('span');
      count.className = 'count';
      count.textContent = n(s.decided) + ' of ' + plural(s.records, 'record') + ' decided';
      label.append(tick, name, count);
      box.append(label);
    });
  }

  function hint(text) {
    const s = document.createElement('span');
    s.className = 'hint';
    s.textContent = text;
    return s;
  }

  // ---------------------------------------------------------------- list and save
  async function list(quiet) {
    const owner = $('rel-owner').value.trim();
    const btn = $('rel-list-btn');
    busy(btn, true);
    if (!quiet) result('rel-list-result', 'Listing the records of ' + (owner || 'nobody') + "'s projects.", 'busy');
    const r = await call('/records?owner=' + encodeURIComponent(owner));
    busy(btn, false);
    if (!r.ok) { result('rel-list-result', r.data.error, 'error'); return false; }
    S.data = r.data;
    S.edits.clear();
    unsavedLine();
    $('rel-board').hidden = false;
    fillFilters();
    fillSources();
    render();
    const d = r.data;
    let text = 'Listed ' + plural(d.records.length, 'record') + ' of ' + d.owner + "'s projects and the training sets: "
      + n(d.decided) + ' decided, ' + n(d.undecided) + ' undecided.';
    text += d.carried_from ? ' Decisions carried from ' + d.carried_from + '.' : ' No decisions saved yet.';
    if (d.carry_problem) text += ' ' + d.carry_problem;
    result('rel-list-result', text, d.carry_problem ? 'warn' : 'ok');
    $('release-status-text').textContent = n(d.undecided) + ' undecided';
    return true;
  }

  async function save() {
    const by = $('rel-by').value.trim();
    if (!S.data) { result('rel-save-result', 'List questionable records first, so there is something to save.', 'error'); return; }
    const btn = $('rel-save-btn');
    busy(btn, true);
    result('rel-save-result', 'Saving the decisions.', 'busy');
    const decisions = Array.from(S.edits.entries()).map(([key, e]) => (
      { key: key, decision: e.decision || '', relabel_to: e.relabel_to || '', note: e.note || '' }));
    const r = await post('/decisions', { owner: S.data.owner, by: by, decisions: decisions });
    busy(btn, false);
    if (!r.ok) { result('rel-save-result', r.data.error, 'error'); return; }
    try { window.localStorage.setItem(REMEMBERED_KEY, by); } catch (e) { /* storage off */ }
    const d = r.data;
    let text = d.unchanged ? d.message
      : 'Saved ' + d.file + ': ' + plural(d.signed, 'decision') + ' signed ' + d.by + '; '
        + n(d.decided) + ' records decided, ' + n(d.undecided) + ' undecided.';
    if (d.stale) text += ' ' + d.stale_text;
    await list(true);
    result('rel-save-result', text, d.stale ? 'warn' : 'ok');
  }

  function takeProposals() {
    if (!S.data) return;
    let k = 0;
    S.shown.forEach((rec) => {
      if (current(rec).decision) return;
      if (rec.proposed === 'relabel') return;  // a relabel needs a label a person picks
      edit(rec, { decision: rec.proposed, relabel_to: '' });
      k += 1;
    });
    render();
    result('rel-save-result', plural(k, 'shown record') + ' set to the proposed decision; Save decisions keeps them.', 'ok');
  }

  // ---------------------------------------------------------------- releases and freezes
  async function loadReleases() {
    const r = await call('/releases');
    if (!r.ok) { result('rel-freeze-result', r.data.error, 'error'); return; }
    S.releases = r.data.releases;
    S.freezes = r.data.freezes;
    const box = $('rel-releases');
    const ticked = new Set(Array.from(box.querySelectorAll('input:checked')).map((i) => i.value));
    box.textContent = '';
    if (!S.releases.length) box.append(hint('Not started.'));
    S.releases.forEach((rel) => {
      const label = document.createElement('label');
      label.className = 'opt';
      const tick = document.createElement('input');
      tick.type = 'checkbox';
      tick.value = rel.name;
      tick.checked = ticked.has(rel.name);
      tick.addEventListener('change', fillClasses);
      const name = document.createElement('span');
      name.textContent = rel.name;
      const count = document.createElement('span');
      count.className = 'count';
      count.textContent = plural(rel.images, 'image') + ', ' + n(rel.excluded) + ' excluded, built ' + rel.published_at.slice(0, 16).replace('T', ' ');
      label.append(tick, name, count);
      box.append(label);
    });
    fillClasses();
    const sup = $('rel-supersedes'), ver = $('rel-verify-freeze');
    const keepSup = sup.value, keepVer = ver.value;
    sup.textContent = '';
    sup.append(new Option('Nothing', ''));
    ver.textContent = '';
    if (!S.freezes.length) ver.append(new Option('Not started.', ''));
    S.freezes.forEach((f) => {
      const text = f.version + ' (' + plural(f.images, 'image') + ', ' + f.frozen_by + ')';
      sup.append(new Option(text, f.name));
      ver.append(new Option(text, f.name));
    });
    sup.value = keepSup; if (sup.value !== keepSup) sup.value = '';
    if (keepVer) ver.value = keepVer;
  }

  function fillClasses() {
    const box = $('rel-classes');
    const ticked = new Set(Array.from(box.querySelectorAll('input:checked')).map((i) => i.value));
    const chosen = Array.from($('rel-releases').querySelectorAll('input:checked')).map((i) => i.value);
    const seen = new Map();
    S.releases.filter((r) => chosen.includes(r.name))
      .forEach((r) => r.classes.forEach((c) => { if (!seen.has(c.code)) seen.set(c.code, c.name); }));
    box.textContent = '';
    if (!seen.size) { box.append(hint(chosen.length ? 'The ticked releases name no class.' : 'Tick a release first.')); return; }
    seen.forEach((name, code) => {
      const label = document.createElement('label');
      label.className = 'opt';
      const tick = document.createElement('input');
      tick.type = 'checkbox';
      tick.value = code;
      tick.checked = ticked.size ? ticked.has(code) : true;
      label.append(tick, named(code, name));
      box.append(label);
    });
  }

  async function build() {
    const owner = S.data ? S.data.owner : $('rel-owner').value.trim();
    const scopes = Array.from($('rel-sources').querySelectorAll('input:checked')).map((i) => i.value);
    const btn = $('rel-build-btn');
    busy(btn, true);
    result('rel-build-result', 'Building ' + plural(scopes.length, 'release') + '.', 'busy');
    const r = await post('/build', { owner: owner, scopes: scopes });
    busy(btn, false);
    if (!r.ok) { result('rel-build-result', r.data.error, 'error'); return; }
    const parts = r.data.built.map((b) => b.release + ' (' + plural(b.images, 'image') + ', ' + n(b.excluded)
                                          + ' excluded, ' + plural(b.negatives, 'negative') + ')');
    let text = 'Built ' + parts.join('; ') + ' from ' + r.data.file + '.';
    if (r.data.refused.length) text += ' Refused: ' + r.data.refused.map((x) => x.scope + ': ' + x.error).join(' ');
    result('rel-build-result', text, r.data.refused.length ? 'warn' : 'ok');
    await loadReleases();
  }

  /**
   * Make the freeze from the ticked releases and classes. A trial is made in a throwaway
   * folder and removed, using no version name; a real freeze is sent only after the person
   * confirms its version, because a version name is used once.
   */
  async function freeze(trial) {
    const body = {
      releases: Array.from($('rel-releases').querySelectorAll('input:checked')).map((i) => i.value),
      classes: Array.from($('rel-classes').querySelectorAll('input:checked')).map((i) => i.value),
      version: $('rel-version').value.trim(), by: $('rel-by').value.trim(),
      supersedes: $('rel-supersedes').value, split_manifest: $('rel-manifest').value.trim(),
    };
    const version = body.version;
    if (!trial && version && !window.confirm('Make the thesis freeze ' + version + '? The version name ' + version
        + ' is then used for good, and the freeze file cannot be changed.')) return;
    Object.assign(body, trial ? { trial: true } : { confirmed: version });
    const btn = $(trial ? 'rel-trial-btn' : 'rel-freeze-btn');
    busy(btn, true);
    result('rel-freeze-result', trial ? 'Trying the freeze.' : 'Making the freeze.', 'busy');
    const r = await post('/freeze', body);
    busy(btn, false);
    if (!r.ok) { result('rel-freeze-result', r.data.error, 'error'); return; }
    const d = r.data;
    const names = new Map();
    S.releases.filter((x) => body.releases.includes(x.name))
      .forEach((x) => x.classes.forEach((c) => { if (c.name) names.set(c.code, c.name); }));
    const splits = Object.entries(d.splits).map(([k, v]) => k + ' ' + n(v)).join(', ');
    const counts = [plural(d.images, 'image') + ' (' + splits + '), ' + plural(d.exclusions, 'exclusion')];
    Object.entries(d.not_asked || {}).forEach(([k, v], i) => {
      counts.push(i ? ', ' : '; ', n(v) + ' never asked about ', named(k, names.get(k)));
    });
    counts.push('. Site table release ' + d.site_table + '. ' + d.holdout);
    if (d.trial) {
      result('rel-freeze-result', ['Tried ' + version + ', nothing kept and no name used: ', ...counts], 'ok');
      return;
    }
    result('rel-freeze-result', ['Froze ' + d.file + ': ', ...counts, ' Freeze hash ' + d.freeze_sha256 + '.'], 'ok');
    await loadReleases();
    $('rel-verify-freeze').value = d.file;
  }

  async function verify() {
    const name = $('rel-verify-freeze').value;
    const btn = $('rel-verify-btn');
    busy(btn, true);
    result('rel-verify-result', 'Verifying ' + (name || 'the freeze') + '.', 'busy');
    const r = await call('/verify?freeze=' + encodeURIComponent(name) + '&expect=' + encodeURIComponent($('rel-expect').value.trim()));
    busy(btn, false);
    if (!r.ok) { result('rel-verify-result', r.data.error, 'error'); return; }
    const d = r.data;
    if (d.ok) {
      result('rel-verify-result', name + ' holds: ' + plural(d.images, 'image') + ' in ' + plural(d.releases, 'release')
        + ', every picture and label file unchanged.', 'ok');
    } else {
      result('rel-verify-result', plural(d.problems.length, 'problem') + ' in ' + name + ': '
        + d.problems.slice(0, 3).join(' ') + (d.problems.length > 3 ? ' And ' + n(d.problems.length - 3) + ' more.' : ''), 'problems');
    }
  }

  // ---------------------------------------------------------------- wiring
  function start() {
    if (S.started) return;
    S.started = true;
    upperAsTyped($('rel-owner'));
    upperAsTyped($('rel-by'));
    $('rel-list-btn').addEventListener('click', () => list(false));
    $('rel-save-btn').addEventListener('click', save);
    $('rel-take-btn').addEventListener('click', takeProposals);
    $('rel-build-btn').addEventListener('click', build);
    $('rel-trial-btn').addEventListener('click', () => freeze(true));
    $('rel-freeze-btn').addEventListener('click', () => freeze(false));
    $('rel-verify-btn').addEventListener('click', verify);
    ['rel-f-scope', 'rel-f-kind', 'rel-f-state'].forEach((id) => $(id).addEventListener('change', () => { S.page = 0; render(); }));
    $('rel-prev-btn').addEventListener('click', () => { S.page -= 1; render(); });
    $('rel-next-btn').addEventListener('click', () => { S.page += 1; render(); });
  }

  /** Called when the panel opens: seed the initials, list once, read the releases. */
  function onShow() {
    if (!$('rel-root')) return;
    start();
    seedInitials();
    if (!S.data && INITIALS_RE.test($('rel-owner').value)) list(false);
    loadReleases();
  }

  window.VegaRelease = { onShow: onShow };
})();
