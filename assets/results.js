'use strict';
const missionNames = {m1: 'Mission 1 · Data efficiency', m2: 'Mission 2 · Fine-tuning efficiency', m3: 'Mission 3 · Retention'};
let results, mission = 'm1';
const byId = id => document.getElementById(id);
function cell(tag, text, className) {
  const el = document.createElement(tag); el.textContent = text;
  if (className) el.className = className;
  if (tag === 'th') el.scope = 'row';
  return el;
}
function renderStaff() {
  const order = byId('rank-order').value;
  const other = Object.fromEntries(results.staff[order === 'original' ? 'rerun' : 'original'][mission].map(r => [r.name, r]));
  byId('staff-caption').textContent = missionNames[mission] + ' · Staff benchmark';
  byId('staff-rows').replaceChildren(...results.staff[order][mission].map(row => {
    const pair = other[row.name];
    const original = order === 'original' ? row : pair, rerun = order === 'rerun' ? row : pair;
    const tr = document.createElement('tr');
    if (row.role !== 'Student') tr.className = 'reference';
    const name = cell('th', row.name);
    tr.append(name, cell('td', '#' + original.rank, 'rank'), cell('td', (original.score + 1e-9).toFixed(2), 'score'), cell('td', '#' + rerun.rank, 'rank'), cell('td', (rerun.score + 1e-9).toFixed(2), 'score'));
    return tr;
  }));
}
function renderPeer() {
  const benchmark = byId('peer-benchmark').value;
  const rows = results.peer[mission][benchmark];
  const meta = results.peerMetadata[benchmark];
  const versionToSort = byId('peer-order').value;
  byId('peer-writeup').href = meta.writeup;
  const pairs = new Map();
  for (const row of rows) {
    if (!pairs.has(row.name)) pairs.set(row.name, {});
    pairs.get(row.name)[row.version] = row;
  }
  byId('peer-caption').textContent = 'Benchmark by ' + benchmark;
  const score = pair => {
    const raw = pair[versionToSort]?.score;
    return raw == null || raw === '' ? null : Number(raw);
  };
  const sorted = Array.from(pairs).sort(([nameA, a], [nameB, b]) => {
    const sa = score(a), sb = score(b);
    if (sa == null && sb != null) return 1;
    if (sb == null && sa != null) return -1;
    return (sa != null && sb != null ? (meta.direction === 'higher' ? sb - sa : sa - sb) : 0) || nameA.localeCompare(nameB);
  });
  byId('peer-rows').replaceChildren(...sorted.map(([name, pair]) => {
    const tr = document.createElement('tr'); tr.append(cell('th', name));
    for (const version of ['Submitted', 'Rerun']) {
      const row = pair[version], td = cell('td', '', 'score');
      if (row?.score != null && row.score !== '') td.textContent = row.score;
      else td.append(cell('span', row?.status || 'Not listed', 'pending'));
      tr.append(td);
    }
    return tr;
  }));
}
function renderMission() {
  byId('staff-description').textContent = mission === 'm3'
    ? 'The score combines instruction following with story quality before instruction tuning and how well that quality is preserved afterward. Retention is measured by comparing storytelling performance before and after instruction tuning.'
    : 'The score measures how well generated stories follow instructions about required words, exact sentences, summaries, and story features. Results are averaged across these four categories, with equal weight given to each.';
  byId('kiara-explanation').hidden = mission !== 'm1';
  byId('tiger-explanation').hidden = mission !== 'm2';
  byId('anthony-explanation').hidden = mission !== 'm3';
  document.querySelectorAll('[data-mission]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mission === mission)));
  byId('peer-benchmark').replaceChildren(...Object.keys(results.peer[mission]).map(name => {
    const option = document.createElement('option'); option.value = name; option.textContent = name; return option;
  }));
  renderStaff(); renderPeer();
}
fetch('assets/results-data.json', {cache: 'no-store'}).then(r => {
  if (!r.ok) throw new Error('Results could not be loaded'); return r.json();
}).then(data => {
  results = data; renderMission();
  byId('load-status').hidden = true; byId('results-content').hidden = false;
  document.querySelectorAll('[data-mission]').forEach(b => b.addEventListener('click', () => {mission = b.dataset.mission; renderMission();}));
  byId('rank-order').addEventListener('change', renderStaff);
  byId('peer-benchmark').addEventListener('change', renderPeer);
  byId('peer-order').addEventListener('change', renderPeer);
}).catch(error => { console.error('Results page failed to initialize:', error); byId('load-status').textContent = 'Results could not be loaded. Please refresh the page.'; });
