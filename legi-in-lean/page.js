{
const $ = i => document.getElementById(i), root = document.documentElement;
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const plain = s => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
const portal = id => 'https://legislatie.just.ro/Public/DetaliiDocument/' + encodeURIComponent(id);
const saved = window.claude?.hot?.data ?? {};
const S = Object.assign({ l: 'ro', kind: 'wow', q: '', bq: '', bs: 'stale', bp: 0, aq: '', ap: 0 }, saved);
window.claude?.hot?.snapshot?.(() => S);

const t = (ro, en) => S.l === 'ro' ? ro : en, pick = a => a[S.l === 'ro' ? 0 : 1];
const day = d => d.split('-').reverse().join('.');
const num = n => n.toLocaleString(S.l === 'ro' ? 'ro-RO' : 'en-GB', { minimumFractionDigits: n % 1 ? 2 : 0 });

// Range bars ----------------------------------------------------------------------------------------------------
const years = n => {
  const y = Math.floor(n), m = Math.round((n - y) * 12);
  const Y = y ? `${y} ${y === 1 ? t('an', 'year') : t('ani', 'years')}` : '', M = m ? `${m} ${t('luni', 'months')}` : '';
  return [Y, M].filter(Boolean).join(t(' și ', ' '));
};
const amount = (f, a, b) => {
  const u = pick(f.unit);
  if (f.unit[0] !== 'ani') return (a === b ? num(a) : `${num(a)}–${num(b)}`) + (S.l === 'ro' && f.unit[0] === 'lei de om' ? ' lei de om' : ' ' + u);
  if (!b) return t('nicio pedeapsă', 'no punishment');
  return a % 1 ? `${years(a)}–${years(b)}` : `${a}–${years(b)}`;
};
const same = new Set(['P01', 'P05']); // here the longest range is not the point
const bars = f => {
  if (!f.bars) return '';
  const max = Math.max(...f.bars.map(b => b[3])), tops = f.bars.filter(b => b[3] === max);
  return '<div class="bars">' + f.bars.map(b => {
    const [ro, en, lo, hi, nro, nen] = b, from = lo === hi ? 0 : lo;
    const top = tops.length === 1 && tops[0] === b && !same.has(f.id);
    return `<div class="${top ? 'top' : ''}">${esc(t(ro, en))}: <b>${esc(amount(f, lo, hi))}</b>${nro ? ' ' + esc(t(nro, nen)) : ''}<u><s style="left:${from / max * 100}%;width:${(hi - from) / max * 100}%"></s></u></div>`;
  }).join('') + '</div>';
};

// Findings ------------------------------------------------------------------------------------------------------
const kinds = [['wow', 'Cele mai ciudate', 'Strangest'], ['penalty', 'Pedepse pe dos', 'Upside-down penalties'], ['cliff', 'Praguri bruște', 'Sudden cut-offs'],
  ['gap', 'Goluri', 'Gaps'], ['contradiction', 'Contradicții', 'Contradictions'], ['oddity', 'Curiozități', 'Oddities'], ['all', 'Toate', 'All']];
const inKind = (f, k) => k === 'all' || (k === 'wow' ? f.wow : k === 'oddity' ? f.kind === 'oddity' || f.kind === 'circular' : f.kind === k);
const hay = new Map(FINDINGS.map(f => [f.id, plain([f.id, ...f.title, ...f.summary, ...f.example, ...f.provisions.map(p => p.name + ' ' + p.label)].join(' '))]));
const finding = f => `<article class="f" id="${f.id}"><div>
<h3><a href="#${f.id}">${esc(pick(f.title))}</a></h3><p>${esc(pick(f.summary))}</p>
<p class="but"><b>${t('Dar:', 'But:')}</b> ${esc(pick(f.caveat))}</p></div>
<div>${bars(f)}<p class="ex">${esc(pick(f.example))}</p></div>
<details data-id="${f.id}"><summary>${t('Textul legii și demonstrația', 'The text of the law and the proof')}</summary></details></article>`;
const inside = f => `<div class="open"><div>${f.provisions.map(p => `<blockquote lang="ro">„${esc(p.quote)}”<cite><a href="${portal(p.portal)}">${esc(p.name)}</a>, ${esc(p.label)}${t(', forma din ', ', as of ')}${esc(day(p.latest))}</cite></blockquote>`).join('')}
<p class="but"><b>${t('Ipoteze:', 'Assumptions:')}</b> ${esc(pick(f.assumptions))}</p></div>
<div class="code"><button type="button" data-copy="${f.id}">${t('Copiază codul Lean', 'Copy the Lean code')}</button><pre>${esc(f.code)}</pre></div></div>`;
const list = () => {
  $('kinds').innerHTML = kinds.map(([k, ro, en]) => `<button type="button" data-k="${k}" aria-pressed="${k === S.kind}">${t(ro, en)} ${FINDINGS.filter(f => inKind(f, k)).length}</button>`).join('');
  const words = plain(S.q).split(/\s+/).filter(Boolean);
  const rows = FINDINGS.filter(f => (words.length ? true : inKind(f, S.kind)) && words.every(w => hay.get(f.id).includes(w)));
  $('list').innerHTML = rows.map(finding).join('') || `<p class="none">${t('Niciun rezultat pentru această căutare.', 'No finding matches this search.')}</p>`;
};
$('kinds').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { S.kind = b.dataset.k; S.q = $('find').value = ''; list(); } });
$('find').addEventListener('input', e => { S.q = e.target.value; list(); });
$('list').addEventListener('toggle', e => {
  const d = e.target; if (d.open && !d.dataset.full) { d.dataset.full = 1; d.insertAdjacentHTML('beforeend', inside(FINDINGS.find(f => f.id === d.dataset.id))); }
}, true);
$('list').addEventListener('click', async e => {
  const b = e.target.closest('[data-copy]'); if (!b) return;
  try { await navigator.clipboard.writeText(FINDINGS.find(f => f.id === b.dataset.copy).code); b.textContent = t('Copiat', 'Copied'); }
  catch { b.textContent = t('Selectează textul de mai jos', 'Select the text below'); }
});

// Tables --------------------------------------------------------------------------------------------------------
const SIZE = 15;
const table = (el, pager, head, rows, page, cells) => {
  const last = Math.max(0, Math.ceil(rows.length / SIZE) - 1); page = Math.min(page, last);
  const cls = h => h[2] ? ' class="n"' : '';
  $(el).innerHTML = `<thead><tr>${head.map(h => `<th${cls(h)}>${t(h[0], h[1])}</th>`).join('')}</tr></thead><tbody>` +
    rows.slice(page * SIZE, page * SIZE + SIZE).map(r => `<tr>${cells(r).map((c, i) => `<td${cls(head[i])} data-l="${t(head[i][0], head[i][1])}">${c}</td>`).join('')}</tr>`).join('') + '</tbody>';
  $(pager).innerHTML = rows.length ? `<button type="button" data-d="-1"${page ? '' : ' disabled'}>${t('Înapoi', 'Previous')}</button><span>${num(page * SIZE + 1)}–${num(Math.min(rows.length, page * SIZE + SIZE))} ${t('din', 'of')} ${num(rows.length)}</span><button type="button" data-d="1"${page < last ? '' : ' disabled'}>${t('Înainte', 'Next')}</button>` : t('Nimic găsit.', 'Nothing found.');
  return page;
};
const search = (rows, q, text) => { const w = plain(q).split(/\s+/).filter(Boolean); return w.length ? rows.filter(r => { const h = plain(text(r)); return w.every(x => h.includes(x)); }) : rows; };
const verdicts = [['stale', 'Erori reale', 'Real errors'], ['past', 'Reguli al căror timp a trecut', 'Rules whose time has passed'],
  ['redirected', 'Mutate de o lege ulterioară', 'Moved by a later law'], ['slip', 'Număr scris greșit', 'Misprinted number'], ['unclear', 'Neclare', 'Unclear']];
const reasons = {
  renumbered: () => t('numerotarea veche', 'old numbering'), transition: () => t('regulă de trecere', 'transitional rule'),
  season: () => t('regulă pentru o perioadă încheiată', 'rule for a period now over'), collection: () => t('textul din colecție pare incomplet', 'the collection’s text looks incomplete'),
  actRepealed: by => t(`legea a fost abrogată de ${by}`, `the law was repealed by ${by}`), clause: by => t(`mutată de ${by}`, `moved by ${by}`) };
const why = b => [reasons[b[8]]?.(b[9]), b[6] ? t('confirmată și de lean‑ro‑law', 'also confirmed by lean‑ro‑law') : ''].filter(Boolean).join('; ');
const broken = () => {
  if (!verdicts.some(v => v[0] === S.bs)) S.bs = 'stale';
  $('bsel').innerHTML = verdicts.map(([k, ro, en]) => `<option value="${k}">${t(ro, en)} (${num(BROKEN.filter(b => b[7] === k).length)})</option>`).join('');
  $('bsel').value = S.bs;
  const rows = search(BROKEN.filter(b => b[7] === S.bs), S.bq, b => b.slice(0, 5).join(' '));
  S.bp = table('btab', 'bpage', [['Unde', 'Where'], ['Cuvintele legii', 'Words used'], ['Trimite la', 'Points to'], ['Starea', 'State']], rows, S.bp,
    b => [`${esc(b[1])}<em>${esc(b[0])}</em>`, `<span lang="ro">${esc(b[2])}</span>`, `${esc(b[4])}<em>${b[3] ? esc(b[3]) : t('același act', 'same act')}</em>`, (b[5] ? t('abrogat', 'repealed') : t('nu există', 'not there')) + (why(b) ? `<em>${esc(why(b))}</em>` : '')]);
};
const laws = () => {
  S.ap = table('atab', 'apage', [['Act', 'Act'], ['Forma din', 'As of'], ['Prevederi', 'Provisions', 1], ['Trimiteri', 'References', 1], ['Rupte', 'Broken', 1]], search(ACTS, S.aq, a => a[0]), S.ap,
    a => [`<a href="${portal(a[2])}" lang="ro">${esc(a[0])}</a>`, esc(day(a[1])), num(a[4]), num(a[5]), num(a[6])]);
};
$('bsel').addEventListener('change', e => { S.bs = e.target.value; S.bp = 0; broken(); });
$('bfind').addEventListener('input', e => { S.bq = e.target.value; S.bp = 0; broken(); });
$('afind').addEventListener('input', e => { S.aq = e.target.value; S.ap = 0; laws(); });
$('bpage').addEventListener('click', e => { const d = e.target.dataset.d; if (d) { S.bp += +d; broken(); } });
$('apage').addEventListener('click', e => { const d = e.target.dataset.d; if (d) { S.ap += +d; laws(); } });

// First screen --------------------------------------------------------------------------------------------------
const rate = n => n <= 7 ? .55 : n <= 14 ? .65 : n > 15 ? .75 : 0, pay = n => Math.round((n - 1) * rate(n) * 200);
const chart = () => {
  const top = pay(20) * 1.08;
  $('days').innerHTML = Array.from({ length: 20 }, (_, i) => {
    const n = i + 1, h = n === 15 ? pay(14) : pay(n);
    const tag = n === 15 ? t('15 zile: ?', '15 days: ?') : [7, 8, 20].includes(n) ? num(pay(n)) + ' lei' : '';
    return `<i class="${n === 15 ? 'gap' : n > 15 ? 'c' : n > 7 ? 'b' : ''}" style="height:${h / top * 100}%">${tag ? `<span>${tag}</span>` : ''}</i>`;
  }).join('');
  $('axis').innerHTML = [[7, '1–7', '55%'], [7, '8–14', '65%'], [1, '15', '?'], [5, '16+', '75%']].map(([w, d, p]) => `<div style="flex:${w} ${w} ${(w - 1) * 3}px">${d}<br><b>${p}</b></div>`).join('');
  $('nums').innerHTML = [[TOTALS.acts, 'acte normative', 'acts'], [TOTALS.provisions, 'prevederi în vigoare', 'provisions in force'],
    [TOTALS.refs, 'trimiteri verificate', 'references checked'], [FINDINGS.length, 'rezultate demonstrate', 'results proved']].map(([n, ro, en]) => `<div><b>${num(n)}</b>${t(ro, en)}</div>`).join('');
  const bad = TOTALS.absent + TOTALS.stale;
  $('split').innerHTML = `<i style="flex:${TOTALS.refs - bad}"></i><i style="flex:${bad}"></i>`;
};
const draw = () => {
  root.dataset.l = root.lang = S.l;
  $('find').placeholder = t('Caută: amendă, Codul penal, art. 336…', 'Search: fine, Codul penal, art. 336…');
  $('bfind').placeholder = t('Caută o lege sau un articol', 'Search a law or an article');
  $('afind').placeholder = t('Caută: 286/2009, Codul muncii…', 'Search: 286/2009, Codul muncii…');
  chart(); list(); broken(); laws();
};
$('lang').addEventListener('click', () => { S.l = S.l === 'ro' ? 'en' : 'ro'; draw(); });
const go = () => {
  const id = location.hash.slice(1), f = FINDINGS.find(x => x.id === id); if (!f) return;
  if (!$(id)) { S.kind = 'all'; S.q = $('find').value = ''; list(); }
  $(id).querySelector('details').open = true; $(id).scrollIntoView();
};
$('common').textContent = COMMON; $('find').value = S.q; $('bfind').value = S.bq; $('afind').value = S.aq;
draw(); addEventListener('hashchange', go); go();
}
