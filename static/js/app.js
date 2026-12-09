/* Driftline front-end. Talks only to /api/*. */
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (x, d = 2) => (x == null || isNaN(x)) ? '-' : Number(x).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 1) => (x == null || isNaN(x)) ? '-' : fmt(x, d) + '%';
const sgn = (x, d = 2) => (x >= 0 ? '+' : '') + fmt(x, d);
const cv = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const cls = (x) => x > 0.005 ? 'up' : x < -0.005 ? 'down' : 'flat';
const pill = (x, d = 2) => `<span class="pill ${cls(x)}">${sgn(x, d)}%</span>`;

const S = { ds: 'psx:MEBL', view: 'overview', tf: '1D', per: 5, type: 'line', sma: false, vol: true,
  simTf: '1D', nsims: 1000, cal: 5, sector: 'All', sort: 'chg_1d', meta: null, wl: [], data: null, sim: null, simDs: null, bt: null };
const P = {};                                   // chart instances
const plot = (id) => P[id] || (P[id] = new Plot($('#' + id)));

/* ---------- plumbing ---------- */
let busyN = 0;
const busy = (on, msg) => { busyN += on ? 1 : -1; $('#busy').classList.toggle('hidden', busyN <= 0); if (msg) $('#busyTxt').textContent = msg; };
let toastT;
function toast(msg, ok) { const t = $('#toast'); t.textContent = msg; t.classList.toggle('ok', !!ok); t.classList.remove('hidden'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.add('hidden'), 5000); }
async function api(url, opts, msg = 'Working...') {
  busy(true, msg);
  try {
    const r = await fetch(url, opts); const ct = r.headers.get('content-type') || '';
    if (!ct.includes('json')) { if (!r.ok) throw new Error('Server error ' + r.status); return r; }
    const j = await r.json(); if (!r.ok || j.error) throw new Error(j.error || 'Request failed'); return j;
  } catch (e) { toast(e.message || 'Network error'); throw e; } finally { busy(false); }
}
const post = (u, b, m) => api(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) }, m);
function seg(id, onPick) { $$('#' + id + ' button').forEach((b) => b.addEventListener('click', () => { setSeg(id, b.dataset.v); onPick(b.dataset.v); })); }
const setSeg = (id, v) => $$('#' + id + ' button').forEach((b) => b.classList.toggle('on', b.dataset.v === String(v)));
const dateFmt = (long) => (s) => { const d = new Date(s + 'T00:00:00'); return d.toLocaleDateString(undefined, long ? { month: 'short', year: 'numeric' } : { day: 'numeric', month: 'short' }); };
const unitName = { '1D': 'trading days', '1W': 'weeks', '1M': 'months' };

/* ---------- routing ---------- */
const VIEWS = ['overview', 'analysis', 'simulator', 'risk', 'backtest', 'portfolio', 'matrices', 'pmc', 'prisk', 'pbt', 'method'];
function route() {
  const v = (location.hash.replace('#/', '') || 'overview'); S.view = VIEWS.includes(v) ? v : 'overview';
  VIEWS.forEach((n) => $('#v-' + n).classList.toggle('hidden', n !== S.view));
  $$('#nav a[data-v]').forEach((a) => a.classList.toggle('on', a.dataset.v === S.view));
  document.body.classList.toggle('pf-mode', window.PF ? PF.isPf(S.view) : false);
  scrollTo(0, 0);
  ({ ...(window.PF ? PF.routes : {}), overview: renderOverview, analysis: loadAnalysis, simulator: () => ensureSim(false), risk: loadRisk, backtest: () => { if (!S.bt || S.bt.ds !== S.ds) runBacktest(); else drawBacktest(); } })[S.view]();
}
function setDataset(id, go) {
  if (id !== S.ds) { S.ds = id; S.data = null; S.sim = null; S.bt = null; ['s0', 'mu', 'sigma', 'target'].forEach((k) => { const e = $('#' + k); e.value = ''; e.placeholder = k === 's0' ? 'last close' : k === 'target' ? 'e.g. 10% above start' : 'estimated'; }); }
  $('#dsSel').value = id;
  if (go) location.hash = '#/' + go; else route();
}

/* ---------- overview ---------- */
function renderOverview() {
  const items = S.wl.filter((x) => x.price != null);
  const up = items.filter((x) => x.chg_1d > 0).length, dn = items.filter((x) => x.chg_1d < 0).length;
  const last = items.map((x) => x.date).sort().pop() || '-';
  $('#heroKpis').innerHTML = `<div class="hk"><b>${items.length}</b><span>Stocks tracked</span></div><div class="hk"><b>${up} / ${dn}</b><span>Up / down today</span></div><div class="hk"><b>${last.slice(5)}</b><span>Latest data (${last.slice(0, 4)})</span></div>`;
  const sectors = ['All', ...new Set(S.wl.map((x) => x.sector))];
  $('#sectorChips').innerHTML = sectors.map((s) => `<button class="chip ${s === S.sector ? 'on' : ''}" data-s="${esc(s)}">${esc(s)}</button>`).join('');
  $$('#sectorChips .chip').forEach((b) => b.onclick = () => { S.sector = b.dataset.s; renderOverview(); });
  const rows = items.filter((x) => S.sector === 'All' || x.sector === S.sector).sort((a, b) => S.sort === 'ticker' ? a.ticker.localeCompare(b.ticker) : b[S.sort] - a[S.sort]);
  $('#wlGrid').innerHTML = rows.map((x) => `<article class="card wl" data-t="${x.ticker}"><div class="wl-h"><div><div class="tk">${x.ticker}</div><div class="nm">${esc(x.name)}</div></div>${pill(x.chg_1d)}</div>
    <div class="wl-m"><div class="px">${fmt(x.price)}</div>${spark(x.spark)}</div>
    <div class="wl-f"><span>1M <b class="${x.chg_1m >= 0 ? 'up-t' : 'down-t'}">${sgn(x.chg_1m, 1)}%</b></span><span>1Y <b class="${x.chg_1y >= 0 ? 'up-t' : 'down-t'}">${sgn(x.chg_1y, 1)}%</b></span><button class="btn sm ghost" data-sim="${x.ticker}">Simulate</button></div></article>`).join('') || '<p class="muted">No data yet. Run <code>python manage.py sync</code> or use the demo dataset.</p>';
  $$('#wlGrid .wl').forEach((c) => c.onclick = (e) => { const t = e.target.closest('[data-sim]'); setDataset('psx:' + c.dataset.t, t ? 'simulator' : 'analysis'); });
}
function spark(v) {
  if (!v || v.length < 2) return '';
  const lo = Math.min(...v), hi = Math.max(...v), w = 110, h = 38, c = v[v.length - 1] >= v[0] ? cv('--up') : cv('--down');
  const pts = v.map((y, i) => `${(i / (v.length - 1) * w).toFixed(1)},${(h - 3 - (y - lo) / (hi - lo || 1) * (h - 6)).toFixed(1)}`).join(' ');
  return `<svg class="spark" viewBox="0 0 ${w} ${h}"><title>Last ${v.length} trading days</title><polyline points="${pts}" fill="none" stroke="${c}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}

/* ---------- analysis ---------- */
async function loadAnalysis() {
  if (!S.data || S.data.key !== [S.ds, S.tf, S.per].join('|')) {
    const j = await api(`/api/dataset?id=${encodeURIComponent(S.ds)}&window=${S.per}&tf=${S.tf}&limit=0`, null, 'Loading price history...');
    S.data = { ...j, key: [S.ds, S.tf, S.per].join('|') };
  }
  const { info, stats, bars } = S.data, n = bars.close.length, prev = bars.close[n - 2], last = bars.close[n - 1], chg = prev ? (last / prev - 1) * 100 : 0;
  const r = info.range_52w, pos = Math.max(0, Math.min(1, (info.last_close - r.low) / ((r.high - r.low) || 1))) * 100;
  $('#asof').textContent = 'Data through ' + info.last_date;
  $('#symbar').innerHTML = `<div class="sb-id"><div class="badge">${esc(info.ticker)}</div><div><div class="sb-name">${esc(info.name)}</div><div class="tiny muted">${esc(info.sector)} &middot; ${info.n_rows.toLocaleString()} rows &middot; ${info.first_date} to ${info.last_date}</div></div></div>
    <div><div class="sb-price">${fmt(last)}</div>${pill(chg)} <span class="tiny muted">vs previous ${S.tf === '1D' ? 'day' : S.tf === '1W' ? 'week' : 'month'}</span></div>
    <div class="range52"><div class="tiny muted">52-week range</div><div class="rg-bar"><i style="left:${pos}%"></i></div><div class="rg-l"><span>${fmt(r.low)}</span><span>${fmt(r.high)}</span></div></div>
    <div class="tiny muted" style="flex-basis:100%">${esc(info.source)}</div>`;
  drawPrice(); renderStats(); drawInsight();
}
const sma = (a, n) => { const o = []; let s = 0; a.forEach((v, i) => { s += v; if (i >= n) s -= a[i - n]; o.push(i >= n - 1 ? s / n : null); }); return o; };
function drawPrice() {
  const b = S.data.bars, n = b.close.length, accent = cv('--accent'), layers = [], dense = n > 600;
  $('#chNote').textContent = S.type === 'candle' && dense ? `${n.toLocaleString()} bars are too many for readable candles, so the line view is shown. Choose 1Y or the 1W/1M time frame to see candles.` : S.type === 'candle' && !b.has_ohlc ? 'This dataset has no High/Low values, so the line view is shown.' : '';
  if (S.vol) layers.push({ type: 'bars', axis: 'vol', y: b.volume, color: accent + '40' });
  if (S.type === 'candle' && b.has_ohlc && !dense) layers.push({ type: 'candle', o: b.open, h: b.high, l: b.low, c: b.close });
  else layers.push({ type: 'area', y: b.close, color: accent, width: 1.8, dot: true });
  if (S.sma) layers.push({ type: 'line', y: sma(b.close, 20), color: cv('--amber'), width: 1.4, dot: true }, { type: 'line', y: sma(b.close, 50), color: '#ec4899', width: 1.4, dot: true });
  const s20 = S.sma ? layers[layers.length - 2].y : null, s50 = S.sma ? layers[layers.length - 1].y : null, fd = dateFmt(n > 180);
  plot('chPrice').set({ x: b.dates, xFmt: fd, layers, volume: S.vol, yFmt: (v) => fmt(v, v < 10 ? 2 : 0),
    tip: (i) => `<b>${b.dates[i]}</b><br>${b.has_ohlc ? `O ${fmt(b.open[i])} &nbsp; H ${fmt(b.high[i])}<br>L ${fmt(b.low[i])} &nbsp; C ${fmt(b.close[i])}` : `Close ${fmt(b.close[i])}`}${b.volume[i] != null ? `<br>Vol ${fmtCompact(b.volume[i])}` : ''}${s20 && s20[i] != null ? `<br>SMA20 ${fmt(s20[i])} &nbsp; SMA50 ${s50[i] != null ? fmt(s50[i]) : '-'}` : ''}` });
}
function renderStats() {
  const s = S.data.stats, t = (x) => `<span class="tip" title="${x}">?</span>`;
  const items = [['Annualised return', pct(s.annualized_return * 100), 'Mean simple daily return x 252.'], ['Annualised volatility', pct(s.annualized_volatility * 100), 'Standard deviation of daily log returns x sqrt(252).'],
    ['GBM drift \u03bc', pct(s.gbm_mu * 100), 'Calibrated so that E[S_T] = S0 e^(\u03bcT): mean log return x 252 + \u03c3\u00b2/2.'], ['GBM volatility \u03c3', pct(s.gbm_sigma * 100), 'Same as annualised volatility of log returns.'],
    ['Max drawdown', pct(-s.max_drawdown * 100), 'Largest peak-to-trough fall inside the window.'], ['Return / risk', fmt(s.sharpe_like), 'Annualised return divided by annualised volatility (no risk-free rate).'],
    ['Skewness', fmt(s.skew), 'Negative = bigger down-days than up-days.'], ['Excess kurtosis', fmt(s.excess_kurtosis), 'Above 0 = fatter tails than a normal distribution (GBM assumes 0).'],
    ['Best day', pct(s.best_day * 100), ''], ['Worst day', pct(s.worst_day * 100), ''], ['Total return', pct(s.total_return * 100, 0), 'Over the estimation window.'], ['Observations', s.n_returns.toLocaleString(), 'Daily returns used for estimation.']];
  $('#statGrid').innerHTML = items.map(([a, b, c]) => `<div class="card stat"><small>${a}${c ? t(c) : ''}</small><b>${b}</b></div>`).join('');
}
function drawInsight() {
  const ins = S.data.insight, h = ins.hist, ctr = h.counts.map((_, i) => (h.edges[i] + h.edges[i + 1]) / 2), dn = cv('--down'), up = cv('--up');
  plot('chHist').set({ x: ctr, xv: ctr, xmin: h.edges[0], xmax: h.edges[h.edges.length - 1], xFmt: (v) => fmt(v, 1) + '%', yFmt: fmtCompact,
    layers: [{ type: 'hist', edges: h.edges, counts: h.counts, color: (k) => ctr[k] < 0 ? dn + 'b0' : up + 'b0' }, { type: 'line', y: h.normal, color: cv('--amber'), dash: [5, 4], width: 2 }],
    vlines: [{ x: 0, color: cv('--muted'), solid: true }], tip: (i) => `<b>${fmt(h.edges[i], 2)}% to ${fmt(h.edges[i + 1], 2)}%</b><br>${h.counts[i]} days<br>Normal fit: ${fmt(h.normal[i], 0)}` });
  const rv = ins.rolling_vol, d1 = dateFmt(true);
  plot('chVol').set({ x: rv.dates, xFmt: d1, yFmt: (v) => fmt(v, 0) + '%', layers: [{ type: 'area', y: rv.values, color: cv('--accent2'), width: 1.6, dot: true }], hlines: [{ y: S.data.stats.gbm_sigma * 100, color: cv('--muted'), label: 'window average' }], tip: (i) => `<b>${rv.dates[i]}</b><br>Volatility ${pct(rv.values[i])}` });
  const dd = ins.drawdown;
  plot('chDD').set({ x: dd.dates, xFmt: d1, yFmt: (v) => fmt(v, 0) + '%', yzero: true, layers: [{ type: 'area', y: dd.values, color: dn, width: 1.4, base: 0, dot: true }], tip: (i) => `<b>${dd.dates[i]}</b><br>${pct(dd.values[i])} from peak` });
}

/* ---------- simulator ---------- */
const HCHIPS = { '1D': [[5, '1W'], [21, '1M'], [63, '3M'], [126, '6M'], [252, '1Y']], '1W': [[4, '1M'], [13, '3M'], [26, '6M'], [52, '1Y']], '1M': [[3, '3M'], [6, '6M'], [12, '1Y'], [24, '2Y']] };
const DEF = { '1D': 63, '1W': 26, '1M': 12 };
function renderChips() {
  $('#hChips').innerHTML = HCHIPS[S.simTf].map(([v, l]) => `<button class="chip ${+$('#steps').value === v ? 'on' : ''}" data-v="${v}">${l}</button>`).join('');
  $$('#hChips .chip').forEach((b) => b.onclick = () => { $('#steps').value = b.dataset.v; renderChips(); schedule(); });
  $('#unit').textContent = unitName[S.simTf];
}
function simBody() {
  const n = (id, k) => { const v = $('#' + id).value; return v === '' ? undefined : +v / k; };
  return { dataset_id: S.ds, tf: S.simTf, steps: +$('#steps').value, n_sims: S.nsims, window_years: S.cal, seed: $('#seed').value, s0: n('s0', 1), mu: n('mu', 100), sigma: n('sigma', 100), target: n('target', 1),
    hist_n: Math.max(60, Math.min(260, Math.round(+$('#steps').value * 1.4))) };
}
let timer;
const schedule = () => { clearTimeout(timer); timer = setTimeout(() => runSim(), 600); };
async function runSim(quiet) {
  const body = simBody();
  const j = await post('/api/simulate', body, 'Running ' + S.nsims.toLocaleString() + ' simulations...');
  S.sim = j; S.simDs = S.ds; $('#seedUsed').textContent = 'Seed used: ' + j.params.seed;
  $('#mu').placeholder = fmt(j.estimated.mu * 100, 2) + ' (estimated)'; $('#sigma').placeholder = fmt(j.estimated.sigma * 100, 2) + ' (estimated)'; $('#s0').placeholder = fmt(j.params.s0) + ' (last close)';
  $('#asof').textContent = 'Data through ' + j.info.last_date;
  if (S.view === 'simulator') renderSim(); if (S.view === 'risk') renderRisk();
  return j;
}
async function ensureSim(force) { if (force || !S.sim || S.simDs !== S.ds) await runSim(); else renderSim(); }
function horizonWords(p) { const y = p.horizon_years, d = Math.round(y * 252); return y >= 0.95 ? `${fmt(y, y % 1 ? 1 : 0)} year${y > 1.05 ? 's' : ''}` : y >= 0.08 ? `about ${Math.round(y * 12)} month${Math.round(y * 12) > 1 ? 's' : ''}` : `${d} trading day${d > 1 ? 's' : ''}`; }
function renderSim() {
  const { params: p, result: r, info } = S.sim, sm = r.summary.percentiles, sc = r.scenarios, H = r.history.close.length;
  $('#stmt').innerHTML = `<div class="big">Over the next ${p.steps} ${unitName[p.tf]} (${horizonWords(p)}), 90% of ${p.n_sims.toLocaleString()} simulated paths for <em>${esc(info.ticker)}</em> end between <em>${fmt(sm.p5)}</em> and <em>${fmt(sm.p95)}</em>.</div>
    <div class="sub">Central scenario ${fmt(sm.p50)} (${sgn(sc.base.change_pct, 1)}%) from a start of ${fmt(p.s0)}. Model: \u03bc = ${pct(p.mu * 100)}, \u03c3 = ${pct(p.sigma * 100)} per year. This is a range of plausible outcomes, not a prediction.</div>`;
  const dates = [...r.history.dates, ...r.dates.slice(1)], b = r.bands, hist = r.history.close, accent = cv('--accent');
  const layers = [{ type: 'line', y: hist, color: cv('--ink'), width: 1.7, dot: true }];
  if ($('#pathT').checked) layers.unshift({ type: 'paths', rows: r.sample_paths, start: H - 1, color: accent, alpha: .13 });
  if ($('#bandT').checked) layers.unshift({ type: 'band', lo: b.p5, hi: b.p95, start: H - 1, color: accent, alpha: .14 }, { type: 'band', lo: b.p25, hi: b.p75, start: H - 1, color: accent, alpha: .26 });
  layers.push({ type: 'line', y: b.p50, start: H - 1, color: accent, width: 2.4, dot: true });
  plot('chFan').set({ x: dates, xFmt: dateFmt(dates.length > 200), layers, vlines: [{ x: H - 1, label: 'Now', color: cv('--muted') }], hlines: [{ y: p.s0, color: cv('--muted'), label: 'Start ' + fmt(p.s0) }], yFmt: (v) => fmt(v, v < 10 ? 2 : 0),
    tip: (i) => i < H ? `<b>${dates[i]}</b><br>Close ${fmt(hist[i])}` : (k => `<b>${dates[i]}</b> &middot; step ${k}<br>95% &nbsp;${fmt(b.p95[k])}<br>75% &nbsp;${fmt(b.p75[k])}<br><b>Median ${fmt(b.p50[k])}</b><br>25% &nbsp;${fmt(b.p25[k])}<br>5% &nbsp;&nbsp;${fmt(b.p5[k])}`)(i - (H - 1)) });
  $('#scen').innerHTML = [['bull', 'Optimistic', '95th percentile', '--up'], ['base', 'Central', 'Median outcome', '--accent'], ['bear', 'Pessimistic', '5th percentile', '--down']].map(([k, l, n, c]) =>
    `<div class="card sc" style="--c:var(${c})"><small>${l} &middot; ${n}</small><div class="v">${fmt(sc[k].price)}</div>${pill(sc[k].change_pct, 1)} <span class="tiny muted">${sgn(sc[k].change)} per share</span></div>`).join('');
  const h = r.histogram, ctr = h.counts.map((_, i) => (h.edges[i] + h.edges[i + 1]) / 2), up = cv('--up'), dn = cv('--down');
  plot('chDist').set({ x: ctr, xv: ctr, xmin: h.edges[0], xmax: h.edges[h.edges.length - 1], xFmt: (v) => fmt(v, v < 10 ? 2 : 0), yFmt: fmtCompact,
    layers: [{ type: 'hist', edges: h.edges, counts: h.counts, color: (k) => ctr[k] < p.s0 ? dn + 'a8' : up + 'a8' }],
    vlines: [{ x: p.s0, color: cv('--ink'), solid: true, label: 'Start', row: 0 }, { x: sm.p5, label: 'P5', color: dn, row: 1, right: true }, { x: sm.p50, label: 'Median', color: accent, row: 1 }, { x: sm.p95, label: 'P95', color: up, row: 1 }],
    tip: (i) => `<b>${fmt(h.edges[i])} to ${fmt(h.edges[i + 1])}</b><br>${fmt(h.counts[i] / p.n_sims * 100, 1)}% of paths` });
  const s = r.summary, row = (a, v) => `<tr><td>${a}</td><td>${fmt(v)}</td><td>${p.s0 ? sgn((v / p.s0 - 1) * 100, 1) + '%' : ''}</td></tr>`;
  $('#sumTbl').innerHTML = `<table class="tbl"><tr><th></th><th>Price</th><th>vs start</th></tr>${row('Mean', s.mean)}${row('Median', s.median)}${row('5th percentile', sm.p5)}${row('25th percentile', sm.p25)}${row('75th percentile', sm.p75)}${row('95th percentile', sm.p95)}${row('Minimum', s.min)}${row('Maximum', s.max)}<tr><td>Std. deviation</td><td>${fmt(s.std)}</td><td></td></tr></table>`;
  $('#paramTbl').innerHTML = `<span>Start <b>${fmt(p.s0)}</b></span><span>Paths <b>${p.n_sims.toLocaleString()}</b></span><span>\u03bc <b>${pct(p.mu * 100)}</b></span><span>\u03c3 <b>${pct(p.sigma * 100)}</b></span><span>Steps <b>${p.steps}</b></span><span>dt <b>${fmt(p.dt_years, 5)} yr</b></span>`;
}

/* ---------- risk ---------- */
async function loadRisk() { if (!S.sim || S.simDs !== S.ds) await runSim(); renderRisk(); }
function renderRisk() {
  const { params: p, result: r, info } = S.sim, k = r.risk, l95 = k.levels['95'], l99 = k.levels['99'];
  $('#riskStmt').innerHTML = `<div class="big">About <em>${pct(k.prob_loss * 100, 0)}</em> of simulated paths for ${esc(info.ticker)} finish below today\u2019s price after ${p.steps} ${unitName[p.tf]}.</div>
    <div class="sub">In the worst 5% of outcomes the loss is at least <b>${pct(l95.var_pct)}</b> (VaR 95%), and averages <b>${pct(l95.es_pct)}</b> (Expected Shortfall). Mean simulated return: ${sgn(k.expected_return_pct, 1)}%.</div>`;
  const frac = Math.max(0, Math.min(1, k.prob_loss)), L = Math.PI * 80, col = frac > .5 ? cv('--down') : frac > .35 ? cv('--amber') : cv('--up');
  $('#gauge').innerHTML = `<svg viewBox="0 0 200 120" style="width:100%;max-width:300px"><path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="${cv('--grid')}" stroke-width="16" stroke-linecap="round"/><path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="${col}" stroke-width="16" stroke-linecap="round" stroke-dasharray="${frac * L} ${L}"/><text x="100" y="92" text-anchor="middle" font-size="30" font-weight="750" fill="${cv('--ink')}">${fmt(frac * 100, 1)}%</text><text x="20" y="116" font-size="10" fill="${cv('--muted')}" text-anchor="middle">0%</text><text x="180" y="116" font-size="10" fill="${cv('--muted')}" text-anchor="middle">100%</text></svg>`;
  $('#varTbl').innerHTML = `<table class="tbl"><tr><th>Confidence</th><th>VaR</th><th>VaR / share</th><th>Exp. shortfall</th><th>ES / share</th></tr>` + [['95%', l95], ['99%', l99]].map(([c, v]) => `<tr><td>${c}</td><td>${pct(v.var_pct)}</td><td>${fmt(v.var_amount)}</td><td>${pct(v.es_pct)}</td><td>${fmt(v.es_amount)}</td></tr>`).join('') + '</table>';
  $('#ddTbl').innerHTML = `<div class="kv"><span>Historical max drawdown (estimation window)</span><b>${pct(S.sim.estimated.max_drawdown * 100)}</b></div><div class="kv"><span>Simulated max drawdown, median path</span><b>${pct(k.dd_median_pct)}</b></div><div class="kv"><span>Simulated max drawdown, 95th percentile</span><b>${pct(k.dd_p95_pct)}</b></div><p class="tiny muted">Max drawdown = the deepest fall from a previous peak at any point along a path, not just at the end.</p>`;
  const t = k.target;
  $('#tgtBox').innerHTML = (t ? `<div class="kv"><span>Target price</span><b>${fmt(t.price)} (${sgn((t.price / p.s0 - 1) * 100, 1)}%)</b></div><div class="kv"><span>Chance of ending at or beyond it</span><b>${pct(t.prob_above_end * 100)}</b></div><div class="kv"><span>Chance of touching it at any point</span><b>${pct(t.prob_touch * 100)}</b></div>` : '<p class="muted">Enter a price to see how likely the simulation is to reach it.</p>') +
    `<div class="toolbar" style="margin:12px 0 0"><input id="tgtIn" class="field" type="number" step="any" min="0" placeholder="Target price" style="max-width:170px" value="${t ? t.price : ''}"><button id="tgtGo" class="btn sm primary" type="button">Calculate</button></div>`;
  $('#tgtGo').onclick = async () => { const v = $('#tgtIn').value; if (!v) return; $('#target').value = v; await runSim(); };
}

/* ---------- backtest ---------- */
async function runBacktest() {
  const j = await api(`/api/backtest?id=${encodeURIComponent(S.ds)}&horizon=${$('#btH .on').dataset.v}&window_years=${$('#btW .on').dataset.v}`, null, 'Running walk-forward backtest...').catch((e) => { $('#btOut').innerHTML = `<div class="card statement"><div class="big">Backtest unavailable</div><div class="sub">${esc(e.message)}</div></div>`; return null; });
  if (!j) return;
  S.bt = { ...j, ds: S.ds }; drawBacktest();
}
function drawBacktest() {
  const b = S.bt, c90 = b.coverage_90 * 100, verdict = c90 < 85 ? 'The range was <b>too narrow</b>: real prices escaped it more often than the model promised. This is typical, because real returns have fat tails and volatility that changes over time.' : c90 > 95 ? 'The range was <b>wider than needed</b>: real prices stayed inside more often than the model promised.' : 'The range was <b>well calibrated</b>: the realised coverage is close to the 90% the model promises.';
  $('#btOut').innerHTML = `<div class="grid stats" style="margin-bottom:16px"><div class="card stat"><small>5-95% range coverage</small><b>${pct(c90)}</b></div><div class="card stat"><small>25-75% range coverage</small><b>${pct(b.coverage_50 * 100)}</b></div><div class="card stat"><small>Average range width</small><b>${pct(b.avg_width_pct)}</b></div><div class="card stat"><small>Tests run</small><b>${b.n_tests.toLocaleString()}</b></div></div>
    <div class="card statement" style="margin-bottom:16px"><div class="big">The 90% range captured the real price <em>${pct(c90, 0)}</em> of the time.</div><div class="sub">${verdict}</div></div>
    <div class="grid two"><div class="card"><h3>Real price vs predicted range</h3><div id="chBt" class="chart"></div></div>
    <div class="card"><h3>Calibration</h3><p class="tiny muted">Share of real outcomes that fell below each model percentile. A perfect model matches the marker.</p>${b.calibration.map((x) => `<div class="cal"><span>P${Math.round(x.nominal * 100)}</span><div class="meter"><i style="width:${x.empirical * 100}%"></i><u style="left:${x.nominal * 100}%"></u></div><b>${fmt(x.empirical * 100, 1)}%</b></div>`).join('')}</div></div>`;
  const s = b.series, d = s.map((x) => x.date);
  plot('chBt').set({ x: d, xFmt: dateFmt(true), yFmt: (v) => fmt(v, v < 10 ? 2 : 0), layers: [{ type: 'band', lo: s.map((x) => x.p5), hi: s.map((x) => x.p95), color: cv('--accent'), alpha: .18 }, { type: 'line', y: s.map((x) => x.p50), color: cv('--accent'), dash: [5, 4], width: 1.4 }, { type: 'line', y: s.map((x) => x.real), color: cv('--ink'), width: 1.7, dot: true }],
    tip: (i) => `<b>${d[i]}</b><br>Real ${fmt(s[i].real)}<br>Range ${fmt(s[i].p5)} to ${fmt(s[i].p95)}` });
}

/* ---------- init ---------- */
async function init() {
  const meta = S.meta = await api('/api/meta', null, 'Starting...');
  const groups = {}; meta.stocks.forEach((s) => (groups[s.sector] = groups[s.sector] || []).push(s));
  $('#dsSel').innerHTML = Object.keys(groups).sort().map((g) => `<optgroup label="${esc(g)}">${groups[g].map((s) => `<option value="psx:${s.ticker}">${s.ticker} \u2013 ${esc(s.name)}</option>`).join('')}</optgroup>`).join('') + '<optgroup label="Other" id="grpOther"><option value="demo">Demo series (synthetic)</option></optgroup>';
  $('#dsSel').value = S.ds; $('#dsSel').onchange = (e) => setDataset(e.target.value);
  $('#nSeg').innerHTML = meta.sim_counts.map((n) => `<button data-v="${n}" class="${n === S.nsims ? 'on' : ''}">${n >= 1000 ? n / 1000 + 'k' : n}</button>`).join('');
  seg('nSeg', (v) => { S.nsims = +v; schedule(); }); seg('calSeg', (v) => { S.cal = +v; schedule(); });
  seg('simTf', (v) => { S.simTf = v; $('#steps').value = DEF[v]; renderChips(); schedule(); });
  seg('tfSeg', (v) => { S.tf = v; loadAnalysis(); }); seg('perSeg', (v) => { S.per = +v; setSeg('calSeg', v); S.cal = +v; S.sim = null; loadAnalysis(); });
  seg('typeSeg', (v) => { S.type = v; drawPrice(); });
  seg('btH', () => runBacktest()); seg('btW', () => runBacktest());
  $('#smaT').onchange = (e) => { S.sma = e.target.checked; drawPrice(); }; $('#volT').onchange = (e) => { S.vol = e.target.checked; drawPrice(); };
  $('#pathT').onchange = $('#bandT').onchange = () => S.sim && renderSim();
  ['steps', 'seed', 's0', 'mu', 'sigma', 'target'].forEach((id) => $('#' + id).addEventListener('input', () => { if (id === 'steps') renderChips(); schedule(); }));
  $('#runBtn').onclick = () => runSim(); $('#btRun').onclick = () => runBacktest();
  $('#csvBtn').onclick = async () => { const r = await api('/api/export', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(simBody()) }, 'Preparing CSV...'); const u = URL.createObjectURL(await r.blob()), a = document.createElement('a'); a.href = u; a.download = `driftline_${S.ds.replace(':', '_')}_scenarios.csv`; a.click(); URL.revokeObjectURL(u); };
  $('#themeBtn').onclick = () => { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = t; localStorage.setItem('dl-theme', t); Object.values(P).forEach((p) => p.draw()); if (S.view === 'overview') renderOverview(); if (S.view === 'risk' && S.sim) renderRisk(); };
  $('#sortSel').onchange = (e) => { S.sort = e.target.value; renderOverview(); };
  $('#csv').onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return; const fd = new FormData(); fd.append('file', f);
    try { const j = await api('/api/upload', { method: 'POST', body: fd }, 'Reading CSV...'); const o = new Option('Upload: ' + f.name, j.id); $('#grpOther').append(o); toast(`Loaded ${j.report.rows_out} rows (${j.report.rows_in - j.report.rows_out} removed).`, true); setDataset(j.id, 'analysis'); } catch (_) { }
    e.target.value = '';
  };
  renderChips(); addEventListener('hashchange', route);
  S.wl = (await api('/api/watchlist', null, 'Loading market...')).items; route();
}
init().catch(() => { });
