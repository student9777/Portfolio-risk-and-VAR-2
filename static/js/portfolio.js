/* Driftline - multi-asset portfolio module (builder, matrices, correlated Monte Carlo, VaR/ES, VaR backtest).
   Uses helpers from app.js ($, $$, esc, fmt, pct, sgn, cv, plot, post, seg, setSeg, toast, dateFmt). */
(function () {
  const COL = ['#6366f1', '#10b981', '#f59e0b', '#ef4444', '#06b6d4', '#8b5cf6', '#ec4899', '#84cc16', '#f97316', '#14b8a6'];
  const PS = { sel: ['LUCK', 'DGKC', 'FCCL', 'MLCF'], mode: 'weights', val: {}, win: 5, an: null, sim: null, bt: null, body: null, h: 63, n: 5000, btW: 504, btS: 1, built: false, cb: { a: 0, b: 1, p: 0 } };
  const f0 = (x) => fmt(x, 0), PKR = (x) => 'PKR ' + f0(x);
  const col = (i) => COL[i % COL.length];

  /* ---------- builder ---------- */
  function equalise() {
    const n = PS.sel.length; PS.val = {};
    if (PS.mode === 'weights') { const b = Math.floor(10000 / n) / 100; PS.sel.forEach((t, i) => PS.val[t] = i < n - 1 ? b : +(100 - b * (n - 1)).toFixed(2)); }
    else PS.sel.forEach((t) => PS.val[t] = Math.round((+$('#pfTotal').value || 1e6) / n));
  }
  function validate() {
    const n = PS.sel.length, v = PS.sel.map((t) => PS.val[t]);
    if (n < 2) return 'Select at least two assets.';
    if (n > 10) return 'At most 10 assets can be combined.';
    if (v.some((x) => x === '' || x == null || !isFinite(+x))) return 'Enter a number for every asset.';
    if (v.some((x) => +x < 0)) return 'Negative positions are not supported (long-only).';
    const s = v.reduce((a, b) => a + +b, 0);
    if (s <= 0) return 'At least one position must be greater than zero.';
    if (PS.mode === 'weights' && Math.abs(s - 100) > 0.01) return `Weights must total 100% (currently ${fmt(s, 2)}%).`;
    if (PS.mode === 'weights' && !(+$('#pfTotal').value > 0)) return 'Portfolio value must be positive.';
    return null;
  }
  function updateSum() {
    const s = PS.sel.reduce((a, t) => a + (+PS.val[t] || 0), 0), e = validate();
    $('#pfSum').className = 'pf-sum ' + (e ? 'bad' : 'ok');
    $('#pfSum').textContent = PS.mode === 'weights' ? `Total ${fmt(s, 2)}%` : `Total PKR ${f0(s)}`;
    $('#pfErr').classList.toggle('hidden', !e); $('#pfErr').textContent = e || ''; $('#pfGo').disabled = !!e;
    $('#pfValueBox').classList.toggle('hidden', PS.mode !== 'weights'); $('#pfNorm').classList.toggle('hidden', PS.mode !== 'weights');
  }
  function renderBuilder() {
    $('#pfChips').innerHTML = S.meta.stocks.map((s) => `<button type="button" class="chip ${PS.sel.includes(s.ticker) ? 'on' : ''}" data-t="${esc(s.ticker)}" title="${esc(s.name)} (${esc(s.sector)})">${esc(s.ticker)}</button>`).join('');
    $$('#pfChips .chip').forEach((b) => b.onclick = () => {
      const t = b.dataset.t, i = PS.sel.indexOf(t);
      if (i >= 0) PS.sel.splice(i, 1); else if (PS.sel.length >= 10) return toast('At most 10 assets can be combined.'); else PS.sel.push(t);
      equalise(); renderBuilder();
    });
    $('#pfRows').innerHTML = PS.sel.map((t, i) => `<label class="pf-row"><b style="color:${col(i)}">${esc(t)}</b><input class="field" type="number" min="0" step="any" inputmode="decimal" data-t="${esc(t)}" value="${PS.val[t] ?? ''}" aria-label="${PS.mode === 'weights' ? 'Weight %' : 'Amount PKR'} for ${esc(t)}"></label>`).join('');
    $$('#pfRows input').forEach((e) => e.oninput = () => { PS.val[e.dataset.t] = e.value === '' ? '' : +e.value; updateSum(); });
    updateSum();
  }
  const body = (extra) => ({ tickers: PS.sel.slice(), mode: PS.mode, values: PS.sel.map((t) => +PS.val[t]), total_value: +$('#pfTotal').value || 1e6, rebalance: $('#pfReb').value,
    window_years: PS.win, drop_flat_days: $('#pfFlat').checked, max_abs_return: (+$('#pfJump').value || 25) / 100, ...extra });

  async function analyse() {
    const e = validate(); if (e) return toast(e);
    const b = body();
    try { PS.an = await post('/api/portfolio/analyze', b, 'Analysing portfolio...'); } catch (_) { return; }
    PS.body = b; PS.sim = PS.bt = null; renderPortfolio(); renderMatrices();
  }

  /* ---------- portfolio overview ---------- */
  function renderPortfolio() {
    const a = PS.an, p = a.portfolio; if (!a) return;
    const div = p.weighted_avg_vol_pct / p.hist_ann_vol_pct;
    $('#pfStmt').innerHTML = `<div class="big">${a.tickers.length} assets, <em>${PKR(a.total_value)}</em>: historical volatility <em>${pct(p.hist_ann_vol_pct)}</em> a year, ${div > 1.005 ? `<em>${fmt((1 - 1 / div) * 100, 0)}% below</em> the weighted average of its holdings (${pct(p.weighted_avg_vol_pct)})` : 'about the same as its holdings'}.</div>
      <div class="sub">${esc(a.allocation_note)} Statistics use ${a.data.n_obs.toLocaleString()} common trading days (${a.data.first_date} to ${a.data.last_date}) of actual historical data. The gap between portfolio and average volatility is the diversification effect.</div>`;
    const st = (l, v, t) => `<div class="card stat"><small>${l}${t ? ` <span class="tip" title="${esc(t)}">?</span>` : ''}</small><b>${v}</b></div>`;
    $('#pfStats').innerHTML = st('Annualised return', pct(p.hist_ann_return_pct), 'Mean daily simple return x 252, historical, not a forecast.') + st('CAGR', pct(p.hist_cagr_pct), 'Compound annual growth rate over the cleaned history.') +
      st('Annual volatility', pct(p.hist_ann_vol_pct)) + st('Max drawdown', pct(p.hist_max_drawdown_pct), 'Deepest historical peak-to-trough fall of the portfolio.') +
      st('Diversification ratio', fmt(div, 2) + 'x', 'Weighted-average asset volatility divided by portfolio volatility. 1.00x means no diversification.') + st('Common trading days', a.data.n_obs.toLocaleString());
    $('#pfAlloc').innerHTML = a.assets.map((x, i) => `<div class="alloc-row"><b style="color:${col(i)}">${esc(x.ticker)}</b><div><div class="meter"><i style="width:${x.weight * 100}%;background:${col(i)}"></i></div><div class="tiny muted" style="margin-top:3px"><b style="color:var(--ink)">${fmt(x.weight * 100, 1)}%</b> &middot; ${PKR(x.amount)}</div></div></div>`).join('');
    $('#pfAllocNote').textContent = a.allocation_note;
    const d = a.data, jx = d.jump_examples.map((j) => `${esc(j.ticker)} ${j.date} (${sgn(j.return_pct, 0)}%)`).join(', ');
    $('#pfQuality').innerHTML = `<div class="banner"><b>Actual historical data</b> from the bundled PSX price database (provenance not independently verified). Simulated paths on later pages are <b>synthetic model output</b>.</div>
      <div class="dq"><ul><li>${d.n_obs.toLocaleString()} common trading days used, ${d.first_date} to ${d.last_date}.</li>
      <li>${d.rows_dropped_missing.toLocaleString()} days dropped because at least one asset had no price (no forward-filling).</li>
      <li>${d.jump_days_removed} day(s) removed for moves beyond &plusmn;${fmt(d.max_abs_return * 100, 0)}% (unadjusted splits / bonus issues)${jx ? ': ' + jx : ''}.</li>
      <li>${d.flat_days_removed} flat day(s) removed (all assets unchanged, likely holidays).</li></ul></div>`;
    const h = a.history, hc = cv('--ink');
    const layers = a.tickers.map((t, i) => ({ type: 'line', y: h.assets[t], color: col(i), width: 1.2, alpha: .65 })); layers.push({ type: 'line', y: h.portfolio, color: hc, width: 2.4, dot: true });
    plot('chPfHist').set({ x: h.dates, xFmt: dateFmt(true), yFmt: (v) => f0(v), layers, hlines: [{ y: 100, color: cv('--muted') }],
      tip: (i) => `<b>${h.dates[i]}</b><br><b>Portfolio ${fmt(h.portfolio[i], 1)}</b>` + a.tickers.map((t, k) => `<br><span style="color:${col(k)}">&#9632;</span> ${esc(t)} ${fmt(h.assets[t][i], 1)}`).join('') });
    $('#pfHistLegend').innerHTML = `<span><i class="k line"></i> Portfolio</span>` + a.tickers.map((t, i) => `<span><i class="k" style="background:${col(i)}"></i> ${esc(t)}</span>`).join('');
  }

  /* ---------- matrices ---------- */
  function heat(m, tk, digits, mode) {
    const mx = mode === 'cov' ? Math.max(...m.flat().map(Math.abs)) : 1;
    const cell = (v) => { const u = Math.min(1, Math.abs(v) / mx); const c = v >= 0 ? 'var(--accent)' : 'var(--down)'; return `<td style="background:color-mix(in srgb,${c} ${Math.round(u * 72)}%,transparent)">${fmt(v, digits)}</td>`; };
    return `<table class="hm"><tr><th></th>${tk.map((t) => `<th>${esc(t)}</th>`).join('')}</tr>${m.map((r, i) => `<tr><th class="rh">${esc(tk[i])}</th>${r.map(cell).join('')}</tr>`).join('')}</table>`;
  }
  function renderMatrices() {
    const a = PS.an; if (!a) return;
    const tk = a.tickers, k = tk.length; let hi = [-2], lo = [2];
    for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) { const v = a.corr[i][j]; if (v > hi[0]) hi = [v, i, j]; if (v < lo[0]) lo = [v, i, j]; }
    $('#mxStmt').innerHTML = `<div class="big">Most related pair: <em>${esc(tk[hi[1]])} &ndash; ${esc(tk[hi[2]])}</em> (&rho; = ${fmt(hi[0], 2)}). Least related: <em>${esc(tk[lo[1]])} &ndash; ${esc(tk[lo[2]])}</em> (&rho; = ${fmt(lo[0], 2)}).</div>
      <div class="sub">Estimated from ${a.data.n_obs.toLocaleString()} common daily log returns. Lower correlation means more diversification. This correlation matrix is what the Monte Carlo factorises with the Cholesky decomposition.</div>`;
    $('#mxCorr').innerHTML = heat(a.corr, tk, 2, 'corr'); $('#mxCov').innerHTML = heat(a.cov_annual, tk, 4, 'cov');
    $('#mxAssets').innerHTML = `<table class="tbl"><tr><th>Asset</th><th>Weight</th><th>Last close</th><th>Ann. return</th><th>Ann. volatility</th><th>GBM &mu;</th><th>Worst day</th><th>Best day</th><th>Max drawdown</th></tr>` +
      a.assets.map((x) => `<tr><td>${esc(x.ticker)} <span class="tiny">${esc(x.name)}</span></td><td>${fmt(x.weight * 100, 1)}%</td><td>${fmt(x.last_close)}</td><td>${pct(x.ann_return_pct)}</td><td>${pct(x.ann_vol_pct)}</td><td>${pct(x.gbm_mu_pct)}</td><td>${pct(x.worst_day_pct)}</td><td>${pct(x.best_day_pct)}</td><td>${pct(x.max_drawdown_pct)}</td></tr>`).join('') + '</table>';
  }

  /* ---------- correlated Monte Carlo ---------- */
  async function runSim() {
    if (!PS.an) await analyse(); if (!PS.an) return;
    const seed = $('#pmSeed').value;
    try { PS.sim = await post('/api/portfolio/simulate', { ...PS.body, n_sims: PS.n, horizon_days: PS.h, seed }, 'Simulating correlated paths...'); } catch (_) { return; }
    $('#pmSeedUsed').textContent = 'seed ' + PS.sim.params.seed; renderPmc(); renderPrisk();
  }
  function renderPmc() {
    const s = PS.sim; if (!s) return; const p = s.params, b = s.portfolio.bands, V0 = p.total_value, n = p.horizon_days, acc = cv('--accent'), tk = p.tickers;
    $('#pmStmt').innerHTML = `<div class="big">Over ${n} trading days, 90% of ${p.n_sims.toLocaleString()} correlated scenarios end between <em>${PKR(b.p5[n])}</em> and <em>${PKR(b.p95[n])}</em>.</div>
      <div class="sub">Median ${PKR(b.p50[n])} (${sgn((b.p50[n] / V0 - 1) * 100, 1)}%) from a start of ${PKR(V0)}. ${p.rebalance === 'none' ? 'Buy-and-hold' : 'Rebalanced ' + p.rebalance}. Synthetic model output from a correlated GBM, not a prediction.</div>`;
    const x = Array.from({ length: n + 1 }, (_, i) => i), xf = (v, i) => i === 0 ? 'Today' : 'Day ' + v, layers = [];
    if ($('#pmPaths').checked) layers.push({ type: 'paths', rows: s.portfolio.sample_paths, color: acc, alpha: .14 });
    layers.push({ type: 'band', lo: b.p5, hi: b.p95, color: acc, alpha: .14 }, { type: 'band', lo: b.p25, hi: b.p75, color: acc, alpha: .26 }, { type: 'line', y: b.p50, color: acc, width: 2.4, dot: true });
    plot('chPmFan').set({ x, xFmt: xf, layers, yFmt: (v) => fmtCompact(v), hlines: [{ y: V0, color: cv('--muted'), label: 'Start' }],
      tip: (i) => `<b>${i === 0 ? 'Today' : 'Day ' + i}</b><br>95% ${f0(b.p95[i])}<br>75% ${f0(b.p75[i])}<br><b>Median ${f0(b.p50[i])}</b><br>25% ${f0(b.p25[i])}<br>5% ${f0(b.p5[i])}` });
    const sel = $('#pmAsset'), cur = sel.value; sel.innerHTML = tk.map((t, i) => `<option value="${i}">${esc(t)}</option>`).join(''); sel.value = cur && +cur < tk.length ? cur : 0; drawAsset();
    const h = s.portfolio.hist, ctr = h.counts.map((_, i) => (h.edges[i] + h.edges[i + 1]) / 2), dn = cv('--down'), up = cv('--up'), l95 = s.risk.levels['95'];
    plot('chPmDist').set({ x: ctr, xv: ctr, xmin: h.edges[0], xmax: h.edges[h.edges.length - 1], xFmt: (v) => fmt(v, 0) + '%', yFmt: fmtCompact,
      layers: [{ type: 'hist', edges: h.edges, counts: h.counts, color: (k) => ctr[k] < 0 ? dn + 'a8' : up + 'a8' }],
      vlines: [{ x: 0, color: cv('--ink'), solid: true, label: 'Start' }, { x: -l95.var_pct, color: dn, label: 'VaR 95%', row: 1, right: true }],
      tip: (i) => `<b>${fmt(h.edges[i], 1)}% to ${fmt(h.edges[i + 1], 1)}%</b><br>${fmt(h.counts[i] / p.n_sims * 100, 1)}% of paths` });
    renderCbm();
  }
  function drawAsset() {
    const s = PS.sim; if (!s) return; const a = s.assets[+$('#pmAsset').value || 0], n = s.params.horizon_days, acc = cv('--accent');
    plot('chPmAsset').set({ x: Array.from({ length: n + 1 }, (_, i) => i), xFmt: (v, i) => i === 0 ? 'Today' : 'Day ' + v, yFmt: (v) => fmt(v, v < 10 ? 2 : 0),
      layers: [{ type: 'band', lo: a.bands.p5, hi: a.bands.p95, color: acc, alpha: .18 }, { type: 'line', y: a.bands.p50, color: acc, width: 2.2, dot: true }], hlines: [{ y: a.start, color: cv('--muted'), label: 'Start ' + fmt(a.start) }],
      tip: (i) => `<b>${esc(a.ticker)} &middot; day ${i}</b><br>95% ${fmt(a.bands.p95[i])}<br><b>Median ${fmt(a.bands.p50[i])}</b><br>5% ${fmt(a.bands.p5[i])}` });
  }
  function renderCbm() {
    const s = PS.sim; if (!s) return; const c = s.cbm, tk = c.tickers, o = tk.map((t, i) => `<option value="${i}">${esc(t)}</option>`).join('');
    if (!$('#cbA').options.length || $('#cbA').options.length !== tk.length) { $('#cbA').innerHTML = o; $('#cbB').innerHTML = o; PS.cb.a = 0; PS.cb.b = 1; }
    $('#cbA').value = PS.cb.a; $('#cbB').value = PS.cb.b;
    const A = +$('#cbA').value, B = +$('#cbB').value, path = c.paths[PS.cb.p], wa = path.map((r) => r[A]), wb = path.map((r) => r[B]);
    plot('chCbm').set({ x: c.t_years, xFmt: (v) => fmt(v, 2) + ' y', yFmt: (v) => fmt(v, 2), layers: [{ type: 'line', y: wa, color: col(A), width: 2 }, { type: 'line', y: wb, color: col(B), width: 2 }], hlines: [{ y: 0, color: cv('--muted') }],
      tip: (i) => `<b>t = ${fmt(c.t_years[i], 3)} y</b><br><span style="color:${col(A)}">&#9632;</span> W<sub>${esc(tk[A])}</sub> ${fmt(wa[i], 3)}<br><span style="color:${col(B)}">&#9632;</span> W<sub>${esc(tk[B])}</sub> ${fmt(wb[i], 3)}` });
    $('#cbLegend').innerHTML = `<span><i class="k" style="background:${col(A)}"></i> W(${esc(tk[A])})</span><span><i class="k" style="background:${col(B)}"></i> W(${esc(tk[B])})</span><span>Target &rho; = <b>${A === B ? '1.00' : fmt(c.target_corr[A][B], 2)}</b>, simulated &rho; = <b>${A === B ? '1.00' : fmt(c.simulated_corr[A][B], 2)}</b></span>`;
    $('#cbTarget').innerHTML = heat(c.target_corr, tk, 2, 'corr'); $('#cbSim').innerHTML = heat(c.simulated_corr, tk, 2, 'corr');
    $('#cbCheck').innerHTML = `Largest gap between target and simulated correlation: <b>${fmt(c.max_abs_error, 3)}</b> (sampling noise shrinks as the number of paths grows).` + (c.cholesky_repaired ? ' <b>The correlation matrix was not positive definite and was repaired by eigenvalue clipping.</b>' : ` Cholesky factorisation succeeded without repair (smallest eigenvalue ${fmt(c.min_eigenvalue, 4)}).`);
  }

  /* ---------- risk ---------- */
  function renderPrisk() {
    const s = PS.sim; if (!s) return; const r = s.risk, p = s.params, l95 = r.levels['95'], l99 = r.levels['99'], n = p.horizon_days;
    $('#prStmt').innerHTML = `<div class="big">With 95% confidence the portfolio should not lose more than <em>${pct(l95.var_pct)}</em> (${PKR(l95.var_amount)}) over ${n} trading days.</div>
      <div class="sub">In the worst 5% of scenarios the average loss is <b>${pct(l95.es_pct)}</b> (${PKR(l95.es_amount)}) &mdash; the Expected Shortfall. All losses are measured against the starting value of ${PKR(p.total_value)}.</div>`;
    const st = (l, v, t) => `<div class="card stat"><small>${l}${t ? ` <span class="tip" title="${esc(t)}">?</span>` : ''}</small><b>${v}</b></div>`;
    $('#prStats').innerHTML = st('Probability of loss', pct(r.prob_loss * 100), 'Share of simulated paths ending below the starting value.') + st('Mean simulated return', pct(r.expected_return_pct, 2), `Average ${n}-day return across all paths (not annualised).`) +
      st('Annual volatility (model)', pct(r.analytic_annual_vol_pct), 'sqrt(w\u2032 \u03A3 w) from the estimated covariance matrix.') + st(`${n}-day return volatility`, pct(r.horizon_vol_pct, 2), 'Standard deviation of simulated horizon returns.') +
      st('Max drawdown, median path', pct(r.dd_median_pct)) + st('Max drawdown, 95th pct', pct(r.dd_p95_pct), 'In 5% of paths the deepest peak-to-trough fall is at least this large.');
    $('#prTbl').innerHTML = `<table class="tbl"><tr><th>Confidence</th><th>VaR (% of value)</th><th>VaR (PKR)</th><th>ES (% of value)</th><th>ES (PKR)</th></tr>` + [['95%', l95], ['99%', l99]].map(([c, v]) => `<tr><td>${c}</td><td>${pct(v.var_pct, 2)}</td><td>${f0(v.var_amount)}</td><td>${pct(v.es_pct, 2)}</td><td>${f0(v.es_amount)}</td></tr>`).join('') + '</table>';
    $('#prUnits').innerHTML = `<b>Units.</b> VaR and ES are <u>losses</u> over the ${n}-day horizon, shown both as a percentage of the starting portfolio value and in PKR (positive = loss). Diversification benefit at 95%: ${PKR(l95.diversification_benefit_amount)} lower ES than holding each position alone.`;
    $('#prContrib').innerHTML = r.contributions.map((c, i) => `<div><div class="bar2"><b style="color:${col(i)}">${esc(c.ticker)}</b><div class="meter"><i style="width:${Math.max(0, c.vol_contrib_pct)}%"></i></div><span>${fmt(c.vol_contrib_pct, 1)}%</span></div>
      <div class="bar2"><span></span><div class="meter alt"><i style="width:${Math.max(0, c.es95_contrib_pct)}%"></i></div><span>${fmt(c.es95_contrib_pct, 1)}%</span></div></div>`).join('') +
      `<div class="legend"><span><i class="k" style="background:var(--accent)"></i>Share of volatility</span><span><i class="k" style="background:var(--down)"></i>Share of 95% ES</span></div>
      <p class="tiny muted">An asset whose risk share exceeds its weight adds more risk than its size suggests. ES shares come from each asset&rsquo;s average P&amp;L in the worst 5% of scenarios and sum exactly to the portfolio ES.</p>
      <table class="tbl" style="margin-top:8px"><tr><th>Asset</th><th>Weight</th><th>ES 95% contribution (PKR)</th><th>Stand-alone ES (PKR)</th></tr>${r.contributions.map((c) => `<tr><td>${esc(c.ticker)}</td><td>${fmt(c.weight * 100, 1)}%</td><td>${f0(c.es95_contrib_amount)}</td><td>${f0(c.es95_standalone_amount)}</td></tr>`).join('')}</table>`;
  }
  async function download(format) {
    if (!PS.sim) return;
    const r = await api('/api/portfolio/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...PS.body, n_sims: PS.sim.params.n_sims, horizon_days: PS.sim.params.horizon_days, seed: PS.sim.params.seed, format }) }, 'Preparing report...').catch(() => null);
    if (!r) return; const u = URL.createObjectURL(await r.blob()), a = document.createElement('a'); a.href = u; a.download = 'driftline_portfolio_report.' + (format === 'html' ? 'html' : 'csv'); a.click(); URL.revokeObjectURL(u);
  }

  /* ---------- VaR backtest ---------- */
  async function runBt() {
    if (!PS.an) await analyse(); if (!PS.an) return;
    try { PS.bt = await post('/api/portfolio/backtest', { ...PS.body, window_days: PS.btW, step: PS.btS, n_sims: 3000 }, 'Running walk-forward backtest...'); } catch (e) { $('#pbOut').innerHTML = `<div class="card statement"><div class="big">Backtest unavailable</div><div class="sub">${esc(e.message)}</div></div>`; return; }
    renderBt();
  }
  function renderBt() {
    const b = PS.bt; if (!b) return; const mc = b.models.mc.levels, v = (st) => st.kupiec.reject_5pct == null ? '<span class="verdict na">n/a</span>' : st.kupiec.reject_5pct ? '<span class="verdict bad">Rejected</span>' : '<span class="verdict ok">Not rejected</span>';
    const pv = (x) => x == null ? '-' : x < 0.001 ? '<0.001' : fmt(x, 3);
    const rows = Object.values(b.models).map((m) => Object.entries(m.levels).map(([c, s]) => `<tr><td>${esc(m.label)}</td><td>${c}%</td><td>${s.n_obs.toLocaleString()}</td><td>${s.exceptions} <span class="tiny">(exp. ${fmt(s.expected_exceptions, 1)})</span></td><td>${pct(s.actual_rate * 100, 2)}</td><td>${pct(s.coverage_rate * 100, 2)}</td><td>${pv(s.kupiec.p_value)}</td><td>${pv(s.independence.p_value)}</td><td>${v(s)}</td></tr>`).join('')).join('');
    const s99 = mc['99'], s95 = mc['95'], worse = s99.actual_rate > s99.expected_rate;
    $('#pbOut').innerHTML = `<div class="card statement" style="margin-bottom:16px"><div class="big">At 99% confidence the model was breached on <em>${pct(s99.actual_rate * 100, 2)}</em> of ${s99.n_obs.toLocaleString()} days (promised 1%); at 95%, <em>${pct(s95.actual_rate * 100, 2)}</em> (promised 5%).</div>
      <div class="sub">${s99.kupiec.reject_5pct ? (worse ? 'The Kupiec test rejects the 99% model: real losses exceeded VaR more often than a normal-return model allows, the usual sign of fat tails.' : 'The Kupiec test rejects the 99% model: it was too conservative.') : 'The Kupiec test does not reject the 99% model at the 5% level.'} ${b.step > 1 ? 'Independence tests need consecutive days, so they are only available when forecasting every day.' : ''}</div></div>
      <div class="card"><h3>Exceptions and coverage</h3><div class="hm-wrap"><table class="tbl"><tr><th>Model</th><th>Level</th><th>Days tested</th><th>Exceptions</th><th>Exception rate</th><th>Coverage rate</th><th>Kupiec p</th><th>Independence p</th><th>Kupiec @5%</th></tr>${rows}</table></div>
      <p class="tiny muted">Tested ${b.first_date} to ${b.last_date}; window ${b.window} days; ${b.n_sims.toLocaleString()} simulations per forecast; seed ${b.seed}. An <b>exception</b> is a day when the realised loss exceeded the predicted VaR. <b>Coverage rate</b> = share of days without an exception. Kupiec: is the exception rate consistent with 1&minus;confidence? Independence (Christoffersen): are exceptions clustered? p &lt; 0.05 rejects.</p>
      ${s99.exceptions ? `<p class="tiny muted">On 99% exceptions the average realised loss was ${pct(s99.avg_loss_on_exceptions_pct, 2)} versus an average predicted ES of ${pct(s99.avg_predicted_es_on_exceptions_pct, 2)}.</p>` : ''}</div>
      <div class="card" style="margin-top:16px"><h3>Daily portfolio loss vs predicted VaR</h3><div id="chPbt" class="chart xl"></div><div class="legend"><span><i class="k line"></i>Realised loss</span><span><i class="k" style="background:var(--amber)"></i>VaR 95%</span><span><i class="k" style="background:var(--down)"></i>VaR 99% (red lines = 99% exceptions)</span></div></div>`;
    const s = b.series, d = s.dates, vl = []; s.hit99.forEach((h, i) => { if (h && vl.length < 150) vl.push({ x: i, color: cv('--down') + '40', solid: true }); });
    plot('chPbt').set({ x: d, xFmt: dateFmt(true), yFmt: (x) => fmt(x, 1) + '%', vlines: vl,
      layers: [{ type: 'line', y: s.loss_pct, color: cv('--ink'), width: 1, alpha: .75 }, { type: 'line', y: s.var95_pct, color: cv('--amber'), width: 1.5 }, { type: 'line', y: s.var99_pct, color: cv('--down'), width: 1.5, dot: true }],
      tip: (i) => `<b>${d[i]}</b><br>Loss ${fmt(s.loss_pct[i], 2)}%<br>VaR 95% ${fmt(s.var95_pct[i], 2)}%<br>VaR 99% ${fmt(s.var99_pct[i], 2)}%${s.hit99[i] ? '<br><b>99% exception</b>' : ''}` });
  }

  /* ---------- routing + wiring ---------- */
  const ensure = async () => { if (!PS.built) { init(); } if (!PS.an) await analyse(); };
  const routes = {
    portfolio: async () => { if (!PS.built) init(); if (!PS.an) await analyse(); else renderPortfolio(); },
    matrices: async () => { await ensure(); renderMatrices(); },
    pmc: async () => { await ensure(); if (PS.an && !PS.sim) await runSim(); else renderPmc(); },
    prisk: async () => { await ensure(); if (PS.an && !PS.sim) await runSim(); else renderPrisk(); },
    pbt: async () => { await ensure(); if (PS.an && !PS.bt) await runBt(); else if (PS.bt) renderBt(); },
    method: () => { }
  };
  function init() {
    PS.built = true; equalise(); renderBuilder();
    seg('pfMode', (v) => { const old = PS.mode; if (v === old) return; const tot = +$('#pfTotal').value || 1e6, sum = PS.sel.reduce((a, t) => a + (+PS.val[t] || 0), 0) || 1;
      PS.sel.forEach((t) => { const x = +PS.val[t] || 0; PS.val[t] = v === 'amounts' ? Math.round(x / 100 * tot) : +(x / sum * 100).toFixed(2); }); PS.mode = v;
      if (v === 'weights') { const s = PS.sel.reduce((a, t) => a + PS.val[t], 0), last = PS.sel[PS.sel.length - 1]; PS.val[last] = +(PS.val[last] + 100 - s).toFixed(2); }
      renderBuilder(); });
    seg('pfWin', (v) => { PS.win = +v; });
    $('#pfEqual').onclick = () => { equalise(); renderBuilder(); };
    $('#pfNorm').onclick = () => { const s = PS.sel.reduce((a, t) => a + (+PS.val[t] || 0), 0); if (s > 0) { PS.sel.forEach((t) => PS.val[t] = +((+PS.val[t] || 0) / s * 100).toFixed(2)); const l = PS.sel[PS.sel.length - 1]; PS.val[l] = +(PS.val[l] + 100 - PS.sel.reduce((a, t) => a + PS.val[t], 0)).toFixed(2); renderBuilder(); } };
    $('#pfTotal').oninput = updateSum; $('#pfGo').onclick = analyse;
    seg('pmH', (v) => { PS.h = +v; }); seg('pmN', (v) => { PS.n = +v; }); $('#pmRun').onclick = runSim;
    $('#pmPaths').onchange = renderPmc; $('#pmAsset').onchange = drawAsset;
    $('#cbA').onchange = (e) => { PS.cb.a = +e.target.value; renderCbm(); }; $('#cbB').onchange = (e) => { PS.cb.b = +e.target.value; renderCbm(); };
    seg('cbP', (v) => { PS.cb.p = +v; renderCbm(); });
    seg('pbW', (v) => { PS.btW = +v; }); seg('pbS', (v) => { PS.btS = +v; }); $('#pbRun').onclick = runBt;
    $('#dlCsv').onclick = () => download('csv'); $('#dlHtml').onclick = () => download('html');
    $('#themeBtn').addEventListener('click', () => setTimeout(() => { if (routes[S.view]) { if (PS.an) renderPortfolio(); if (PS.sim) { renderPmc(); renderPrisk(); } if (PS.bt) renderBt(); } }, 0));
  }
  window.PF = { routes, isPf: (v) => v in routes, state: PS };
})();
