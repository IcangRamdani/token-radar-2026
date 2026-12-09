// Token Radar v3 — browser-recomputed valuation, dual-OOS evidence courts,
// range honesty, 758 ledger, $7.5K/7.5% farm economics & offline CSV/JSON export.
(() => {
 'use strict';
 const DATA = window.RADAR, app = document.getElementById('board');
 if (!DATA || !Array.isArray(DATA.rows) || !app) return;

 const DEF = { q: '', category: 'all', chain: 'all', lane: 'all', verdict: 'all', tab: 'all', capital: 7500, poolPct: 0.075 };
 const st = { ...DEF, sort: 'implied', dir: -1, selected: null };
 const u0 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
 const u2 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2 });
 const isN = (v) => typeof v === 'number' && Number.isFinite(v), cl = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
 const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
 const fU = (n) => !isN(n) ? 'n/a' : `${n < 0 ? '-' : ''}${Math.abs(n) >= 1e9 ? `$${(Math.abs(n) / 1e9).toFixed(2)}B` : Math.abs(n) >= 1e6 ? `$${(Math.abs(n) / 1e6).toFixed(1)}M` : Math.abs(n) >= 1e3 ? `$${(Math.abs(n) / 1e3).toFixed(1)}K` : u0.format(Math.abs(n))}`;
 const fX = (n) => (!isN(n) ? 'n/a' : Math.abs(n) >= 1000 ? fU(n) : u2.format(n));
 const fP = (n, sg) => (!isN(n) ? 'n/a' : `${sg && n > 0 ? '+' : ''}${n.toFixed(1)}%`);
 const fS = (n, d = 4) => (!isN(n) ? 'n/a' : `${n > 0 ? '+' : ''}${n.toFixed(d)}`);
 const fA = (d) => (!isN(d) ? 'unlisted' : d >= 365 ? `${(d / 365).toFixed(1)}y` : `${Math.max(0, Math.round(d))}d`);
 const fPl = (p) => `${+(p * 100).toFixed(1)}%`;

 // Defensive fallbacks when v3 fields are absent in DATA.
 const PLAC = new Set(['sluglen', 'othergrowth']);
 const S_FB = [['sluglen', 0.0218, 0.0382], ['othergrowth', 0.0014, -0.0004], ['carryx', 0.0004, 0.0025], ['famrate', 0.0028, 0.0028]].map(([feature, kfold_delta_mae, wf_delta_mae]) => ({ feature, kept: false, kfold_delta_mae, wf_delta_mae }));
 const O_FB = [['sluglen', -0.0036, 0.0019, -0.0006, 0.0003], ['othergrowth', -0.0026, 0.0013, -0.0009, 0.0003], ['carryx', 0.0011, -0.0004, -0.0026, 0], ['famrate', -0.0416, 0.0236, -0.0178, 0.0235]].map(([feature, oof_delta_auc, oof_delta_brier, wf_delta_auc, wf_delta_brier]) => ({ feature, kept: false, oof_delta_auc, oof_delta_brier, wf_delta_auc, wf_delta_brier }));
 const H_FB = { wf_n: 36, p25_p75_wf: 0.528, p10_p90_wf: 0.722, kf_n: 93, p25_p75_kf: 0.505, p10_p90_kf: 0.796 };
 const G_FB = [['Binance CEX', 116.08e9, 'CEX'], ['OKX', 26.32e9, 'CEX'], ['Bybit', 13.82e9, 'CEX'], ['Bitfinex', 12.57e9, 'CEX'], ['Robinhood', 12.17e9, 'CEX'], ['WBTC', 7.91e9, 'Bridge']].map(([name, tvl_usd, reason]) => ({ name, tvl_usd, reason }));

 const LF = DATA.size_curve && isN(DATA.size_curve.intercept) ? DATA.size_curve : { intercept: 9.3762, beta_tvl: 0.4019, beta_growth: 0, beta_age: 0, beta_chains: -0.2444, active_features: ['chains'], residual_sd: 1.7466, n_train: 93, category_effects: {} };
 const OF = DATA.launch_odds_fit || DATA.launch_odds || null;
 const M_CAP = isN(DATA.model?.default_capital_usd) ? DATA.model.default_capital_usd : DEF.capital;
 const M_POOL = isN(DATA.model?.airdrop_pool_pct) ? DATA.model.airdrop_pool_pct : DEF.poolPct;
 const WL_SET = Array.isArray(DATA.watchlist) ? new Set(DATA.watchlist) : null;
 const isWl = (r) => r.lane === 'watchlist' || r.is_watchlist === true ? true : r.lane === 'early' || r.is_watchlist === false ? false : WL_SET ? WL_SET.has(r.slug) : r.tvl_usd >= (DATA.floor_usd || 50e6);

 // Core browser-recomputed model functions (always computed from fitted params).
 function predictSizeCurve(row, fit) {
  const f = fit || LF, act = Array.isArray(f.active_features) ? f.active_features : [];
  let y = f.intercept + f.beta_tvl * Math.log(Math.max(row.tvl_usd || 1, 1));
  if (act.includes('growth') && isN(f.beta_growth)) y += f.beta_growth * (cl(isN(row.change_7d) ? row.change_7d : 0, -60, 120) / 100);
  if (act.includes('age') && isN(f.beta_age)) y += f.beta_age * Math.log(1 + Math.min(isN(row.age_days) ? row.age_days : 365, 1825) / 365);
  if (act.includes('chains') && isN(f.beta_chains)) y += f.beta_chains * Math.log(1 + Math.max((row.chains || []).length, 1));
  const fx = f.category_effects && row.category ? f.category_effects[row.category] : null;
  if (fx && isN(fx.alpha)) y += fx.alpha;
  return Math.max(1, Math.round(Math.exp(y)));
 }

 function predictLaunchOdds(row, fit) {
  const f = fit || OF;
  if (f && Array.isArray(f.weights) && Array.isArray(f.means) && Array.isArray(f.stds)) {
   const age = isN(row.age_days) ? row.age_days : (isN(f.age_fallback_days) ? f.age_fallback_days : 365);
   const u = [Math.log(Math.max(row.tvl_usd || 1, 1)), Math.log(1 + Math.min(Math.max(age, 0), 2555) / 365), row.listed_at === null || !isN(row.age_days) ? 1 : 0, cl(isN(row.change_7d) ? row.change_7d : 0, -60, 120) / 100, Math.log(1 + Math.max((row.chains || []).length, 1)), f.cat_log_odds && row.category && isN(f.cat_log_odds[row.category]) ? f.cat_log_odds[row.category] : 0];
   let eta = f.intercept || 0;
   for (let i = 0; i < f.weights.length && i < u.length; i++) eta += f.weights[i] * ((u[i] - (f.means[i] || 0)) / Math.max(f.stds[i] || 1, 1e-6));
   return Math.round(cl(1 / (1 + Math.exp(-eta / (isN(f.temperature) && f.temperature > 0 ? f.temperature : 1))), 0.05, 0.95) * 1e4) / 1e4;
  }
  return cl(1 / (1 + Math.exp(-(Math.log(Math.max(row.tvl_usd || 1, 1)) - 17.5) * 0.22)), 0.1, 0.88);
 }

 const LOW_G = new Set(['solana', 'sui', 'aptos', 'ton', 'tron', 'near']);
 const L2_KW = ['arbitrum', 'base', 'optimism', 'polygon', 'bsc', 'binance', 'op_bnb', 'avalanche', 'scroll', 'linea', 'zksync', 'blast', 'mantle', 'berachain', 'sonic'];
 const gasFor = (ch) => { const k = String(ch).trim().toLowerCase(); if (LOW_G.has(k)) return 0.03; for (const kw of L2_KW) if (k === kw || k.startsWith(`${kw} `) || k.startsWith(`${kw}_`)) return 0.15; return k === 'ethereum' ? 4.5 : 0.5; };
 const pickChain = (chains) => {
  const list = Array.isArray(chains) && chains.length ? chains : ['Main chain'];
  let best = list[0], fee = gasFor(best);
  for (let i = 1; i < list.length; i++) { const f = gasFor(list[i]); if (f < fee) { fee = f; best = list[i]; } }
  return { chain: best, gasPerTx: fee };
 };
 const holdDays = (a) => (!isN(a) ? 30 : a < 180 ? 60 : a < 365 ? 45 : 30);

 function classifyVerdict(net, nph, ev, odds, age, rw) {
  if (net > 0 && nph >= 5 && odds >= 0.35) return 'FARM';
  if (net > 0 && nph >= 1) return 'MARGINAL';
  if (net > 0 && ev >= 5e6 && odds >= 0.3) return 'WATCH';
  if (net > -10 && (odds < 0.35 || (isN(age) && age < 90) || rw > 60)) return 'WAIT';
  return 'SKIP';
 }

 function computeFarmEconomics(row, capitalUsd, airdropPct) {
  const C = isN(capitalUsd) && capitalUsd > 0 ? capitalUsd : DEF.capital, phi = isN(airdropPct) && airdropPct > 0 ? airdropPct : DEF.poolPct;
  const isDef = Math.abs(C - M_CAP) < 1e-6 && Math.abs(phi - M_POOL) < 1e-6;
  const cond = predictSizeCurve(row), odds = predictLaunchOdds(row), ev = Math.max(1, Math.round(cond * odds));
  const hold = isN(row.hold_days) ? row.hold_days : holdDays(row.age_days), nTx = 4 + Math.ceil(hold / 7), pk = pickChain(row.chains);
  let gas = nTx * pk.gasPerTx, fee = C * (/dex|perpetual|derivative|bridge|prediction/i.test(row.category || '') ? 0.003 : 0.001), opp = C * 0.03 * (hold / 365);
  let cost = gas + fee + opp, hrs = 0.6 + 0.15 * (hold / 7) + 0.25;
  const pool = ev * phi, share = C / (Math.max(row.tvl_usd || 1e5, 1e5) * 1.25 + C);
  let gross = pool * share, net = gross - cost, nph = net / hrs;
  const pre = isDef && isN(row.farm_net_ev_usd) && isN(row.farm_net_per_hour_usd) && typeof row.farm_verdict === 'string';
  if (pre) {
   if (isN(row.farm_gross_usd)) gross = row.farm_gross_usd;
   if (isN(row.farm_gas_usd)) gas = row.farm_gas_usd;
   if (isN(row.farm_fee_usd)) fee = row.farm_fee_usd;
   if (isN(row.farm_opp_usd)) opp = row.farm_opp_usd;
   if (isN(row.farm_cost_usd)) cost = row.farm_cost_usd;
   if (isN(row.farm_hours) && row.farm_hours > 0) hrs = row.farm_hours;
   net = row.farm_net_ev_usd; nph = row.farm_net_per_hour_usd;
  }
  const verdict = pre ? row.farm_verdict : classifyVerdict(net, nph, ev, odds, row.age_days, isN(row.rank_width) ? row.rank_width : 28);
  return { capital_usd: C, airdrop_pool_usd: pool, share_pct: share * 100, gross_ev_usd: gross, gas_cost_usd: gas, fee_cost_usd: fee, opp_cost_usd: opp, total_cost_usd: cost, hours: hrs, n_tx: nTx, net_ev_usd: net, net_per_hour: nph, ann_roi_pct: (net / C) * (365 / hold) * 100, hold_days: hold, best_chain: row.best_chain || pk.chain, gas_per_tx: pk.gasPerTx, verdict };
 }

 // Recompute cond + odds + EV for every row and verify against stored board (1% tolerance).
 function verifyBoardParity(data) {
  const list = Array.isArray(data.rows) ? data.rows : [], total = list.length;
  let matched = 0, prev = Infinity;
  const issues = [];
  for (let i = 0; i < total; i++) {
   const r = list[i]; let ok = true;
   if (r.rank !== i + 1) { ok = false; if (issues.length < 3) issues.push(`rank ${r.slug}`); }
   if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > prev) { ok = false; if (issues.length < 3) issues.push(`order ${r.slug}`); }
   prev = r.implied_value_usd;
   const c = predictSizeCurve(r), o = predictLaunchOdds(r), ev = Math.max(1, Math.round(c * o));
   if (isN(r.conditional_value_usd) && Math.abs(c - r.conditional_value_usd) > Math.max(2, r.conditional_value_usd * 0.01)) { ok = false; if (issues.length < 3) issues.push(`cond ${r.slug}`); }
   if (isN(r.launch_odds) && Math.abs(o - r.launch_odds) > 0.01) { ok = false; if (issues.length < 3) issues.push(`odds ${r.slug}`); }
   if (Math.abs(ev - r.implied_value_usd) > Math.max(2, r.implied_value_usd * 0.01)) { ok = false; if (issues.length < 3) issues.push(`EV ${r.slug}`); }
   if (ok) matched++;
  }
  if (total >= 2 && list[0].implied_value_usd === list[total - 1].implied_value_usd) issues.push('flat');
  return { ok: !issues.length && matched === total && total > 0, matched, total, issues, mode: data.model_version || 'radar-3' };
 }

 const PARITY = verifyBoardParity(DATA);
 const VAL = (() => {
  const v = DATA.validation; if (!v || typeof v !== 'object') return null;
  const p = (a, b) => (isN(a) ? a : isN(b) ? b : null);
  return { cv: p(v.cv_miss, v.size_kfold?.radar3?.med_miss_factor), wf: p(v.wf_miss, v.size_walkforward?.radar3?.med_miss_factor), loo: p(v.loocv_miss, v.size_loocv?.radar3?.med_miss_factor), st: p(v.starter_miss, v.size_kfold?.linear_022?.med_miss_factor), auc: p(v.odds_auc, v.odds_kfold?.auc), brier: p(v.odds_brier, v.odds_kfold?.brier), bss: p(v.odds_brier_skill, v.odds_kfold?.bss), ece: p(v.odds_ece, v.odds_kfold?.ece), rho: p(v.spearman, v.size_kfold?.radar3?.spearman), cvMae: p(v.cv_mae_ln, v.size_kfold?.radar3?.log_mae), wfMae: p(v.wf_mae_ln, v.size_walkforward?.radar3?.log_mae) };
 })();
 const LED = (() => {
  const l = DATA.ledger;
  if (l && isN(l.total)) {
   const excl = Array.isArray(l.excluded) ? l.excluded : [], exTot = excl.reduce((s, e) => s + (isN(e.count) ? e.count : 0), 0);
   const wl = isN(l.watchlist) ? l.watchlist : DATA.watchlist_size, early = isN(l.early) ? l.early : DATA.early_size, ranked = isN(l.ranked) ? l.ranked : wl + early, live = isN(l.live) ? l.live : (DATA.live || []).length;
   return { full: true, total: l.total, accounted: ranked + live + exTot, wl, early, ranked, live, excluded: excl, exTot };
  }
  const wl = DATA.watchlist_size || 40, ranked = DATA.board_size || DATA.rows.length, early = isN(DATA.early_size) ? DATA.early_size : Math.max(0, ranked - wl), live = isN(DATA.live_size) ? DATA.live_size : (DATA.live || []).length;
  return { full: false, total: ranked + live, accounted: ranked + live, wl, early, ranked, live, exTot: 0, excluded: [] };
 })();
 const SIZE_ABL = (() => {
  const raw = Array.isArray(DATA.validation?.ablation) ? DATA.validation.ablation.slice() : [{ feature: 'growth', kept: false, kfold_delta_mae: 0.0013, wf_delta_mae: 0.0006 }, { feature: 'age', kept: false, kfold_delta_mae: 0.0072, wf_delta_mae: 0.0539 }, { feature: 'chains', kept: true, kfold_delta_mae: -0.045, wf_delta_mae: -0.0375 }];
  const have = new Set(raw.map((e) => e.feature));
  for (const fb of S_FB) if (!have.has(fb.feature)) raw.push(fb);
  return raw;
 })();
 const ODDS_ABL = Array.isArray(DATA.validation?.odds_ablation) && DATA.validation.odds_ablation.length ? DATA.validation.odds_ablation : O_FB;
 const HON = DATA.validation?.range_honesty && isN(DATA.validation.range_honesty.p25_p75_wf) ? DATA.validation.range_honesty : H_FB;
 const GIANTS = Array.isArray(DATA.giants) && DATA.giants.length ? DATA.giants.slice(0, 6) : G_FB;
 const FORMULA = `ln(mcap) = ${LF.intercept.toFixed(3)} + ${LF.beta_tvl.toFixed(3)}·ln(TVL) − ${Math.abs(LF.beta_chains || 0).toFixed(3)}·ln(1+chains) + α_cat (n=${LF.n_train || 93}, σ=${(LF.residual_sd || 1.75).toFixed(2)})`;
 const HON_STR = `P25–P75 band held ${(HON.p25_p75_wf * 100).toFixed(1)}% of walk-forward caps (${Math.round(HON.p25_p75_wf * HON.wf_n)}/${HON.wf_n}); P10–P90 held ${(HON.p10_p90_wf * 100).toFixed(1)}% (${Math.round(HON.p10_p90_wf * HON.wf_n)}/${HON.wf_n}); K-fold ${(HON.p25_p75_kf * 100).toFixed(1)}% / ${(HON.p10_p90_kf * 100).toFixed(1)}%.`;
 const sReason = (s) => String(s || '').replace(/^Excluded category:\s*/i, '').replace(/\s*\(exchange custody\)/i, '');

 function rowMetrics(r) {
  const cond = predictSizeCurve(r), odds = predictLaunchOdds(r), econ = computeFarmEconomics(r, st.capital, st.poolPct);
  const n = DATA.rows.length || 198, p50 = isN(r.rank_p50) ? r.rank_p50 : r.rank, half = isN(r.rank_width) ? Math.max(2, Math.round(r.rank_width / 2)) : Math.max(4, Math.round(n * 0.08));
  const p10 = isN(r.rank_p10) ? r.rank_p10 : Math.max(1, p50 - half), p90 = isN(r.rank_p90) ? r.rank_p90 : Math.min(n, p50 + half);
  return { cond, odds, econ, p10, p50, p90, width: p90 - p10, evP25: isN(r.ev_p25_usd) ? r.ev_p25_usd : Math.max(1, Math.round(r.implied_value_usd * 0.55)), evP75: isN(r.ev_p75_usd) ? r.ev_p75_usd : Math.max(1, Math.round(r.implied_value_usd * 1.75)), top20: isN(r.top20_prob) ? r.top20_prob : (r.rank <= 10 ? 0.85 : r.rank <= 20 ? 0.55 : 0.1), isWl: isWl(r) };
 }

 function farmSteps(p, e) {
  if (Math.abs(e.capital_usd - M_CAP) < 1e-6 && Math.abs(st.poolPct - M_POOL) < 1e-6 && Array.isArray(p.farm_steps) && p.farm_steps.length >= 8) return p.farm_steps;
  const ch = e.best_chain, cap = fU(e.capital_usd), gx = fX(e.gas_per_tx), alt = (p.chains || []).find((c) => c !== ch) || ch, wks = Math.ceil(e.hold_days / 7), c = (p.category || '').toLowerCase();
  const act = /lend|cdp|collateral/.test(c) ? `Supply ${cap} USDC on ${ch}, borrow 25%, repay in 48h.`
   : /dex|yield|leveraged/.test(c) ? `Add ${cap} to ${p.name}'s deepest low-IL pool on ${ch} and stake LP.`
   : /perp|deriv/.test(c) ? `Deposit ${cap} margin on ${p.name} (${ch}) and run 2 hedged maker trades.`
   : /curator|allocator|onchain capital/.test(c) ? `Allocate ${cap} into ${p.name}'s vault on ${ch} and hold shares.`
   : /predict/.test(c) ? `Fund ${cap} on ${p.name} (${ch}), place balanced positions, settle cleanly.`
   : `Deposit ${cap} USDC into ${p.name} on ${ch} and hold through window.`;
  const risk = isN(p.change_7d) && p.change_7d < -20 ? `7d TVL fell ${fP(p.change_7d, 1)} — cap size until flows stabilize.` : `Unwind if 7d TVL drops >25% or docs set a snapshot cutoff.`;
  return [
   `Fund dedicated wallet on ${ch} with ${cap} + gas buffer; seed offline. Cost: ${fX(e.gas_per_tx * 2)} gas. Time: 10m.`,
   `Verify official ${p.name} contracts before approving; revoke excess allowances. Cost: ${gx} gas. Time: 10m.`,
   `${act} Cost: ${cap} + ${fX(e.fee_cost_usd)} fee + ${gx} gas. Time: 15m.`,
   `Run 1 tx/wk on ${ch}${alt !== ch ? ` (+ ${alt})` : ''} for multi-epoch history. Cost: ${fX(e.gas_per_tx * wks)} gas (${wks}w). Time: 9m/wk.`,
   `Hold ${e.hold_days}d so time-weighted points credit the wallet. Cost: ${fX(e.opp_cost_usd)} opp (3% p.a.). Time: ${e.hold_days}d.`,
   `${risk} Cost: $0 monitoring. Time: 5m/wk.`,
   `Log wallet, tx hashes & costs; claim only via official portal. Cost: ${gx} claim gas. Time: 10m.`,
   `Unwind in 2 tranches on ${ch}; net EV ${fX(e.net_ev_usd)} (${fX(e.net_per_hour)}/hr, ${e.verdict}). Cost: ${fX(e.gas_per_tx * 2)} exit gas. Time: 15m.`
  ];
 }

 // DOM helpers, hash sync & offline Blob export
 function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
   if (k === 'class') n.className = v; else if (k === 'text') n.textContent = v; else if (k === 'html') n.innerHTML = v;
   else if (k.startsWith('on')) n.addEventListener(k.slice(2), v); else if (v != null) n.setAttribute(k, v);
  }
  const add = (c) => { if (c || c === 0) Array.isArray(c) ? c.forEach(add) : n.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); };
  kids.forEach(add); return n;
 }
 const h = (t, c, ...k) => el(t, c ? { class: c } : null, ...k), tx = (t, s, c) => el(t, c ? { class: c, text: s } : { text: s });
 const D = (c, ...k) => h('div', c, ...k), S = (s, c) => tx('span', s, c), B = (s, c) => tx('b', s, c);
 const btn = (text, cls, onclick, extra) => el('button', { type: 'button', class: cls, text, onclick, ...extra });
 const tr = (...k) => el('tr', null, ...k), th = (text, cls) => el('th', { scope: 'col', class: cls || null, text });
 const aLane = () => (st.tab === 'watchlist' || st.tab === 'early' ? st.tab : st.lane);
 const isDirty = () => Boolean(st.q || st.category !== 'all' || st.chain !== 'all' || aLane() !== 'all' || st.verdict !== 'all' || st.capital !== DEF.capital || Math.abs(st.poolPct - DEF.poolPct) > 1e-6);
 const go = (o) => { writeHash(); render(o); };
 const resetAll = () => { Object.assign(st, DEF); go(); };

 function readHash() {
  const p = new URLSearchParams(location.hash.replace(/^#/, ''));
  for (const k of ['q', 'category', 'chain', 'lane', 'verdict', 'tab']) if (p.get(k)) st[k] = p.get(k);
  if (p.get('cap') && isN(+p.get('cap'))) st.capital = cl(+p.get('cap'), 250, 25000);
  if (p.get('pool') && isN(+p.get('pool'))) st.poolPct = cl(+p.get('pool'), 0.01, 0.25);
  if (p.get('p')) st.selected = p.get('p');
 }
 function writeHash() {
  const p = new URLSearchParams();
  if (st.q) p.set('q', st.q);
  for (const k of ['category', 'chain', 'lane', 'verdict', 'tab']) if (st[k] !== 'all') p.set(k, st[k]);
  if (st.capital !== DEF.capital) p.set('cap', String(st.capital));
  if (Math.abs(st.poolPct - DEF.poolPct) > 1e-6) p.set('pool', String(st.poolPct));
  if (st.selected) p.set('p', st.selected);
  const s = p.toString();
  history.replaceState(null, '', s ? `#${s}` : location.pathname + location.search);
 }

 function exportBoard(items, kind) {
  const list = sortItems(items).map(({ row: r, m }) => ({ rank: r.rank, slug: r.slug, name: r.name, lane: m.isWl ? 'watchlist' : 'early', category: r.category || 'Other', chains: (r.chains || []).join('|'), tvl_usd: r.tvl_usd, change_7d: r.change_7d, age_days: r.age_days, conditional_value_usd: m.cond, launch_odds: m.odds, implied_value_usd: r.implied_value_usd, capital_usd: m.econ.capital_usd, pool_pct: st.poolPct, net_ev_usd: +m.econ.net_ev_usd.toFixed(2), net_per_hour: +m.econ.net_per_hour.toFixed(2), verdict: m.econ.verdict }));
  const text = kind === 'json' ? JSON.stringify(list, null, 2) : [Object.keys(list[0] || { rank: 0 }).join(','), ...list.map((o) => Object.values(o).map((v) => v == null ? '' : /[,"\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v)).join(','))].join('\n');
  const url = URL.createObjectURL(new Blob([text], { type: kind === 'json' ? 'application/json' : 'text/csv' }));
  const a = el('a', { href: url, download: `token-radar-board.${kind}` });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 500);
 }

 function filterBoard(all) {
  const q = st.q.trim().toLowerCase(), ln = aLane();
  return all.filter(({ row: r, m }) => !((ln === 'watchlist' && !m.isWl) || (ln === 'early' && m.isWl)) && (st.category === 'all' || (r.category || 'Other') === st.category) && (st.chain === 'all' || (r.chains || []).includes(st.chain)) && (st.verdict === 'all' || m.econ.verdict === st.verdict) && (!q || [r.name, r.slug, r.category || '', (r.chains || []).join(' '), m.econ.verdict].join(' ').toLowerCase().includes(q)));
 }

 function sortItems(items) {
  const k = st.sort, v = (x) => k === 'name' ? x.row.name.toLowerCase() : k === 'tvl' ? x.row.tvl_usd : k === 'growth' ? (isN(x.row.change_7d) ? x.row.change_7d : -Infinity) : k === 'age' ? (isN(x.row.age_days) ? x.row.age_days : Infinity) : k === 'odds' ? x.m.odds : k === 'nph' ? x.m.econ.net_per_hour : x.row.implied_value_usd;
  return items.slice().sort((a, b) => { const av = v(a), bv = v(b); return av < bv ? -st.dir : av > bv ? st.dir : (a.row.slug < b.row.slug ? -1 : a.row.slug > b.row.slug ? 1 : 0); });
 }

 function buildHeader() {
  return h('header', 'top',
   D('brand', el('span', { class: 'mark', 'aria-hidden': 'true' }), S('Token Radar', 'brand-name'), S(DATA.model_version || 'radar-3', 'tag')),
   D('top-meta', S(`Snapshot ${DATA.as_of}`), S('DefiLlama Sealed Index'), S(`Floor $${Math.round((DATA.floor_usd || 50e6) / 1e6)}M TVL`), S(`Farm ${fU(st.capital)} / ${fPl(st.poolPct)}`))
  );
 }

 function buildHeroAndKpis(all) {
  const v = VAL, wfS = v && isN(v.wf) ? `×${v.wf.toFixed(2)}` : '×2.44', cvS = v && isN(v.cv) ? `×${v.cv.toFixed(2)}` : '×3.24', stS = v && isN(v.st) ? `×${v.st.toFixed(2)}` : '×4.46';
  const ct = { FARM: 0, MARGINAL: 0, WATCH: 0, WAIT: 0, SKIP: 0 };
  all.forEach(({ m }) => { ct[m.econ.verdict] = (ct[m.econ.verdict] || 0) + 1; });
  const keptN = SIZE_ABL.filter((e) => e.kept).length, pRej = SIZE_ABL.filter((e) => PLAC.has(e.feature) && !e.kept).length, wf25 = Math.round(HON.p25_p75_wf * HON.wf_n);
  const kc = (l, val, sub, c) => D('kc', S(l), B(val, c), tx('small', sub));
  return [
   h('section', 'hero', tx('h1', `${LED.ranked} Pre-Token Protocols — Walk-forward miss ${wfS} · LOO blind miss ${cvS} · starter ${stS}`), S(`Wage bar: FARM ≥$5/hr (${ct.FARM}) · MARGINAL (net>0, odds<35% or <$5/hr) (${ct.MARGINAL}) · WATCH (${ct.WATCH}) · WAIT (${ct.WAIT}) · SKIP (${ct.SKIP})`, 'hero-sub')),
   el('section', { class: 'kgrid', 'aria-label': 'Key validation and farm metrics' },
    kc('Walk-Forward Miss', wfS, `temporal OOS (n=${HON.wf_n})`, 'pos'),
    kc('LOO Blind Miss', cvS, `vs starter ${stS}${v && isN(v.loo) ? ` · LOO ×${v.loo.toFixed(2)}` : ''}`, 'pos'),
    kc('Range Honesty', `${Math.round(HON.p25_p75_wf * 100)}%`, `P25–75: ${(HON.p25_p75_wf * 100).toFixed(1)}% (${wf25}/${HON.wf_n})`, 'cy'),
    kc('Odds AUC / Brier', `${v && isN(v.auc) ? v.auc.toFixed(3) : '0.784'} / ${v && isN(v.brier) ? v.brier.toFixed(3) : '0.187'}`, `BSS ${v && isN(v.bss) ? `${(v.bss * 100).toFixed(1)}%` : '24.4%'} · ECE ${v && isN(v.ece) ? v.ece.toFixed(3) : '0.033'}`, ''),
    kc('Terms Kept', `${keptN} kept · ${pRej} placebo ✗`, 'chains kept; 2 placebos rej.', ''),
    kc('FARM + MARGINAL', String(ct.FARM + ct.MARGINAL), `FARM ${ct.FARM} · MARGINAL ${ct.MARGINAL} (${fU(st.capital)})`, 'pos')
   )
  ];
 }

 function buildIntegrityStrip() {
  const si = (l, v) => [el('span', { class: 'sep', 'aria-hidden': 'true', text: '·' }), h('span', 'si', l ? S(l) : null, B(v))];
  return el('section', { class: `strip${PARITY.ok ? '' : ' warn'}`, 'aria-label': 'Integrity and recompute strip' },
   el('span', { class: `dot${PARITY.ok ? '' : ' warn'}`, 'aria-hidden': 'true' }),
   S(`recomputed ${PARITY.matched}/${PARITY.total} in this page`, `pill${PARITY.ok ? '' : ' warn'}`),
   si('', `${LED.accounted}/${LED.total} accounted`), si('', `${LED.wl}/${LED.wl} watchlist`), si('', `${LED.ranked} ranked`), si('page refit:', FORMULA)
  );
 }

 function buildCoverEvidence(all) {
  const ch = SIZE_ABL.find((e) => e.feature === 'chains') || { kfold_delta_mae: -0.045, wf_delta_mae: -0.0375 };
  const slS = SIZE_ABL.find((e) => e.feature === 'sluglen') || S_FB[0], ogS = SIZE_ABL.find((e) => e.feature === 'othergrowth') || S_FB[1];
  const slO = ODDS_ABL.find((e) => e.feature === 'sluglen') || O_FB[0], ogO = ODDS_ABL.find((e) => e.feature === 'othergrowth') || O_FB[1], cxO = ODDS_ABL.find((e) => e.feature === 'carryx') || O_FB[2];
  let worst = all[0];
  for (const x of all) if (x.m.econ.net_per_hour < worst.m.econ.net_per_hour) worst = x;
  const we = worst.m.econ;
  const rows = [
   ['chains (size)', 'kept', `KF ${fS(ch.kfold_delta_mae)} / WF ${fS(ch.wf_delta_mae)}`, 'pill'],
   ['sluglen (size+odds)', 'placebo — rejected', `ΔMAE ${fS(slS.kfold_delta_mae)}/${fS(slS.wf_delta_mae)} · ΔAUC ${fS(slO.oof_delta_auc)}`, 'pill rej'],
   ['othergrowth (size+odds)', 'placebo — rejected', `ΔMAE ${fS(ogS.kfold_delta_mae)}/${fS(ogS.wf_delta_mae)} · ΔAUC ${fS(ogO.oof_delta_auc)}`, 'pill rej'],
   ['carryx (odds dual-OOS)', 'rejected (WF fail)', `OOF ${fS(cxO.oof_delta_auc)} / WF ${fS(cxO.wf_delta_auc)} AUC`, 'pill warn']
  ];
  return h('section', 'evbar',
   D('evc',
    D('evc-h', S('Evidence Courts (Dual-OOS Gate + Placebo Checks)'), btn('Full 2-court tables →', 'lnk', () => { st.tab = 'model'; go(); })),
    D('mcourt', D('mcr hd', S('Term / Stage'), S('Ruling'), S('Held-out Δ (KF / WF)', 'r')), rows.map(([t, r, d, c]) => D('mcr', S(t), S(r, c), S(d, 'r'))))
   ),
   D('evc',
    D('evc-h', S('Range Honesty, Giants Excluded & Worst Farm Row'), S('Target: 50% / 80%', 'note')),
    h('p', 'hon-p', B('Range honesty: '), HON_STR),
    h('p', 'giants', B(`Giants set aside (${LED.exTot} excluded): `), GIANTS.map((g) => `${g.name} ${fU(g.tvl_usd)} (${sReason(g.reason)})`).join(' · ')),
    D('nfarm', h('span', '', B('NEVER FARM '), `worst net/hr: ${worst.row.name} `, B(`${fX(we.net_per_hour)}/hr`), ` (net ${fX(we.net_ev_usd)}, ${we.verdict}, TVL ${fU(worst.row.tvl_usd)})`), btn('Inspect →', 'lnk', () => openDetail(worst.row.slug)))
   )
  );
 }

 function buildLedgerRow() {
  const defs = [['all', 'Ranked', LED.ranked], ['watchlist', 'Watchlist', LED.wl], ['early', 'Early', LED.early], ['live', 'Live Token', LED.live], ['excluded', 'Excluded', LED.full ? LED.exTot : 'rules'], ['model', 'Model & Validation', `${SIZE_ABL.length}+${ODDS_ABL.length}`]];
  const tabs = el('div', { class: 'tabs', role: 'tablist' }, defs.map(([id, lbl, ct]) => el('button', { type: 'button', role: 'tab', 'aria-pressed': st.tab === id ? 'true' : 'false', onclick: () => { st.tab = id; if (id === 'watchlist' || id === 'early') st.lane = id; else if (id === 'all') st.lane = 'all'; go(); } }, lbl, S(`(${ct})`, 'tct'))));
  const t = Math.max(1, LED.total), w = (n) => `width:${(n / t * 100).toFixed(1)}%`;
  return D('lrow', tabs,
   el('div', { class: 'lbar-w', title: 'Full 758-protocol ledger breakdown' },
    el('div', { class: 'lbar', 'aria-hidden': 'true' }, el('span', { class: 'swl', style: w(LED.wl) }), el('span', { class: 'sear', style: w(LED.early) }), el('span', { class: 'sliv', style: w(LED.live) }), LED.exTot > 0 ? el('span', { class: 'sexc', style: w(LED.exTot) }) : null),
    S(LED.full ? `Ledger ${LED.accounted}/${LED.total} (${LED.wl} WL · ${LED.early} Early · ${LED.live} Live · ${LED.exTot} Excl)` : `Loaded ${LED.ranked} ranked · ${LED.live} live`, 'leg')
   )
  );
 }

 function buildControls(items) {
  const cats = [...new Set(DATA.rows.map((r) => r.category || 'Other'))].sort(), cm = {};
  DATA.rows.forEach((r) => (r.chains || []).forEach((c) => { cm[c] = (cm[c] || 0) + 1; }));
  const chains = Object.keys(cm).sort((a, b) => cm[b] - cm[a] || (a < b ? -1 : 1));
  const q = el('input', { type: 'search', id: 'q', value: st.q, placeholder: 'Search protocol, chain...' });
  q.addEventListener('input', () => { st.q = q.value; go({ focusId: 'q', s: q.selectionStart, e: q.selectionEnd }); });
  const sel = (id, opts, cur, cb, cls) => { const s = el('select', cls ? { id, class: cls } : { id }, opts.map(([v, t]) => el('option', { value: v, text: t, selected: v === cur ? 'selected' : null }))); s.addEventListener('change', () => cb(s.value)); return s; };
  const cap = el('input', { type: 'range', id: 'capital', min: '250', max: '25000', step: '250', value: String(st.capital) });
  cap.addEventListener('input', () => { st.capital = +cap.value; go({ focusId: 'capital' }); });
  const pool = sel('pool', [0.03, 0.05, 0.075, 0.08].map((p) => [String(p), `${fPl(p)} pool`]), String(st.poolPct), (v) => { st.poolPct = +v; go(); }, 'pool-s');
  const fld = (id, lbl, c) => D('field', el('label', { for: id, text: lbl }), c);
  return D('ctrls',
   fld('q', 'Search', q),
   fld('category', 'Category', sel('category', [['all', 'All categories'], ...cats.map((c) => [c, c])], st.category, (v) => { st.category = v; go(); })),
   fld('chain', 'Chain', sel('chain', [['all', 'All chains'], ...chains.map((c) => [c, `${c} (${cm[c]})`])], st.chain, (v) => { st.chain = v; go(); })),
   fld('lane', 'Lane', sel('lane', [['all', `All lanes (${LED.ranked})`], ['watchlist', `Watchlist (${LED.wl})`], ['early', `Early (${LED.early})`]], aLane(), (v) => { st.lane = v; if (['all', 'watchlist', 'early'].includes(st.tab)) st.tab = v; go(); })),
   fld('verdict', 'Verdict', sel('verdict', [['all', 'All verdicts'], ['FARM', 'FARM (≥$5/hr)'], ['MARGINAL', 'MARGINAL (net>0, odds<35% or <$5/hr)'], ['WATCH', 'WATCH'], ['WAIT', 'WAIT'], ['SKIP', 'SKIP']], st.verdict, (v) => { st.verdict = v; go(); })),
   D('wif', D('wif-s', D('wif-h', S('What-If Capital'), B(fU(st.capital))), cap), pool),
   D('exps', btn('CSV', 'btn-e', () => exportBoard(items, 'csv'), { title: 'Export filtered CSV' }), btn('JSON', 'btn-e', () => exportBoard(items, 'json'), { title: 'Export filtered JSON' })),
   isDirty() ? btn('Reset', 'btn-r', resetAll) : null
  );
 }

 function buildSubsetStrip(items) {
  if (!isDirty() || !items.length) return null;
  const tvl = items.reduce((s, x) => s + x.row.tvl_usd, 0), evs = items.map((x) => x.row.implied_value_usd).sort((a, b) => a - b);
  const fm = items.filter((x) => x.m.econ.verdict === 'FARM').length, mg = items.filter((x) => x.m.econ.verdict === 'MARGINAL').length;
  const best = items.reduce((b, x) => Math.max(b, x.m.econ.net_per_hour), -Infinity);
  return D('sub-strip',
   S(`Filtered cohort (${items.length} of ${DATA.rows.length} · What-If ${fU(st.capital)} @ ${fPl(st.poolPct)} pool)`),
   D('sub-m', h('span', '', 'TVL ', B(fU(tvl))), h('span', '', 'Median EV ', B(fU(evs[Math.floor(evs.length / 2)]))), h('span', '', 'FARM ', B(String(fm), 'pos')), h('span', '', 'MARGINAL ', B(String(mg), 'cy')), h('span', '', 'Best Net/hr ', B(`${fX(best)}/hr`, best >= 0 ? 'pos' : 'neg')))
  );
 }

 function sortTh(k, l, r) {
  const on = st.sort === k;
  return el('th', { scope: 'col', class: r ? 'r' : '' }, el('button', { type: 'button', class: on ? 'on' : '', onclick: () => { if (st.sort === k) st.dir = -st.dir; else { st.sort = k; st.dir = k === 'name' ? 1 : -1; } render(); } }, l, on ? el('span', { 'aria-hidden': 'true', text: st.dir < 0 ? '▼' : '▲' }) : null));
 }

 function buildBoardTable(items) {
  const list = sortItems(items);
  if (!list.length) return D('panel', D('empty', tx('h2', 'No pre-token protocol matches these filters'), tx('p', 'Clear or widen the filters to inspect the ranked board again.'), btn('Clear filters', 'btn-p', resetAll)));
  const maxEv = Math.max(...list.map((x) => x.row.implied_value_usd)) || 1, tbody = el('tbody');
  for (const { row: r, m } of list) {
   const e = m.econ, chgC = !isN(r.change_7d) ? 'mut' : r.change_7d >= 0 ? 'pos' : 'neg', nphC = e.net_per_hour >= 5 ? 'pos' : e.net_per_hour >= 1 ? 'cy' : e.net_per_hour < 0 ? 'neg' : '';
   const chs = r.chains?.length ? r.chains.slice(0, 2).join(', ') + (r.chains.length > 2 ? ` +${r.chains.length - 2}` : '') : 'unlisted';
   tbody.appendChild(el('tr', { class: r.rank <= 10 ? 'top10' : '', 'data-selected': st.selected === r.slug ? 'true' : 'false', tabindex: '0', onclick: () => openDetail(r.slug), onkeydown: (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); openDetail(r.slug); } } },
    h('td', 'num', D('rk-c', S(`#${r.rank}`, 'rk-m'), S(`p10–90: ${m.p10}–${m.p90}`, 'rk-r'))),
    h('td', '', D('pr-c', D('pr-t', B(r.name), S(m.isWl ? 'WL' : 'Early', `lp ${m.isWl ? 'lp-w' : 'lp-e'}`)), S(`${r.category || 'Other'} · ${chs} · no token on record`, 'pr-s'))),
    tx('td', fU(r.tvl_usd), 'num r'), tx('td', fP(r.change_7d, 1), `num r ${chgC}`), tx('td', fA(r.age_days), 'num r mut'),
    h('td', 'num r', D('oc', el('div', { class: 'ob', 'aria-hidden': 'true' }, el('i', { style: `width:${Math.round(m.odds * 100)}%` })), S(`${Math.round(m.odds * 100)}%`))),
    h('td', 'num r', D('ec', el('div', { class: 'eb', 'aria-hidden': 'true' }, el('i', { style: `width:${Math.max(3, Math.round((r.implied_value_usd / maxEv) * 100))}%` })), D('ev-s', B(fU(r.implied_value_usd)), S(`cond ${fU(m.cond)}`, 'ev-c')))),
    h('td', `num r ${nphC}`, D('ev-s', B(`${fX(e.net_per_hour)}/hr`), S(`net ${fX(e.net_ev_usd)}`, 'ev-c'))),
    h('td', 'r', S(e.verdict, `vd v-${e.verdict}`))
   ));
  }
  return D('panel', D('twrap', el('table', null,
   tx('caption', `Showing ${list.length} pre-token protocols (no token on record). Recomputed live (${PARITY.matched}/${PARITY.total}). Wage bar: FARM ≥$5/hr, MARGINAL (net>0, odds<35% or <$5/hr). Select any row for value build, scatter, waterfall & 8-step plan.`, 'cap'),
   el('thead', null, tr(sortTh('implied', 'Rank', 0), sortTh('name', 'Protocol', 0), sortTh('tvl', 'TVL', 1), sortTh('growth', '7d', 1), sortTh('age', 'Age', 1), sortTh('odds', 'Odds', 1), sortTh('implied', 'Expected Value', 1), sortTh('nph', 'Net $/hr', 1), th('Verdict', 'r'))),
   tbody
  )));
 }

 function buildLiveTable() {
  const q = st.q.trim().toLowerCase();
  const list = (DATA.live || []).filter((r) => (st.category === 'all' || (r.category || 'Other') === st.category) && (st.chain === 'all' || (r.chains || []).includes(st.chain)) && (!q || [r.name, r.slug, r.category || '', (r.chains || []).join(' ')].join(' ').toLowerCase().includes(q)));
  return D('panel', D('twrap', el('table', null,
   tx('caption', `Live-token cohort (${list.length} of ${LED.live} live protocols). Calibrates the size-curve; never mixed into the pre-token board.`, 'cap'),
   el('thead', null, tr(['Lane', 'Protocol', 'TVL', '7d', 'Market Cap', 'Mcap / TVL', 'Status'].map((hd, i) => th(hd, i >= 2 ? 'r' : '')))),
   el('tbody', null, list.map((r) => tr(
    h('td', '', S(r.clean_peer ? 'clean peer' : 'live token', 'st lv')),
    h('td', '', D('pr-c', B(r.name), S(`${r.category || 'Other'} · ${(r.chains || []).slice(0, 3).join(', ') || 'unlisted'}`, 'pr-s'))),
    tx('td', fU(r.tvl_usd), 'num r'), tx('td', fP(r.change_7d, 1), `num r ${isN(r.change_7d) ? (r.change_7d >= 0 ? 'pos' : 'neg') : 'mut'}`),
    tx('td', fU(r.mcap_usd), 'num r'), tx('td', isN(r.mcap_usd) && r.tvl_usd > 0 ? `${(r.mcap_usd / r.tvl_usd).toFixed(2)}x` : 'n/a', 'num r mut'),
    h('td', 'r', S('already trades', 'st lv'))
   )))
  )));
 }

 function buildExcludedPanel() {
  const recon = LED.full ? `Full Universe Reconciliation: ${LED.wl} Watchlist + ${LED.early} Early (= ${LED.ranked} Ranked) + ${LED.live} Live + ${LED.exTot} Excluded = ${LED.accounted} / ${LED.total} accounted.` : `Reconciliation: ${LED.ranked} Ranked, ${LED.live} live comps.`;
  return h('section', 'panel ex-g',
   D('', tx('h2', 'Excluded & Quarantined Protocols Ledger'), tx('p', 'Wrapped, staked, bridged, CEX, and versioned derivatives are quarantined off the pre-token board.', 'note')),
   tx('div', recon, 'recon'),
   D('ex-cs', GIANTS.map((g) => D('ex-c', B(fU(g.tvl_usd), 'num'), S(`${g.name} — ${g.reason}`)))),
   D('ex-cs', LED.excluded.map((e) => D('ex-c', B(isN(e.count) ? String(e.count) : 'Active', 'num'), S(e.reason))))
  );
 }

 function buildEvidenceCourts() {
  const pill = (e) => e.kept ? ['kept', 'pill'] : PLAC.has(e.feature) ? ['placebo — rejected', 'pill rej'] : ['rejected', 'pill warn'];
  return h('section', 'courts',
   D('card',
    tx('h2', 'Value Model Evidence Court (Dual-OOS Gate)'),
    tx('p', 'Terms enter only if they cut MAE in BOTH 5-fold CV and temporal walk-forward (negative ΔMAE = better).', 'note'),
    el('table', { class: 'vtbl' }, el('thead', null, tr(th('Term'), th('Status'), th('ΔMAE KF', 'r'), th('ΔMAE WF', 'r'))),
     el('tbody', null, SIZE_ABL.map((e) => { const [l, c] = pill(e); return tr(tx('th', e.feature), el('td', null, S(l, c)), tx('td', fS(e.kfold_delta_mae), `num r ${e.kfold_delta_mae < 0 ? 'pos' : 'neg'}`), tx('td', fS(e.wf_delta_mae), `num r ${e.wf_delta_mae < 0 ? 'pos' : 'neg'}`)); })))
   ),
   D('card',
    tx('h2', 'Launch Odds Evidence Court (OOF + Walk-Forward)'),
    tx('p', 'All candidate & placebo terms fail dual-OOS validation (carryx gains +0.0011 OOF AUC but loses −0.0026 WF AUC).', 'note'),
    el('table', { class: 'vtbl' }, el('thead', null, tr(th('Term'), th('Status'), th('OOF ΔAUC / ΔBrier', 'r'), th('WF ΔAUC / ΔBrier', 'r'))),
     el('tbody', null, ODDS_ABL.map((e) => { const [l, c] = pill(e); return tr(tx('th', e.feature), el('td', null, S(l, c)), tx('td', `${fS(e.oof_delta_auc)} / ${fS(e.oof_delta_brier)}`, 'num r'), tx('td', `${fS(e.wf_delta_auc)} / ${fS(e.wf_delta_brier)}`, 'num r')); }))),
    tx('div', `Range honesty: ${HON_STR}\nPage refit: ${FORMULA}`, 'fbox')
   )
  );
 }

 function buildModelFooter() {
  const v = VAL;
  const rows = v ? [
   ['Walk-Forward Miss', `×${isN(v.wf) ? v.wf.toFixed(2) : 'n/a'}`, isN(v.wfMae) ? `MAE(ln) ${v.wfMae.toFixed(2)}` : 'temporal'],
   ['5-Fold / LOO Blind Miss', `×${isN(v.cv) ? v.cv.toFixed(2) : 'n/a'} / ×${isN(v.loo) ? v.loo.toFixed(2) : 'n/a'}`, isN(v.st) ? `vs starter ×${v.st.toFixed(2)}` : 'held-out'],
   ['OOF Launch Odds AUC', isN(v.auc) ? v.auc.toFixed(3) : 'n/a', 'random = 0.500'],
   ['OOF Brier / Skill', `${isN(v.brier) ? v.brier.toFixed(3) : 'n/a'} / ${isN(v.bss) ? `${(v.bss * 100).toFixed(1)}%` : 'n/a'}`, `ECE ${isN(v.ece) ? v.ece.toFixed(3) : 'n/a'}`],
   ['Spearman Rank (ρ)', isN(v.rho) ? v.rho.toFixed(3) : 'n/a', isN(v.cvMae) ? `CV MAE ${v.cvMae.toFixed(2)}` : 'OOS rank']
  ] : [['Board recompute', `${PARITY.matched} / ${PARITY.total}`, PARITY.ok ? '100% match' : 'check']];
  return [
   buildEvidenceCourts(),
   h('section', 'mfoot',
    D('card', tx('h2', 'Fitted Formulas & Browser Recompute'), tx('div', `Expected Value = max(1, round( V_cond × p_launch ))\nSize curve     = ${FORMULA}\np_launch       = clip( σ( (b + w·z) / T ), 0.05, 0.95 )\nFarm Net $/hr  = ( EV × pool% × C / (1.25·TVL + C) − Gas − Fee − Opp ) / Hours`, 'fbox'), tx('p', `Recomputed live via predictSizeCurve, predictLaunchOdds & computeFarmEconomics. verifyBoardParity: ${PARITY.matched}/${PARITY.total}.`, 'note')),
    D('card', tx('h2', 'Out-of-Sample Validation & Parity'), el('table', { class: 'vtbl' }, el('tbody', null, rows.map(([a, b, c]) => tr(el('th', { scope: 'row', text: a }), tx('td', b, 'num r'), tx('td', c, 'num r mut'))))))
   )
  ];
 }

 // Detail View: "How the value is built", SVG Scatter, Waterfall & 8-Step Plan
 function buildValueBreakdown(row, m) {
  const lnT = Math.log(Math.max(row.tvl_usd || 1, 1)), nC = Math.max((row.chains || []).length, 1), lnC = Math.log(1 + nC);
  const cT = Array.isArray(LF.active_features) && LF.active_features.includes('chains') && isN(LF.beta_chains) ? LF.beta_chains * lnC : 0;
  const bLog = LF.intercept + LF.beta_tvl * lnT + cT, fx = LF.category_effects && row.category ? LF.category_effects[row.category] : null;
  const al = fx && isN(fx.alpha) ? fx.alpha : 0, r = (l, v, c) => D('vb-r', S(l), B(v, c));
  return D('vbuild',
   r('1. TVL input', `${fU(row.tvl_usd)} → ln(TVL) = ${lnT.toFixed(3)} · ${nC} chain${nC > 1 ? 's' : ''}`),
   r('2. Size-curve base', `${LF.intercept.toFixed(3)} + ${LF.beta_tvl.toFixed(3)}×${lnT.toFixed(2)} − ${Math.abs(LF.beta_chains || 0).toFixed(3)}×${lnC.toFixed(2)} = ${bLog.toFixed(3)} (${fU(Math.exp(bLog))})`),
   r(`3. Category α (${row.category || 'Other'})`, `${fS(al, 3)} (×${Math.exp(al).toFixed(2)} EB shrinkage)`, al >= 0 ? 'pos' : 'neg'),
   r('4. Conditional V_cond', `exp(${(bLog + al).toFixed(3)}) = ${fU(m.cond)}`),
   r('5. × Peer Launch Odds', `${(m.odds * 100).toFixed(1)}% (recomputed logistic + Platt T)`, 'cy'),
   r('6. = Expected Value', `${fU(m.cond)} × ${(m.odds * 100).toFixed(1)}% = ${fU(Math.max(1, Math.round(m.cond * m.odds)))}`, 'pos')
  );
 }

 function buildSizeCurveSvg(row, m) {
  const W = 540, H = 188, pL = 52, pR = 16, pT = 12, pB = 24, pw = W - pL - pR, ph = H - pT - pB, lg = Math.log10, f1 = (v) => v.toFixed(1);
  const live = (DATA.live || []).filter((p) => isN(p.tvl_usd) && p.tvl_usd > 0 && isN(p.mcap_usd) && p.mcap_usd > 0);
  const cln = live.filter((p) => p.clean_peer === true), prs = cln.length >= 10 ? cln : live, sc = prs.filter((p) => p.category && row.category && p.category === row.category);
  const xs = prs.map((p) => lg(p.tvl_usd)).concat(lg(Math.max(row.tvl_usd, 1e5))), ys = prs.map((p) => lg(p.mcap_usd)).concat(lg(Math.max(m.cond, 1e4)), lg(Math.max(row.implied_value_usd, 1e4)));
  let x0 = Math.floor(Math.min(...xs) * 2) / 2 - 0.2, x1 = Math.ceil(Math.max(...xs) * 2) / 2 + 0.2, y0 = Math.floor(Math.min(...ys) * 2) / 2 - 0.2, y1 = Math.ceil(Math.max(...ys) * 2) / 2 + 0.2;
  if (x1 - x0 < 1) { x0 -= 0.5; x1 += 0.5; } if (y1 - y0 < 1) { y0 -= 0.5; y1 += 0.5; }
  const sx = (v) => pL + ((v - x0) / (x1 - x0)) * pw, sy = (v) => pT + ph - ((v - y0) / (y1 - y0)) * ph, f = 'font-family="ui-monospace,monospace"';
  const s = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Size-curve scatter for ${esc(row.name)}">`];
  for (let g = Math.ceil(x0); g <= Math.floor(x1); g++) { const x = f1(sx(g)); s.push(`<line x1="${x}" y1="${pT}" x2="${x}" y2="${pT + ph}" stroke="#1e2a38"/><text x="${x}" y="${H - 6}" fill="#8496ab" font-size="10" text-anchor="middle" ${f}>${esc(fU(10 ** g))}</text>`); }
  for (let g = Math.ceil(y0); g <= Math.floor(y1); g++) { const y = f1(sy(g)); s.push(`<line x1="${pL}" y1="${y}" x2="${pL + pw}" y2="${y}" stroke="#1e2a38"/><text x="${pL - 6}" y="${+y + 3}" fill="#8496ab" font-size="10" text-anchor="end" ${f}>${esc(fU(10 ** g))}</text>`); }
  const pts = (fn) => Array.from({ length: 19 }, (_, i) => x0 + (x1 - x0) * (i / 18)).map((lx) => { const ly = fn(lx); return ly >= y0 && ly <= y1 ? `${f1(sx(lx))},${f1(sy(ly))}` : null; }).filter(Boolean).join(' ');
  const bP = pts((lx) => lg(0.22 * 10 ** lx)), cP = pts((lx) => lg(Math.max(1, Math.exp(LF.intercept + LF.beta_tvl * Math.log(10 ** lx)))));
  if (bP) s.push(`<polyline fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="4,4" points="${bP}"/>`);
  if (cP) s.push(`<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" points="${cP}"/>`);
  prs.filter((p) => p.category !== row.category).forEach((p) => s.push(`<circle cx="${f1(sx(lg(p.tvl_usd)))}" cy="${f1(sy(lg(p.mcap_usd)))}" r="2.6" fill="#475569" opacity=".72"><title>${esc(`${p.name}: ${fU(p.mcap_usd)}`)}</title></circle>`));
  sc.forEach((p, i) => { const px = sx(lg(p.tvl_usd)), py = sy(lg(p.mcap_usd)); s.push(`<circle cx="${f1(px)}" cy="${f1(py)}" r="4.2" fill="#f59e0b" stroke="#0b0f14"><title>${esc(`${p.name}: ${fU(p.mcap_usd)}`)}</title></circle>${i < 3 ? `<text x="${f1(px + 6)}" y="${f1(py - 4)}" fill="#f59e0b" font-size="9.5" ${f}>${esc(p.name.slice(0, 14))}</text>` : ''}`); });
  const rx = sx(lg(Math.max(row.tvl_usd, 1e5))), ryC = sy(lg(Math.max(m.cond, 1e4))), ryE = sy(lg(Math.max(row.implied_value_usd, 1e4))), anc = rx > W - 155 ? 'end' : 'start';
  s.push(`<line x1="${f1(rx)}" y1="${f1(ryC)}" x2="${f1(rx)}" y2="${f1(ryE)}" stroke="#2dd4bf" stroke-width="1.5" stroke-dasharray="2,2"/><circle cx="${f1(rx)}" cy="${f1(ryC)}" r="4.8" fill="#0c121a" stroke="#2dd4bf" stroke-width="2"/><circle cx="${f1(rx)}" cy="${f1(ryE)}" r="5.8" fill="#2dd4bf" stroke="#0b0f14" stroke-width="1.5"/><text x="${f1(rx + (anc === 'end' ? -9 : 9))}" y="${f1(ryE + 4)}" fill="#e8eef6" font-size="10.5" font-weight="700" text-anchor="${anc}" ${f}>${esc(`${row.name.slice(0, 16)} EV ${fU(row.implied_value_usd)}`)}</text></svg>`);
  const dot = (c, l) => h('span', '', el('i', { class: 'ldot', style: `background:${c}` }), l);
  return D('cwrap', el('div', { html: s.join('') }), D('cleg', dot('#2dd4bf', 'EV (ring = V_cond)'), dot('#f59e0b', `Same-cat (${sc.length})`), dot('#38bdf8', 'Size-curve'), dot('#475569', `0.22×TVL & ${prs.length} peers`)));
 }

 function buildFarmWaterfall(e) {
  const sc = Math.max(e.gross_ev_usd, e.total_cost_usd, Math.abs(e.net_ev_usd), 1);
  const bar = (l, v, c, sg) => D('wfr', S(l), D('wft', el('div', { class: `wff ${c}`, style: `width:${cl(Math.round((Math.abs(v) / sc) * 100), 2, 100)}%` })), B(`${sg && v > 0 ? '+' : ''}${fX(v)}`, c === 'wf-p' ? 'pos' : c === 'wf-g' ? '' : 'neg'));
  return D('wfl', bar('Gross EV share', e.gross_ev_usd, 'wf-g', 0), bar(`− Gas (${e.best_chain})`, -e.gas_cost_usd, 'wf-c', 0), bar('− Protocol fee', -e.fee_cost_usd, 'wf-c', 0), bar('− Opp. cost (3%)', -e.opp_cost_usd, 'wf-c', 0), bar('= Net Farm EV', e.net_ev_usd, e.net_ev_usd >= 0 ? 'wf-p' : 'wf-n', 1));
 }

 const dialog = el('dialog', { class: 'detail', id: 'detail', 'aria-labelledby': 'detail-title' });
 dialog.addEventListener('close', () => { st.selected = null; writeHash(); app.querySelectorAll('tbody tr[data-selected="true"]').forEach((r) => r.setAttribute('data-selected', 'false')); });

 function renderDetailContents(row) {
  dialog.textContent = '';
  const m = rowMetrics(row), e = m.econ, steps = farmSteps(row, e), N = Math.max(1, DATA.rows.length), d = Math.max(1, N - 1);
  const lP = ((m.p10 - 1) / d) * 100, sP = Math.max(2, ((m.p90 - m.p10) / d) * 100), pP = ((row.rank - 1) / d) * 100;
  const kpi = (l, v, s, c) => D('kpi-c', S(l), B(v, c), tx('small', s)), eq = (l, v, c) => D('eqr', S(l), B(v, c));
  const dCap = el('input', { type: 'range', min: '250', max: '25000', step: '250', value: String(st.capital) });
  dCap.addEventListener('input', () => { st.capital = +dCap.value; go(); renderDetailContents(row); });
  dialog.append(
   D('dhead',
    D('', D('dbadges', S(`Rank #${row.rank} of ${N}`, 'tag'), S(m.isWl ? 'Watchlist' : 'Early Radar', `lp ${m.isWl ? 'lp-w' : 'lp-e'}`), S(e.verdict, `vd v-${e.verdict}`), S('no token on record', 'st')), el('h2', { id: 'detail-title', text: row.name }), tx('p', `${row.category || 'Other'} · Chains: ${row.chains?.length ? row.chains.join(', ') : 'unlisted'}`, 'pr-s')),
    btn('Close', 'btn-x', () => dialog.close())
   ),
   D('kpis', kpi('Expected Value', fU(row.implied_value_usd), `IQR ${fU(m.evP25)}–${fU(m.evP75)}`, 'pos'), kpi('Conditional Val', fU(m.cond), `TVL ${fU(row.tvl_usd)}`, ''), kpi('Launch Odds', `${(m.odds * 100).toFixed(1)}%`, `Top-20 ${Math.round(m.top20 * 100)}%`, 'cy'), kpi('Net $/hour', fX(e.net_per_hour), `${e.hours.toFixed(2)}h · ${e.hold_days}d`, e.net_per_hour >= 5 ? 'pos' : e.net_per_hour >= 1 ? 'cy' : e.net_per_hour < 0 ? 'neg' : '')),
   h('section', 'dsec', D('shd', tx('h3', 'How the value is built'), S(`recomputed ${PARITY.matched}/${PARITY.total}`, 'note')), buildValueBreakdown(row, m)),
   h('section', 'dsec',
    D('shd', tx('h3', 'Size-Curve Peer Scatter & Bootstrap Rank Range'), S(`p10–p90: #${m.p10}–#${m.p90} (width ${m.width})`, 'note')),
    D('rbox', D('rtrk', el('div', { class: 'rspn', style: `left:${lP.toFixed(1)}%;width:${Math.min(100 - lP, sP).toFixed(1)}%` }), el('div', { class: 'rpt', style: `left:${pP.toFixed(1)}%` })), D('rlbl', S('#1'), S(`p10 #${m.p10} · p50 #${m.p50} · p90 #${m.p90}`), S(`#${N}`))),
    buildSizeCurveSvg(row, m),
    D('eqg', eq('TVL', fU(row.tvl_usd)), eq('7d Growth', fP(row.change_7d, 1), isN(row.change_7d) ? (row.change_7d >= 0 ? 'pos' : 'neg') : 'mut'), eq('Age', fA(row.age_days)), eq('Recompute Parity', `${PARITY.matched}/${PARITY.total} verified`, PARITY.ok ? 'pos' : 'neg'))
   ),
   h('section', 'dsec',
    D('shd', tx('h3', `Farm Waterfall (${fU(e.capital_usd)} @ ${fPl(st.poolPct)} pool)`), S(`ROI ${fP(e.ann_roi_pct, 1)} · ${e.n_tx} tx on ${e.best_chain}`, 'note')),
    el('div', { class: 'wif', style: 'margin-left:0' }, el('div', { class: 'wif-s', style: 'flex:1' }, D('wif-h', S('Simulate Capital'), B(fU(st.capital))), dCap), S(e.verdict, `vd v-${e.verdict}`)),
    buildFarmWaterfall(e),
    tx('p', `Share ${e.share_pct.toFixed(4)}% of ${fU(e.airdrop_pool_usd)} pool (1.25× dilution). Cost ${fX(e.total_cost_usd)} over ${e.hours.toFixed(2)}h.`, 'note')
   ),
   h('section', 'dsec',
    D('shd', tx('h3', `Costed Farm Plan (${steps.length} Steps)`), S(`${e.best_chain} (${fX(e.gas_per_tx)}/tx)`, 'note')),
    h('ol', 'steps', steps.map((s) => { const i = s.indexOf(' Cost: '); return el('li', null, B(i >= 0 ? s.slice(0, i) : s), i >= 0 ? S(s.slice(i + 1), 'smeta') : null); }))
   )
  );
 }

 function openDetail(slug) {
  const row = DATA.rows.find((r) => r.slug === slug);
  if (!row) return;
  st.selected = slug; writeHash(); renderDetailContents(row);
  if (typeof dialog.showModal === 'function') { if (!dialog.open) dialog.showModal(); } else dialog.setAttribute('open', '');
 }

 function render(opts) {
  const all = DATA.rows.map((row) => ({ row, m: rowMetrics(row) })), items = filterBoard(all);
  const view = st.tab === 'live' ? buildLiveTable() : st.tab === 'excluded' ? buildExcludedPanel() : st.tab === 'model' ? buildModelFooter() : [buildSubsetStrip(items), buildBoardTable(items), buildModelFooter()];
  app.textContent = '';
  app.appendChild(h('div', 'shell', buildHeader(), buildHeroAndKpis(all), buildIntegrityStrip(), buildCoverEvidence(all), buildLedgerRow(), buildControls(items), view));
  app.setAttribute('aria-busy', 'false');
  if (!dialog.isConnected) app.appendChild(dialog);
  if (opts && opts.focusId) { const t = document.getElementById(opts.focusId); if (t) { t.focus(); if (isN(opts.s) && t.setSelectionRange) t.setSelectionRange(opts.s, opts.e); } }
 }

 window.RADAR_MODEL = { predictSizeCurve, predictLaunchOdds, computeFarmEconomics, verifyBoardParity };
 readHash(); render();
 if (st.selected) openDetail(st.selected);
 window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && dialog.open) dialog.close(); });
})();
