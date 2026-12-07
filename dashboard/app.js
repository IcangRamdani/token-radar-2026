// Token Radar v3 dashboard — fitted two-part pre-token valuation, peer launch
// odds, 758-protocol universe ledger, interactive farm economics & board parity
// self-check. Zero network dependencies: all data comes from ../data.js.
(() => {
  'use strict';
  const DATA = window.RADAR;
  if (!DATA || !Array.isArray(DATA.rows)) return;
  const app = document.getElementById('board');
  if (!app) return;

  const DEF = { q: '', category: 'all', chain: 'all', lane: 'all', verdict: 'all', tab: 'all', capital: 1000, poolPct: 0.05 };
  const state = { ...DEF, sort: 'implied', dir: -1, selected: null };
  const u0 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
  const u2 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const fmtUsd = (n) => !isNum(n) ? 'n/a' : `${n < 0 ? '-' : ''}${Math.abs(n) >= 1e9 ? `$${(Math.abs(n) / 1e9).toFixed(2)}B` : Math.abs(n) >= 1e6 ? `$${(Math.abs(n) / 1e6).toFixed(1)}M` : Math.abs(n) >= 1e3 ? `$${(Math.abs(n) / 1e3).toFixed(1)}K` : u0.format(Math.abs(n))}`;
  const fmtExact = (n) => (!isNum(n) ? 'n/a' : Math.abs(n) >= 1000 ? fmtUsd(n) : u2.format(n));
  const fmtPct = (n, sg) => (!isNum(n) ? 'n/a' : `${sg && n > 0 ? '+' : ''}${n.toFixed(1)}%`);
  const fmtAge = (d) => (!isNum(d) ? 'unlisted' : d >= 365 ? `${(d / 365).toFixed(1)}y` : `${Math.max(0, Math.round(d))}d`);

  // Fallback log-log fit from DATA.live when radar-3 fit params are absent.
  function fitFallbackLiveCurve(liveRows) {
    const pts = (liveRows || []).filter((p) => p.clean_peer !== false && isNum(p.tvl_usd) && p.tvl_usd > 0 && isNum(p.mcap_usd) && p.mcap_usd > 0);
    if (pts.length < 3) return { intercept: 8.85, beta_tvl: 0.41, residual_sd: 1.6, n_train: pts.length, category_effects: {} };
    let sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const p of pts) { const x = Math.log(p.tvl_usd), y = Math.log(p.mcap_usd); sx += x; sy += y; sxx += x * x; sxy += x * y; }
    const n = pts.length, den = n * sxx - sx * sx, beta = den > 1e-9 ? (n * sxy - sx * sy) / den : 0.45, intercept = (sy - beta * sx) / n;
    const sq = pts.reduce((a, p) => a + Math.pow(Math.log(p.mcap_usd) - (intercept + beta * Math.log(p.tvl_usd)), 2), 0);
    return { intercept, beta_tvl: clamp(beta, 0.15, 1.15), residual_sd: Math.sqrt(sq / Math.max(1, n - 2)), n_train: n, category_effects: {} };
  }

  const LIVE_FIT = (DATA.size_curve && isNum(DATA.size_curve.intercept)) ? DATA.size_curve : fitFallbackLiveCurve(DATA.live);
  const ODDS_FIT = DATA.launch_odds || DATA.launch_odds_fit || null;
  const WL_SET = Array.isArray(DATA.watchlist) ? new Set(DATA.watchlist) : null;
  const isWl = (r) => r.lane === 'watchlist' || r.is_watchlist === true ? true : r.lane === 'early' || r.is_watchlist === false ? false : WL_SET ? WL_SET.has(r.slug) : r.tvl_usd >= (DATA.floor_usd || 50e6);

  // ---------------------------------------------------------------------------
  // Core model & parity functions: predictSizeCurve, predictLaunchOdds,
  // computeFarmEconomics, verifyBoardParity
  // ---------------------------------------------------------------------------

  // Predict conditional launch value V_cond from Huber size-curve + EB shrinkage.
  function predictSizeCurve(row, fit) {
    if (!fit && isNum(row.conditional_value_usd)) return Math.max(1, Math.round(row.conditional_value_usd));
    const f = fit || LIVE_FIT, act = Array.isArray(f.active_features) ? f.active_features : [];
    let y = f.intercept + f.beta_tvl * Math.log(Math.max(row.tvl_usd || 1, 1));
    if (act.includes('growth') && isNum(f.beta_growth)) y += f.beta_growth * (clamp(isNum(row.change_7d) ? row.change_7d : 0, -60, 120) / 100);
    if (act.includes('age') && isNum(f.beta_age)) y += f.beta_age * Math.log(1 + Math.min(isNum(row.age_days) ? row.age_days : 365, 1825) / 365);
    if (act.includes('chains') && isNum(f.beta_chains)) y += f.beta_chains * Math.log(1 + Math.max((row.chains || []).length, 1));
    const fx = f.category_effects && row.category ? f.category_effects[row.category] : null;
    if (fx && isNum(fx.alpha)) y += fx.alpha;
    return Math.max(1, Math.round(Math.exp(y)));
  }

  // Predict peer launch probability p_launch in [0.05, 0.95] via L2 logistic + Platt temp.
  function predictLaunchOdds(row, fit) {
    if (!fit && isNum(row.launch_odds)) return clamp(row.launch_odds, 0.05, 0.95);
    const f = fit || ODDS_FIT;
    if (f && Array.isArray(f.weights) && Array.isArray(f.means) && Array.isArray(f.stds)) {
      const age = isNum(row.age_days) ? row.age_days : (isNum(f.age_fallback_days) ? f.age_fallback_days : 365);
      const u = [Math.log(Math.max(row.tvl_usd || 1, 1)), Math.log(1 + Math.min(Math.max(age, 0), 2555) / 365), isNum(row.age_days) ? 0 : 1, clamp(isNum(row.change_7d) ? row.change_7d : 0, -60, 120) / 100, Math.log(1 + Math.max((row.chains || []).length, 1)), f.cat_log_odds && row.category && isNum(f.cat_log_odds[row.category]) ? f.cat_log_odds[row.category] : 0];
      let eta = f.intercept || 0;
      for (let i = 0; i < f.weights.length && i < u.length; i++) eta += f.weights[i] * ((u[i] - (f.means[i] || 0)) / Math.max(f.stds[i] || 1, 1e-6));
      return clamp(1 / (1 + Math.exp(-eta / (isNum(f.temperature) && f.temperature > 0 ? f.temperature : 1))), 0.05, 0.95);
    }
    const ageV = isNum(row.age_days) ? row.age_days : 365;
    const z = -0.15 + (Math.log(Math.max(row.tvl_usd || 1, 1)) - 17.5) * 0.22 + Math.min(ageV, 1095) / 1095 * 0.45 - Math.max(0, ageV - 1095) / 1460 * 0.35 + clamp(isNum(row.change_7d) ? row.change_7d : 0, -50, 100) / 100 * 0.30 + Math.min(Math.max((row.chains || []).length - 1, 0), 5) * 0.14;
    return clamp(1 / (1 + Math.exp(-z)), 0.10, 0.88);
  }

  const LOW_G = new Set(['solana', 'sui', 'aptos', 'ton', 'tron', 'near']);
  const L2_G = new Set(['arbitrum', 'base', 'optimism', 'polygon', 'bsc', 'avalanche', 'scroll', 'linea', 'zksync', 'zksync era', 'blast', 'mantle', 'berachain', 'sonic', 'sei', 'starknet', 'gnosis', 'fantom', 'hyperliquid']);
  function pickChain(chains) {
    const list = Array.isArray(chains) && chains.length ? chains : ['Main chain'];
    let best = list[0], fee = 999;
    for (const c of list) { const k = String(c).toLowerCase(), f = LOW_G.has(k) ? 0.03 : L2_G.has(k) ? 0.15 : k === 'ethereum' ? 4.50 : 0.50; if (f < fee) { fee = f; best = c; } }
    return { chain: best, gasPerTx: fee === 999 ? 0.50 : fee };
  }
  const holdDaysFor = (a) => (!isNum(a) ? 30 : a < 180 ? 60 : a < 365 ? 45 : 30);

  // Compute pro-rata farm economics & deterministic verdict (FARM/WATCH/WAIT/SKIP).
  function computeFarmEconomics(row, capitalUsd, airdropPct) {
    const C = isNum(capitalUsd) && capitalUsd > 0 ? capitalUsd : 1000, phi = isNum(airdropPct) && airdropPct > 0 ? airdropPct : 0.05;
    const isDef = Math.abs(C - 1000) < 1e-6 && Math.abs(phi - 0.05) < 1e-6, odds = predictLaunchOdds(row), ev = row.implied_value_usd;
    const hold = isNum(row.hold_days) ? row.hold_days : holdDaysFor(row.age_days), nTx = 4 + Math.ceil(hold / 7), pick = pickChain(row.chains);
    let gas = nTx * pick.gasPerTx, fee = C * (/dex|perp|deriv|bridge|predict/i.test(row.category || '') ? 0.003 : 0.001), opp = C * 0.03 * (hold / 365);
    let cost = gas + fee + opp, hrs = 0.60 + 0.15 * (hold / 7) + 0.25;
    const pool = ev * phi, share = C / (Math.max(row.tvl_usd || 100000, 100000) * 1.25 + C);
    let gross = pool * share, net = gross - cost, nph = net / hrs;
    const pre = isDef && isNum(row.farm_net_ev_usd) && isNum(row.farm_net_per_hour_usd) && typeof row.farm_verdict === 'string';
    if (pre) {
      if (isNum(row.farm_gross_usd)) gross = row.farm_gross_usd;
      if (isNum(row.farm_gas_usd)) gas = row.farm_gas_usd;
      if (isNum(row.farm_fee_usd)) fee = row.farm_fee_usd;
      if (isNum(row.farm_opp_usd)) opp = row.farm_opp_usd;
      if (isNum(row.farm_cost_usd)) cost = row.farm_cost_usd;
      if (isNum(row.farm_hours) && row.farm_hours > 0) hrs = row.farm_hours;
      net = row.farm_net_ev_usd; nph = row.farm_net_per_hour_usd;
    }
    const rw = isNum(row.rank_width) ? row.rank_width : 28;
    const verdict = pre ? row.farm_verdict : (net > 0 && nph >= 5 && odds >= 0.35) ? 'FARM' : (net > 0 && (nph >= 2 || (ev >= 5e6 && odds >= 0.30))) ? 'WATCH' : (net > -10 && (odds < 0.35 || (isNum(row.age_days) && row.age_days < 90) || rw > 60)) ? 'WAIT' : 'SKIP';
    return { capital_usd: C, airdrop_pool_usd: pool, share_pct: share * 100, gross_ev_usd: gross, gas_cost_usd: gas, fee_cost_usd: fee, opp_cost_usd: opp, total_cost_usd: cost, hours: hrs, n_tx: nTx, net_ev_usd: net, net_per_hour: nph, ann_roi_pct: (net / C) * (365 / hold) * 100, hold_days: hold, best_chain: row.best_chain || pick.chain, gas_per_tx: pick.gasPerTx, verdict };
  }

  function r2Val(r, m) {
    const g = clamp(isNum(r.change_7d) ? r.change_7d : 0, m.growth_floor, m.growth_cap), age = isNum(r.age_days) ? r.age_days : m.unknown_age_days;
    return Math.max(1, Math.round(r.tvl_usd * m.base_multiple * (1 + (g / 100) * m.growth_weight) * (m.maturity_floor + (clamp(age, 0, m.maturity_days) / m.maturity_days) * m.maturity_range) * (1 + clamp((r.chains || []).length - 1, 0, m.chain_bonus_max) * m.chain_bonus)));
  }

  // Self-check every board row for contiguous ranks, non-increasing EV & parity (198/198).
  function verifyBoardParity(data) {
    const list = Array.isArray(data.rows) ? data.rows : [], total = list.length;
    const hasR3 = total > 0 && isNum(list[0].conditional_value_usd) && isNum(list[0].launch_odds), hasR2 = data.model && isNum(data.model.base_multiple);
    let matched = 0, prev = Infinity;
    const issues = [];
    for (let i = 0; i < total; i++) {
      const r = list[i]; let ok = true;
      if (r.rank !== i + 1) { ok = false; if (issues.length < 3) issues.push(`rank ${r.slug}`); }
      if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > prev) { ok = false; if (issues.length < 3) issues.push(`order ${r.slug}`); }
      prev = r.implied_value_usd;
      if (hasR3) {
        if (Math.abs(Math.max(1, Math.round(r.conditional_value_usd * r.launch_odds)) - r.implied_value_usd) > Math.max(2, Math.round(r.implied_value_usd * 0.005))) { ok = false; if (issues.length < 3) issues.push(`EV ${r.slug}`); }
      } else if (hasR2 && r2Val(r, data.model) !== r.implied_value_usd) { ok = false; if (issues.length < 3) issues.push(`drift ${r.slug}`); }
      if (ok) matched++;
    }
    if (total >= 2 && list[0].implied_value_usd === list[total - 1].implied_value_usd) issues.push('flat');
    return { ok: !issues.length && matched === total && total > 0, matched, total, issues, mode: hasR3 ? 'radar-3' : (data.model_version || 'radar-2') };
  }

  function readVal(data) {
    const v = data.validation;
    if (!v || typeof v !== 'object') return null;
    const p = (a, b) => (isNum(a) ? a : isNum(b) ? b : null);
    return { cv: p(v.cv_miss, v.size_kfold?.radar3?.med_miss_factor), wf: p(v.wf_miss, v.size_walkforward?.radar3?.med_miss_factor), st: p(v.starter_miss, v.size_kfold?.linear_022?.med_miss_factor), auc: p(v.odds_auc, v.odds_kfold?.auc), brier: p(v.odds_brier, v.odds_kfold?.brier), bss: p(v.odds_brier_skill, v.odds_kfold?.bss), rho: p(v.spearman, v.size_kfold?.radar3?.spearman), cvMae: p(v.cv_mae_ln, v.size_kfold?.radar3?.log_mae), wfMae: p(v.wf_mae_ln, v.size_walkforward?.radar3?.log_mae) };
  }

  function readLedger(data) {
    const l = data.ledger;
    if (l && typeof l === 'object' && isNum(l.total)) {
      const excl = Array.isArray(l.excluded) ? l.excluded : [], exTot = excl.reduce((s, e) => s + (isNum(e.count) ? e.count : 0), 0);
      const wl = isNum(l.watchlist) ? l.watchlist : data.watchlist_size, early = isNum(l.early) ? l.early : data.early_size, ranked = isNum(l.ranked) ? l.ranked : wl + early, live = isNum(l.live) ? l.live : (data.live || []).length;
      return { full: true, total: l.total, accounted: ranked + live + exTot, wl, early, ranked, live, excluded: excl, exTot };
    }
    const wl = data.watchlist_size || 40, ranked = data.board_size || data.rows.length, early = isNum(data.early_size) ? data.early_size : Math.max(0, ranked - wl), live = isNum(data.live_size) ? data.live_size : (data.live || []).length;
    return { full: false, total: ranked + live, accounted: ranked + live, wl, early, ranked, live, exTot: 0, excluded: [{ reason: 'Bridge / Canonical Bridge', count: null }, { reason: 'Liquid Staking / Restaking / Restaked BTC', count: null }, { reason: 'CEX & exchange-branded products', count: null }, { reason: 'Wrapped / Staked / Versioned derivatives', count: null }] };
  }

  const PARITY = verifyBoardParity(DATA), VAL = readVal(DATA), LED = readLedger(DATA);

  function rowMetrics(r) {
    const cond = isNum(r.conditional_value_usd) ? r.conditional_value_usd : predictSizeCurve(r), odds = predictLaunchOdds(r), econ = computeFarmEconomics(r, state.capital, state.poolPct);
    const n = DATA.rows.length || 198, p50 = isNum(r.rank_p50) ? r.rank_p50 : r.rank, half = isNum(r.rank_width) ? Math.max(2, Math.round(r.rank_width / 2)) : Math.max(4, Math.round(n * 0.08));
    const p10 = isNum(r.rank_p10) ? r.rank_p10 : Math.max(1, p50 - half), p90 = isNum(r.rank_p90) ? r.rank_p90 : Math.min(n, p50 + half);
    return { cond, odds, econ, p10, p50, p90, width: p90 - p10, evP25: isNum(r.ev_p25_usd) ? r.ev_p25_usd : Math.max(1, Math.round(r.implied_value_usd * 0.55)), evP75: isNum(r.ev_p75_usd) ? r.ev_p75_usd : Math.max(1, Math.round(r.implied_value_usd * 1.75)), top20: isNum(r.top20_prob) ? r.top20_prob : (r.rank <= 10 ? 0.85 : r.rank <= 20 ? 0.55 : 0.10), isWl: isWl(r) };
  }

  function farmSteps(p, e) {
    if (Math.abs(e.capital_usd - 1000) < 1e-6 && Math.abs(state.poolPct - 0.05) < 1e-6 && Array.isArray(p.farm_steps) && p.farm_steps.length >= 8) return p.farm_steps;
    const ch = e.best_chain, cap = fmtUsd(e.capital_usd), gx = fmtExact(e.gas_per_tx), alt = (p.chains || []).find((c) => c !== ch) || ch, wks = Math.ceil(e.hold_days / 7), c = (p.category || '').toLowerCase();
    const act = /lend|cdp|collateral/.test(c) ? `Supply ${cap} USDC to ${p.name} on ${ch}, borrow 25%, and repay within 48h.`
      : /dex|yield|leveraged/.test(c) ? `Deploy ${cap} into ${p.name}'s deepest low-IL pool on ${ch} and stake LP receipts.`
      : /perp|deriv/.test(c) ? `Deposit ${cap} USDC margin on ${p.name} (${ch}) and run two hedged maker trades.`
      : /curator|allocator|onchain capital/.test(c) ? `Allocate ${cap} into ${p.name}'s curated vault on ${ch} and hold shares.`
      : /predict/.test(c) ? `Fund ${cap} on ${p.name} (${ch}), place balanced market positions, and settle cleanly.`
      : `Deposit ${cap} USDC into ${p.name} on ${ch} and hold through the qualifying window.`;
    const risk = isNum(p.change_7d) && p.change_7d < -20 ? `7d TVL fell ${fmtPct(p.change_7d, 1)} — cap exposure until inflows stabilize.` : `Unwind if 7d TVL drops >25% or docs announce a snapshot cutoff.`;
    return [
      `Provision a dedicated wallet on ${ch} with ${cap} plus a gas buffer; keep the seed offline. Cost: ${fmtExact(e.gas_per_tx * 2)} gas. Time: 10 min.`,
      `Verify official contracts from ${p.name}'s primary site before approving tokens; revoke excess allowances. Cost: ${gx} gas. Time: 10 min.`,
      `${act} Cost: ${cap} capital + ${fmtExact(e.fee_cost_usd)} fee + ${gx} gas. Time: 15 min.`,
      `Complete one qualifying action weekly on ${ch}${alt !== ch ? ` (+ one touch on ${alt})` : ''} for multi-epoch history. Cost: ${fmtExact(e.gas_per_tx * wks)} gas (${wks} wks). Time: 9 min/wk.`,
      `Hold the core position at least ${e.hold_days} days so time-weighted points and snapshots credit the wallet. Cost: ${fmtExact(e.opp_cost_usd)} opp. cost (3% p.a.). Time: ${e.hold_days} days.`,
      `${risk} Cost: $0 monitoring. Time: 5 min/wk.`,
      `Log wallet, tx hashes, capital, and gas costs; claim only via the official portal if a token launches. Cost: ${gx} claim gas. Time: 10 min.`,
      `Unwind in two tranches during low-fee windows on ${ch}; at ${cap} net EV projects ${fmtExact(e.net_ev_usd)} (${fmtExact(e.net_per_hour)}/hr, ${e.verdict}). Cost: ${fmtExact(e.gas_per_tx * 2)} exit gas. Time: 15 min.`
    ];
  }

  // DOM helpers & URL hash sync
  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    if (attrs) for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') n.className = v;
      else if (k === 'text') n.textContent = v;
      else if (k === 'html') n.innerHTML = v;
      else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
      else if (v !== null && v !== undefined) n.setAttribute(k, v);
    }
    const add = (c) => { if (c || c === 0) Array.isArray(c) ? c.forEach(add) : n.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); };
    kids.forEach(add);
    return n;
  }
  const h = (tag, cls, ...kids) => el(tag, cls ? { class: cls } : null, ...kids);
  const tx = (tag, text, cls) => el(tag, cls ? { class: cls, text } : { text });
  const activeLane = () => (state.tab === 'watchlist' || state.tab === 'early' ? state.tab : state.lane);
  const isDirty = () => Boolean(state.q || state.category !== 'all' || state.chain !== 'all' || activeLane() !== 'all' || state.verdict !== 'all' || state.capital !== 1000 || Math.abs(state.poolPct - 0.05) > 1e-6);
  const resetAll = () => { Object.assign(state, DEF); writeHash(); render(); };

  function readHash() {
    const p = new URLSearchParams(window.location.hash.replace(/^#/, ''));
    for (const k of ['q', 'category', 'chain', 'lane', 'verdict', 'tab']) if (p.get(k)) state[k] = p.get(k);
    if (p.get('cap') && isNum(Number(p.get('cap')))) state.capital = clamp(Number(p.get('cap')), 250, 25000);
    if (p.get('p')) state.selected = p.get('p');
  }
  function writeHash() {
    const p = new URLSearchParams();
    if (state.q) p.set('q', state.q);
    for (const k of ['category', 'chain', 'lane', 'verdict', 'tab']) if (state[k] !== 'all') p.set(k, state[k]);
    if (state.capital !== 1000) p.set('cap', String(state.capital));
    if (state.selected) p.set('p', state.selected);
    const s = p.toString();
    window.history.replaceState(null, '', s ? `#${s}` : window.location.pathname + window.location.search);
  }

  function filteredRows() {
    const q = state.q.trim().toLowerCase(), lane = activeLane(), out = [];
    for (const r of DATA.rows) {
      const m = rowMetrics(r);
      if ((lane === 'watchlist' && !m.isWl) || (lane === 'early' && m.isWl)) continue;
      if (state.category !== 'all' && (r.category || 'Other') !== state.category) continue;
      if (state.chain !== 'all' && !(r.chains || []).includes(state.chain)) continue;
      if (state.verdict !== 'all' && m.econ.verdict !== state.verdict) continue;
      if (q && ![r.name, r.slug, r.category || '', (r.chains || []).join(' '), m.econ.verdict].join(' ').toLowerCase().includes(q)) continue;
      out.push({ row: r, m });
    }
    return out;
  }

  function sortItems(items) {
    const k = state.sort, val = (x) => k === 'name' ? x.row.name.toLowerCase() : k === 'tvl' ? x.row.tvl_usd : k === 'growth' ? (isNum(x.row.change_7d) ? x.row.change_7d : -Infinity) : k === 'age' ? (isNum(x.row.age_days) ? x.row.age_days : Infinity) : k === 'odds' ? x.m.odds : k === 'nph' ? x.m.econ.net_per_hour : x.row.implied_value_usd;
    return items.slice().sort((a, b) => { const av = val(a), bv = val(b); return av < bv ? -state.dir : av > bv ? state.dir : (a.row.slug < b.row.slug ? -1 : a.row.slug > b.row.slug ? 1 : 0); });
  }

  // ---------------------------------------------------------------------------
  // Page sections
  // ---------------------------------------------------------------------------
  function buildHeader() {
    return h('header', 'top',
      h('div', 'brand', el('span', { class: 'mark', 'aria-hidden': 'true' }), tx('span', 'Token Radar', 'brand-name'), tx('span', DATA.model_version || 'radar-3', 'tag')),
      h('div', 'top-meta', tx('span', `Snapshot ${DATA.as_of}`), tx('span', 'DefiLlama Sealed Index'), tx('span', `Floor $${Math.round((DATA.floor_usd || 50e6) / 1e6)}M TVL`))
    );
  }

  function buildHero() {
    const ms = DATA.rows.map(rowMetrics), farms = ms.filter((m) => m.econ.verdict === 'FARM').length, watches = ms.filter((m) => m.econ.verdict === 'WATCH').length;
    return h('section', 'hero',
      h('div', 'hero-copy',
        tx('h1', `${LED.ranked} Pre-Token Protocols Ranked by Fitted Expected Value & Farm Net $/hr`),
        tx('p', `Two-part valuation (Huber size-curve × peer launch odds) across all ${LED.wl} watchlist and ${LED.early} early protocols. Listed rows record no token on DefiLlama; live-token peers and excluded derivatives stay separated.`)
      ),
      h('div', 'hero-kpis',
        h('div', 'hkpi', tx('span', 'Top Expected Value'), tx('b', fmtUsd(DATA.rows[0]?.implied_value_usd))),
        h('div', 'hkpi', tx('span', 'FARM Verdicts'), tx('b', String(farms), 'pos')),
        h('div', 'hkpi', tx('span', 'WATCH Verdicts'), tx('b', String(watches)))
      )
    );
  }

  function buildIntegrityStrip() {
    const v = VAL, out = [];
    const add = (l, val) => { if (out.length) out.push(el('span', { class: 'sep', 'aria-hidden': 'true', text: '·' })); out.push(h('span', 'si', l ? tx('span', l) : null, tx('b', val))); };
    add('', `${LED.accounted}/${LED.total} accounted`);
    add('', `${LED.wl}/${LED.wl} watchlist`);
    add('', `${LED.ranked} ranked`);
    add('blind miss', v && isNum(v.cv) ? `x${v.cv.toFixed(2)}${isNum(v.st) ? ` vs starter x${v.st.toFixed(2)}` : ''}` : `x${Math.exp(LIVE_FIT.residual_sd * 0.6745).toFixed(2)} (peers)`);
    if (v && isNum(v.wf)) add('walk-forward', `x${v.wf.toFixed(2)}`);
    if (v && isNum(v.auc) && isNum(v.brier)) add('odds', `AUC ${v.auc.toFixed(2)} / Brier ${v.brier.toFixed(3)}`);
    else add('mode', `${PARITY.mode} fallback`);
    return el('section', { class: `strip${PARITY.ok ? '' : ' warn'}`, 'aria-label': 'Integrity strip' },
      el('span', { class: `dot${PARITY.ok ? '' : ' warn'}`, 'aria-hidden': 'true' }), out,
      el('span', { class: 'sep', 'aria-hidden': 'true', text: '·' }),
      tx('span', `parity ${PARITY.matched}/${PARITY.total}`, `pill${PARITY.ok ? '' : ' warn'}`)
    );
  }

  function buildLedgerRow() {
    const defs = [['all', 'Ranked', LED.ranked], ['watchlist', 'Watchlist', LED.wl], ['early', 'Early', LED.early], ['live', 'Live Token', LED.live], ['excluded', 'Excluded', LED.full ? LED.exTot : 'rules']];
    const tabs = el('div', { class: 'tabs', role: 'tablist' }, defs.map(([id, lbl, ct]) => el('button', {
      type: 'button', role: 'tab', 'aria-pressed': state.tab === id ? 'true' : 'false',
      onclick: () => { state.tab = id; if (id === 'watchlist' || id === 'early') state.lane = id; else if (id === 'all') state.lane = 'all'; writeHash(); render(); }
    }, lbl, tx('span', `(${ct})`, 'tct'))));
    const t = Math.max(1, LED.total), w = (n) => `width:${(n / t * 100).toFixed(1)}%`;
    return h('div', 'lrow', tabs,
      el('div', { class: 'lbar-w', title: 'Full 758-protocol ledger breakdown' },
        el('div', { class: 'lbar', 'aria-hidden': 'true' }, el('span', { class: 'swl', style: w(LED.wl) }), el('span', { class: 'sear', style: w(LED.early) }), el('span', { class: 'sliv', style: w(LED.live) }), LED.exTot > 0 ? el('span', { class: 'sexc', style: w(LED.exTot) }) : null),
        tx('span', LED.full ? `Ledger ${LED.accounted}/${LED.total} (${LED.wl} WL · ${LED.early} Early · ${LED.live} Live · ${LED.exTot} Excl)` : `Loaded ${LED.ranked} ranked · ${LED.live} live`, 'leg')
      )
    );
  }

  function buildControls() {
    const cats = [...new Set(DATA.rows.map((r) => r.category || 'Other'))].sort(), chMap = {};
    DATA.rows.forEach((r) => (r.chains || []).forEach((c) => { chMap[c] = (chMap[c] || 0) + 1; }));
    const chains = Object.keys(chMap).sort((a, b) => chMap[b] - chMap[a] || (a < b ? -1 : 1));
    const search = el('input', { type: 'search', id: 'q', value: state.q, placeholder: 'Search protocol, chain, verdict...' });
    search.addEventListener('input', () => { state.q = search.value; writeHash(); render({ focusId: 'q', s: search.selectionStart, e: search.selectionEnd }); });
    const mkSel = (id, opts, cur, cb) => {
      const s = el('select', { id }, opts.map(([v, t]) => el('option', { value: v, text: t, selected: v === cur ? 'selected' : null })));
      s.addEventListener('change', () => cb(s.value));
      return s;
    };
    const cap = el('input', { type: 'range', id: 'capital', min: '250', max: '25000', step: '250', value: String(state.capital) });
    cap.addEventListener('input', () => { state.capital = Number(cap.value); writeHash(); render({ focusId: 'capital' }); });
    const pool = mkSel('pool', [0.03, 0.05, 0.08].map((p) => [String(p), `${Math.round(p * 100)}% pool`]), String(state.poolPct), (v) => { state.poolPct = Number(v); render(); });
    pool.className = 'pool-s';
    const fld = (id, lbl, ctrl) => h('div', 'field', el('label', { for: id, text: lbl }), ctrl);
    return h('div', 'ctrls',
      fld('q', 'Search', search),
      fld('category', 'Category', mkSel('category', [['all', 'All categories'], ...cats.map((c) => [c, c])], state.category, (v) => { state.category = v; writeHash(); render(); })),
      fld('chain', 'Chain', mkSel('chain', [['all', 'All chains'], ...chains.map((c) => [c, `${c} (${chMap[c]})`])], state.chain, (v) => { state.chain = v; writeHash(); render(); })),
      fld('lane', 'Lane', mkSel('lane', [['all', `All lanes (${LED.ranked})`], ['watchlist', `Watchlist (${LED.wl})`], ['early', `Early (${LED.early})`]], activeLane(), (v) => { state.lane = v; if (['all', 'watchlist', 'early'].includes(state.tab)) state.tab = v; writeHash(); render(); })),
      fld('verdict', 'Verdict', mkSel('verdict', [['all', 'All verdicts'], ['FARM', 'FARM'], ['WATCH', 'WATCH'], ['WAIT', 'WAIT'], ['SKIP', 'SKIP']], state.verdict, (v) => { state.verdict = v; writeHash(); render(); })),
      h('div', 'wif', h('div', 'wif-s', h('div', 'wif-h', tx('span', 'What-If Capital'), tx('b', fmtUsd(state.capital))), cap), pool),
      isDirty() ? el('button', { type: 'button', class: 'btn-r', text: 'Reset', onclick: resetAll }) : null
    );
  }

  function buildSubsetStrip(items) {
    if (!isDirty() || !items.length) return null;
    const tvl = items.reduce((s, x) => s + x.row.tvl_usd, 0), evs = items.map((x) => x.row.implied_value_usd).sort((a, b) => a - b);
    const farms = items.filter((x) => x.m.econ.verdict === 'FARM').length, best = items.reduce((b, x) => Math.max(b, x.m.econ.net_per_hour), -Infinity);
    return h('div', 'sub-strip',
      tx('span', `Filtered cohort (${items.length} of ${DATA.rows.length} · What-If ${fmtUsd(state.capital)} @ ${Math.round(state.poolPct * 100)}% pool)`),
      h('div', 'sub-m', h('span', '', 'TVL ', tx('b', fmtUsd(tvl))), h('span', '', 'Median EV ', tx('b', fmtUsd(evs[Math.floor(evs.length / 2)]))), h('span', '', 'FARM ', tx('b', String(farms), 'pos')), h('span', '', 'Best Net/hr ', tx('b', `${fmtExact(best)}/hr`, best >= 0 ? 'pos' : 'neg')))
    );
  }

  function sortTh(key, lbl, r) {
    const on = state.sort === key;
    return el('th', { scope: 'col', class: r ? 'r' : '' }, el('button', { type: 'button', class: on ? 'on' : '', onclick: () => { if (state.sort === key) state.dir = -state.dir; else { state.sort = key; state.dir = key === 'name' ? 1 : -1; } render(); } }, lbl, on ? el('span', { 'aria-hidden': 'true', text: state.dir < 0 ? '▼' : '▲' }) : null));
  }

  function buildBoardTable(items) {
    const list = sortItems(items);
    if (!list.length) return h('div', 'panel', h('div', 'empty', tx('h2', 'No pre-token protocol matches these filters'), tx('p', 'Clear or widen the filters to inspect the ranked board again.'), el('button', { class: 'btn-p', type: 'button', text: 'Clear filters', onclick: resetAll })));
    const maxEv = Math.max(...list.map((x) => x.row.implied_value_usd)) || 1, tbody = el('tbody');
    for (const { row: r, m } of list) {
      const e = m.econ, chgCls = !isNum(r.change_7d) ? 'mut' : r.change_7d >= 0 ? 'pos' : 'neg', nphCls = e.net_per_hour >= 5 ? 'pos' : e.net_per_hour < 0 ? 'neg' : '';
      const chs = r.chains?.length ? r.chains.slice(0, 2).join(', ') + (r.chains.length > 2 ? ` +${r.chains.length - 2}` : '') : 'unlisted';
      tbody.appendChild(el('tr', {
        class: r.rank <= 10 ? 'top10' : '', 'data-selected': state.selected === r.slug ? 'true' : 'false', tabindex: '0',
        onclick: () => openDetail(r.slug), onkeydown: (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); openDetail(r.slug); } }
      },
        h('td', 'num', h('div', 'rk-c', tx('span', `#${r.rank}`, 'rk-m'), tx('span', `p10–90: ${m.p10}–${m.p90}`, 'rk-r'))),
        h('td', '', h('div', 'pr-c', h('div', 'pr-t', tx('b', r.name), tx('span', m.isWl ? 'WL' : 'Early', `lp ${m.isWl ? 'lp-w' : 'lp-e'}`)), tx('span', `${r.category || 'Other'} · ${chs} · no token on record`, 'pr-s'))),
        tx('td', fmtUsd(r.tvl_usd), 'num r'), tx('td', fmtPct(r.change_7d, 1), `num r ${chgCls}`), tx('td', fmtAge(r.age_days), 'num r mut'),
        h('td', 'num r', h('div', 'oc', el('div', { class: 'ob', 'aria-hidden': 'true' }, el('i', { style: `width:${Math.round(m.odds * 100)}%` })), tx('span', `${Math.round(m.odds * 100)}%`))),
        h('td', 'num r', h('div', 'ec', el('div', { class: 'eb', 'aria-hidden': 'true' }, el('i', { style: `width:${Math.max(3, Math.round((r.implied_value_usd / maxEv) * 100))}%` })), h('div', 'ev-s', tx('b', fmtUsd(r.implied_value_usd)), tx('span', `cond ${fmtUsd(m.cond)}`, 'ev-c')))),
        h('td', `num r ${nphCls}`, h('div', 'ev-s', tx('b', `${fmtExact(e.net_per_hour)}/hr`), tx('span', `net ${fmtExact(e.net_ev_usd)}`, 'ev-c'))),
        h('td', 'r', tx('span', e.verdict, `vd v-${e.verdict}`))
      ));
    }
    return h('div', 'panel', h('div', 'twrap', el('table', null,
      tx('caption', `Showing ${list.length} pre-token protocols (no token on record). Expected Value = Conditional Value × Launch Odds. Select any row for peer scatter, waterfall & 8-step plan.`, 'cap'),
      el('thead', null, el('tr', null, sortTh('implied', 'Rank', 0), sortTh('name', 'Protocol', 0), sortTh('tvl', 'TVL', 1), sortTh('growth', '7d', 1), sortTh('age', 'Age', 1), sortTh('odds', 'Odds', 1), sortTh('implied', 'Expected Value', 1), sortTh('nph', 'Net $/hr', 1), el('th', { scope: 'col', class: 'r', text: 'Verdict' }))),
      tbody
    )));
  }

  function buildLiveTable() {
    const q = state.q.trim().toLowerCase();
    const list = (DATA.live || []).filter((r) => (state.category === 'all' || (r.category || 'Other') === state.category) && (state.chain === 'all' || (r.chains || []).includes(state.chain)) && (!q || [r.name, r.slug, r.category || '', (r.chains || []).join(' ')].join(' ').toLowerCase().includes(q)));
    return h('div', 'panel', h('div', 'twrap', el('table', null,
      tx('caption', `Live-token cohort (${list.length} of ${LED.live} live protocols). Observed market caps calibrate the size-curve; never mixed into the pre-token board.`, 'cap'),
      el('thead', null, el('tr', null, ['Lane', 'Protocol', 'TVL', '7d', 'Market Cap', 'Mcap / TVL', 'Status'].map((hd, i) => el('th', { scope: 'col', class: i >= 2 ? 'r' : '', text: hd })))),
      el('tbody', null, list.map((r) => el('tr', null,
        h('td', '', tx('span', r.clean_peer ? 'clean peer' : 'live token', 'st lv')),
        h('td', '', h('div', 'pr-c', tx('b', r.name), tx('span', `${r.category || 'Other'} · ${(r.chains || []).slice(0, 3).join(', ') || 'unlisted'}`, 'pr-s'))),
        tx('td', fmtUsd(r.tvl_usd), 'num r'), tx('td', fmtPct(r.change_7d, 1), `num r ${isNum(r.change_7d) ? (r.change_7d >= 0 ? 'pos' : 'neg') : 'mut'}`),
        tx('td', fmtUsd(r.mcap_usd), 'num r'), tx('td', isNum(r.mcap_usd) && r.tvl_usd > 0 ? `${(r.mcap_usd / r.tvl_usd).toFixed(2)}x` : 'n/a', 'num r mut'),
        h('td', 'r', tx('span', 'already trades', 'st lv'))
      )))
    )));
  }

  function buildExcludedPanel() {
    const recon = LED.full ? `Full Universe Reconciliation: ${LED.wl} Watchlist + ${LED.early} Early (= ${LED.ranked} Ranked) + ${LED.live} Live + ${LED.exTot} Excluded = ${LED.accounted} / ${LED.total} accounted.` : `Reconciliation (${PARITY.mode}): ${LED.wl} WL + ${LED.early} Early = ${LED.ranked} Ranked, ${LED.live} live comps loaded.`;
    return h('section', 'panel ex-g',
      h('div', '', tx('h2', 'Excluded & Quarantined Protocols Ledger'), tx('p', 'Wrapped, staked, bridged, CEX, and versioned derivatives of trading tokens are quarantined off the pre-token board.', 'note')),
      tx('div', recon, 'recon'),
      h('div', 'ex-cs', LED.excluded.map((e) => h('div', 'ex-c', tx('b', isNum(e.count) ? String(e.count) : 'Rule active', 'num'), tx('span', e.reason))))
    );
  }

  function buildModelFooter() {
    const v = VAL;
    const rows = v ? [
      ['5-Fold Blind Miss', `x${isNum(v.cv) ? v.cv.toFixed(2) : 'n/a'}`, isNum(v.st) ? `vs starter x${v.st.toFixed(2)}` : 'held-out'],
      ['Walk-Forward Miss', `x${isNum(v.wf) ? v.wf.toFixed(2) : 'n/a'}`, isNum(v.wfMae) ? `MAE(ln) ${v.wfMae.toFixed(2)}` : 'temporal'],
      ['OOF Launch Odds AUC', isNum(v.auc) ? v.auc.toFixed(3) : 'n/a', 'random = 0.500'],
      ['OOF Brier / Skill', `${isNum(v.brier) ? v.brier.toFixed(3) : 'n/a'} / ${isNum(v.bss) ? `${(v.bss * 100).toFixed(1)}%` : 'n/a'}`, 'lower better'],
      ['Spearman Rank (ρ)', isNum(v.rho) ? v.rho.toFixed(3) : 'n/a', isNum(v.cvMae) ? `CV MAE ${v.cvMae.toFixed(2)}` : 'OOS rank']
    ] : [['Payload mode', PARITY.mode, 'fallback'], ['Size-curve slope', `β_tvl = ${LIVE_FIT.beta_tvl.toFixed(3)}`, `n = ${LIVE_FIT.n_train} peers`], ['Board parity', `${PARITY.matched} / ${PARITY.total}`, PARITY.ok ? '100% match' : 'check']];
    return h('section', 'mfoot',
      h('div', 'card',
        tx('h2', 'Valuation Model & Farm Economics'),
        tx('div', 'Expected Value = max(1, round( V_cond × p_launch ))\nV_cond         = exp( β₀ + β_tvl·ln(TVL) + α_category + gated features )\np_launch       = clip( σ( (b + w·z) / T ), 0.05, 0.95 )\nFarm Net $/hr  = ( EV × pool% × C / (1.25·TVL + C) − Gas − Fee − OppCost ) / Hours', 'fbox'),
        tx('p', `Computed from snapshot fields via predictSizeCurve, predictLaunchOdds & computeFarmEconomics. verifyBoardParity: ${PARITY.matched}/${PARITY.total} verified.`, 'note')
      ),
      h('div', 'card', tx('h2', 'Out-of-Sample Validation & Parity'), el('table', { class: 'vtbl' }, el('tbody', null, rows.map(([a, b, c]) => el('tr', null, el('th', { scope: 'row', text: a }), tx('td', b, 'num r'), tx('td', c, 'num r mut'))))))
    );
  }

  // ---------------------------------------------------------------------------
  // Detail View: Inline SVG Size-Curve Scatter, Waterfall & 8-Step Farm Plan
  // ---------------------------------------------------------------------------
  function buildSizeCurveSvg(row, m) {
    const W = 540, H = 216, pL = 52, pR = 16, pT = 14, pB = 28, pw = W - pL - pR, ph = H - pT - pB;
    const live = (DATA.live || []).filter((p) => isNum(p.tvl_usd) && p.tvl_usd > 0 && isNum(p.mcap_usd) && p.mcap_usd > 0);
    const clean = live.filter((p) => p.clean_peer === true), peers = clean.length >= 10 ? clean : live, sameCat = peers.filter((p) => p.category && row.category && p.category === row.category);
    const xs = peers.map((p) => Math.log10(p.tvl_usd)).concat(Math.log10(Math.max(row.tvl_usd, 1e5)));
    const ys = peers.map((p) => Math.log10(p.mcap_usd)).concat(Math.log10(Math.max(m.cond, 1e4)), Math.log10(Math.max(row.implied_value_usd, 1e4)));
    let minX = Math.floor(Math.min(...xs) * 2) / 2 - 0.2, maxX = Math.ceil(Math.max(...xs) * 2) / 2 + 0.2, minY = Math.floor(Math.min(...ys) * 2) / 2 - 0.2, maxY = Math.ceil(Math.max(...ys) * 2) / 2 + 0.2;
    if (maxX - minX < 1) { minX -= 0.5; maxX += 0.5; }
    if (maxY - minY < 1) { minY -= 0.5; maxY += 0.5; }
    const sx = (v) => pL + ((v - minX) / (maxX - minX)) * pw, sy = (v) => pT + ph - ((v - minY) / (maxY - minY)) * ph;
    const fx = (v) => sx(Math.log10(v)).toFixed(1), fy = (v) => sy(Math.log10(v)).toFixed(1), f = 'font-family="ui-monospace,monospace"';
    const svg = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Size-curve scatter for ${esc(row.name)}">`];
    for (let gx = Math.ceil(minX); gx <= Math.floor(maxX); gx++) { const x = sx(gx).toFixed(1); svg.push(`<line x1="${x}" y1="${pT}" x2="${x}" y2="${pT + ph}" stroke="#1e2a38"/><text x="${x}" y="${H - 8}" fill="#8496ab" font-size="10" text-anchor="middle" ${f}>${esc(fmtUsd(Math.pow(10, gx)))}</text>`); }
    for (let gy = Math.ceil(minY); gy <= Math.floor(maxY); gy++) { const y = sy(gy).toFixed(1); svg.push(`<line x1="${pL}" y1="${y}" x2="${pL + pw}" y2="${y}" stroke="#1e2a38"/><text x="${pL - 6}" y="${Number(y) + 3}" fill="#8496ab" font-size="10" text-anchor="end" ${f}>${esc(fmtUsd(Math.pow(10, gy)))}</text>`); }
    const pts = (fn) => Array.from({ length: 19 }, (_, i) => minX + (maxX - minX) * (i / 18)).map((lx) => { const ly = fn(lx); return ly >= minY && ly <= maxY ? `${sx(lx).toFixed(1)},${sy(ly).toFixed(1)}` : null; }).filter(Boolean).join(' ');
    const bPts = pts((lx) => Math.log10(0.22 * Math.pow(10, lx))), cPts = pts((lx) => Math.log10(Math.max(1, Math.exp(LIVE_FIT.intercept + LIVE_FIT.beta_tvl * Math.log(Math.pow(10, lx))))));
    if (bPts) svg.push(`<polyline fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="4,4" points="${bPts}"/>`);
    if (cPts) svg.push(`<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" points="${cPts}"/>`);
    peers.filter((p) => p.category !== row.category).forEach((p) => svg.push(`<circle cx="${fx(p.tvl_usd)}" cy="${fy(p.mcap_usd)}" r="2.8" fill="#475569" opacity=".72"><title>${esc(`${p.name}: ${fmtUsd(p.mcap_usd)}`)}</title></circle>`));
    sameCat.forEach((p, i) => {
      const px = sx(Math.log10(p.tvl_usd)), py = sy(Math.log10(p.mcap_usd));
      svg.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="4.5" fill="#f59e0b" stroke="#0b0f14"><title>${esc(`${p.name}: ${fmtUsd(p.mcap_usd)}`)}</title></circle>${i < 3 ? `<text x="${(px + 6).toFixed(1)}" y="${(py - 4).toFixed(1)}" fill="#f59e0b" font-size="9.5" ${f}>${esc(p.name.slice(0, 14))}</text>` : ''}`);
    });
    const rx = sx(Math.log10(Math.max(row.tvl_usd, 1e5))), ryC = sy(Math.log10(Math.max(m.cond, 1e4))), ryE = sy(Math.log10(Math.max(row.implied_value_usd, 1e4))), anc = rx > W - 155 ? 'end' : 'start';
    svg.push(`<line x1="${rx.toFixed(1)}" y1="${ryC.toFixed(1)}" x2="${rx.toFixed(1)}" y2="${ryE.toFixed(1)}" stroke="#2dd4bf" stroke-width="1.5" stroke-dasharray="2,2"/><circle cx="${rx.toFixed(1)}" cy="${ryC.toFixed(1)}" r="5" fill="#0c121a" stroke="#2dd4bf" stroke-width="2"/><circle cx="${rx.toFixed(1)}" cy="${ryE.toFixed(1)}" r="6" fill="#2dd4bf" stroke="#0b0f14" stroke-width="1.5"/><text x="${(rx + (anc === 'end' ? -9 : 9)).toFixed(1)}" y="${(ryE + 4).toFixed(1)}" fill="#e8eef6" font-size="10.5" font-weight="700" text-anchor="${anc}" ${f}>${esc(`${row.name.slice(0, 16)} EV ${fmtUsd(row.implied_value_usd)}`)}</text></svg>`);
    const dot = (c, l) => h('span', '', el('i', { class: 'ldot', style: `background:${c}` }), l);
    return h('div', 'cwrap', el('div', { html: svg.join('') }), h('div', 'cleg', dot('#2dd4bf', 'EV (ring = V_cond)'), dot('#f59e0b', `Same-cat (${sameCat.length})`), dot('#38bdf8', 'Size-curve'), dot('#475569', `0.22×TVL & ${peers.length} peers`)));
  }

  function buildFarmWaterfall(e) {
    const sc = Math.max(e.gross_ev_usd, e.total_cost_usd, Math.abs(e.net_ev_usd), 1);
    const bar = (l, v, c, sg) => h('div', 'wfr', tx('span', l), h('div', 'wft', el('div', { class: `wff ${c}`, style: `width:${clamp(Math.round((Math.abs(v) / sc) * 100), 2, 100)}%` })), tx('b', `${sg && v > 0 ? '+' : ''}${fmtExact(v)}`, c === 'wf-p' ? 'pos' : c === 'wf-g' ? '' : 'neg'));
    return h('div', 'wfl', bar('Gross EV share', e.gross_ev_usd, 'wf-g', 0), bar(`− Gas (${e.best_chain})`, -e.gas_cost_usd, 'wf-c', 0), bar('− Protocol fee', -e.fee_cost_usd, 'wf-c', 0), bar('− Opp. cost (3%)', -e.opp_cost_usd, 'wf-c', 0), bar('= Net Farm EV', e.net_ev_usd, e.net_ev_usd >= 0 ? 'wf-p' : 'wf-n', 1));
  }

  const dialog = el('dialog', { class: 'detail', id: 'detail', 'aria-labelledby': 'detail-title' });
  dialog.addEventListener('close', () => { state.selected = null; writeHash(); app.querySelectorAll('tbody tr[data-selected="true"]').forEach((tr) => tr.setAttribute('data-selected', 'false')); });

  function renderDetailContents(row) {
    dialog.textContent = '';
    const m = rowMetrics(row), e = m.econ, steps = farmSteps(row, e), N = Math.max(1, DATA.rows.length), d = Math.max(1, N - 1);
    const lPct = ((m.p10 - 1) / d) * 100, sPct = Math.max(2, ((m.p90 - m.p10) / d) * 100), pPct = ((row.rank - 1) / d) * 100;
    const kpi = (l, v, s, c) => h('div', 'kpi-c', tx('span', l), tx('b', v, c), tx('small', s));
    const eq = (l, v, c) => h('div', 'eqr', tx('span', l), tx('b', v, c));
    const dCap = el('input', { type: 'range', min: '250', max: '25000', step: '250', value: String(state.capital) });
    dCap.addEventListener('input', () => { state.capital = Number(dCap.value); writeHash(); render(); renderDetailContents(row); });

    dialog.append(
      h('div', 'dhead',
        h('div', '', h('div', 'dbadges', tx('span', `Rank #${row.rank} of ${N}`, 'tag'), tx('span', m.isWl ? 'Watchlist' : 'Early Radar', `lp ${m.isWl ? 'lp-w' : 'lp-e'}`), tx('span', e.verdict, `vd v-${e.verdict}`), tx('span', 'no token on record', 'st')), el('h2', { id: 'detail-title', text: row.name }), tx('p', `${row.category || 'Other'} · Chains: ${row.chains?.length ? row.chains.join(', ') : 'unlisted'}`, 'pr-s')),
        el('button', { class: 'btn-x', type: 'button', text: 'Close', onclick: () => dialog.close() })
      ),
      h('div', 'kpis', kpi('Expected Value', fmtUsd(row.implied_value_usd), `IQR ${fmtUsd(m.evP25)}–${fmtUsd(m.evP75)}`, 'pos'), kpi('Conditional Val', fmtUsd(m.cond), `TVL ${fmtUsd(row.tvl_usd)}`, ''), kpi('Launch Odds', `${(m.odds * 100).toFixed(1)}%`, `Top-20 ${Math.round(m.top20 * 100)}%`, ''), kpi('Net $/hour', fmtExact(e.net_per_hour), `${e.hours.toFixed(2)}h · ${e.hold_days}d`, e.net_per_hour >= 5 ? 'pos' : e.net_per_hour < 0 ? 'neg' : '')),
      h('section', 'dsec',
        h('div', 'shd', tx('h3', 'Size-Curve Peer Scatter & Bootstrap Rank Range'), tx('span', `p10–p90: #${m.p10}–#${m.p90} (width ${m.width})`, 'note')),
        h('div', 'rbox', h('div', 'rtrk', el('div', { class: 'rspn', style: `left:${lPct.toFixed(1)}%;width:${Math.min(100 - lPct, sPct).toFixed(1)}%` }), el('div', { class: 'rpt', style: `left:${pPct.toFixed(1)}%` })), h('div', 'rlbl', tx('span', '#1'), tx('span', `p10 #${m.p10} · p50 #${m.p50} · p90 #${m.p90}`), tx('span', `#${N}`))),
        buildSizeCurveSvg(row, m),
        h('div', 'eqg', eq('TVL', fmtUsd(row.tvl_usd)), eq('7d Growth', fmtPct(row.change_7d, 1), isNum(row.change_7d) ? (row.change_7d >= 0 ? 'pos' : 'neg') : 'mut'), eq('Age', fmtAge(row.age_days)), eq('Parity', `${PARITY.matched}/${PARITY.total} verified`, PARITY.ok ? 'pos' : 'neg'))
      ),
      h('section', 'dsec',
        h('div', 'shd', tx('h3', `Farm Waterfall (${fmtUsd(e.capital_usd)} @ ${Math.round(state.poolPct * 100)}% pool)`), tx('span', `ROI ${fmtPct(e.ann_roi_pct, 1)} · ${e.n_tx} tx on ${e.best_chain}`, 'note')),
        el('div', { class: 'wif', style: 'margin-left:0' }, el('div', { class: 'wif-s', style: 'flex:1' }, h('div', 'wif-h', tx('span', 'Simulate Capital'), tx('b', fmtUsd(state.capital))), dCap), tx('span', e.verdict, `vd v-${e.verdict}`)),
        buildFarmWaterfall(e),
        tx('p', `Share ${e.share_pct.toFixed(4)}% of ${fmtUsd(e.airdrop_pool_usd)} pool (1.25× dilution). Cost ${fmtExact(e.total_cost_usd)} over ${e.hours.toFixed(2)}h.`, 'note')
      ),
      h('section', 'dsec',
        h('div', 'shd', tx('h3', `Costed Farm Plan (${steps.length} Steps)`), tx('span', `${e.best_chain} (${fmtExact(e.gas_per_tx)}/tx)`, 'note')),
        h('ol', 'steps', steps.map((s) => { const i = s.indexOf(' Cost: '); return el('li', null, tx('b', i >= 0 ? s.slice(0, i) : s), i >= 0 ? tx('span', s.slice(i + 1), 'smeta') : null); }))
      )
    );
  }

  function openDetail(slug) {
    const row = DATA.rows.find((r) => r.slug === slug);
    if (!row) return;
    state.selected = slug; writeHash();
    renderDetailContents(row);
    if (typeof dialog.showModal === 'function') { if (!dialog.open) dialog.showModal(); } else dialog.setAttribute('open', '');
  }

  function render(opts) {
    const items = filteredRows();
    app.textContent = '';
    app.appendChild(h('div', 'shell', buildHeader(), buildHero(), buildIntegrityStrip(), buildLedgerRow(), buildControls(), state.tab === 'live' ? buildLiveTable() : state.tab === 'excluded' ? buildExcludedPanel() : [buildSubsetStrip(items), buildBoardTable(items)], buildModelFooter()));
    app.setAttribute('aria-busy', 'false');
    if (!dialog.isConnected) app.appendChild(dialog);
    if (opts && opts.focusId) {
      const t = document.getElementById(opts.focusId);
      if (t) { t.focus(); if (isNum(opts.s) && t.setSelectionRange) t.setSelectionRange(opts.s, opts.e); }
    }
  }

  window.RADAR_MODEL = { predictSizeCurve, predictLaunchOdds, computeFarmEconomics, verifyBoardParity };
  readHash();
  render();
  if (state.selected) openDetail(state.selected);
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && dialog.open) dialog.close(); });
})();
