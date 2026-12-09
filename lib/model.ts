// Token Radar model v3 (radar-3): one sealed snapshot in, one ranked board out.
//
// Full-universe audit accounts for every protocol in the snapshot (758 total:
// 40 watchlist + 158 early radar = 198 ranked rows with no token on record,
// plus non-CEX live-token protocols set aside and explicitly itemized
// exclusions). A protocol is pre-token when its record carries no token on
// record (no market cap, no CoinGecko id, no symbol); live-token protocols are
// kept apart and used only as empirical market peers, never mixed into the
// ranked board.
//
// Implied value follows strictly from deterministic out-of-sample-validated
// statistical fits on the snapshot's own figures — zero hardcoded protocol
// names or slugs:
//
//   1. Size-Curve (Huber IRLS + L2 Ridge + Empirical Bayes Category Shrinkage):
//        ln(mcap) ~ beta_0 + beta_tvl * ln(TVL) + [dual-OOS-gated features]
//        category alpha_k = clamp((n_k / (n_k + m_0)) * median_res_k, -2, +2)
//        V_cond = exp(y_hat_0 + alpha_k)
//
//   2. Peer Launch Odds (L2-Regularized Logistic Regression + OOF Platt T):
//        features: ln(TVL), ln(1+age/365), listed_at_missing, 7d growth,
//                  ln(1+chains), smoothed category log-odds
//        p_launch = clamp(sigmoid(logit / T), 0.05, 0.95)
//
//   3. Expected Implied Value:
//        implied_value_usd = max(1, round(V_cond * p_launch))
//
//   4. Uncertainty & Farm Economics:
//        - Pairs bootstrap (B = 200, Mulberry32 fixed seed) -> rank_p10/50/90,
//          rank_width, top20_prob, ev_p25_usd, ev_p75_usd.
//        - Chain-aware farm economics ($7,500 default capital, 7.5% airdrop pool,
//          1.25x sybil dilution, lowest-gas chain routing, category fees, 3% p.a.
//          opportunity cost) -> net EV, net $/hour, verdict (FARM/MARGINAL/WATCH/WAIT/SKIP),
//          and 8 concrete costed farm steps per row.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export interface ModelConstants {
  base_multiple: number;
  growth_weight: number;
  growth_floor: number;
  growth_cap: number;
  maturity_floor: number;
  maturity_range: number;
  maturity_days: number;
  unknown_age_days: number;
  chain_bonus: number;
  chain_bonus_max: number;
  default_capital_usd: number;
  airdrop_pool_pct: number;
  sybil_dilution: number;
  opp_cost_rate: number;
}

export const MODEL: ModelConstants = {
  base_multiple: 0.22,
  growth_weight: 0.7,
  growth_floor: -80,
  growth_cap: 150,
  maturity_floor: 0.55,
  maturity_range: 0.45,
  maturity_days: 1460,
  unknown_age_days: 365,
  chain_bonus: 0.02,
  chain_bonus_max: 4,
  default_capital_usd: 7500,
  airdrop_pool_pct: 0.075,
  sybil_dilution: 1.25,
  opp_cost_rate: 0.03,
};

export const MODEL_VERSION = 'radar-3';

/** No cap on early rows: the board ranks every rankable pre-token protocol. */
export const EARLY_ROWS = 10000;

/** Carry all non-CEX live-token peers for full ledger parity and size-curve scatter plots. */
export const LIVE_ROWS = 10000;

export const DEFAULT_CAPITAL_USD = 7500;
export const AIRDROP_POOL_PCT = 0.075;
export const SYBIL_DILUTION = 1.25;
export const OPP_COST_RATE = 0.03;

export type SecondaryFeature = 'growth' | 'age' | 'chains';
export type Verdict = 'FARM' | 'MARGINAL' | 'WATCH' | 'WAIT' | 'SKIP';

export interface SizeCurveFit {
  intercept: number;
  beta_tvl: number;
  beta_growth: number;
  beta_age: number;
  beta_chains: number;
  beta_extra?: number;
  active_features: SecondaryFeature[];
  lambda_feat: number;
  huber_delta: number;
  shrinkage_m0: number;
  residual_sd: number;
  residual_mad: number;
  n_train: number;
  category_effects: Record<string, { n: number; raw_median: number; alpha: number; mult: number }>;
}

export interface LaunchOddsFit {
  intercept: number;
  weights: number[]; // [tvl, age, age_miss, chg, chains, cat_log_odds]
  means: number[];
  stds: number[];
  age_fallback_days: number;
  base_rate: number;
  cat_smoothing_m: number;
  cat_log_odds: Record<string, number>;
  temperature: number;
  lambda_l2: number;
  n_train: number;
  n_live: number;
}

export interface OOSMetrics {
  n: number;
  med_miss_factor: number;
  log_mae: number;
  log_rmse: number;
  hit_2x: number;
  hit_3x: number;
  spearman: number;
}

export interface OddsOOSMetrics {
  n: number;
  auc: number;
  brier: number;
  brier_base: number;
  bss: number;
  ece: number;
}

export interface AblationEntry {
  feature: string;
  kept: boolean;
  kfold_delta_mae: number;
  wf_delta_mae: number;
  kfold_delta_miss: number;
  wf_delta_miss: number;
}

export interface OddsAblationEntry {
  feature: string;
  kept: boolean;
  oof_delta_auc: number;
  oof_delta_brier: number;
  wf_delta_auc: number;
  wf_delta_brier: number;
}

export interface RangeHonestyReport {
  wf_n: number;
  p25_p75_wf: number;
  p10_p90_wf: number;
  kf_n: number;
  p25_p75_kf: number;
  p10_p90_kf: number;
}

export interface GiantEntry {
  slug: string;
  name: string;
  tvl_usd: number;
  reason: string;
}

export interface ValidationReport {
  cv_miss: number;
  wf_miss: number;
  starter_miss: number;
  linear_cv_miss: number;
  linear_wf_miss: number;
  loocv_miss: number;
  odds_auc: number;
  odds_brier: number;
  odds_brier_skill: number;
  odds_ece: number;
  spearman: number;
  cv_mae_ln: number;
  wf_mae_ln: number;
  size_kfold: { radar3: OOSMetrics; linear_022: OOSMetrics; starter_r1: OOSMetrics };
  size_loocv: { radar3: OOSMetrics; linear_022: OOSMetrics };
  size_walkforward: { radar3: OOSMetrics; linear_022: OOSMetrics; starter_r1: OOSMetrics };
  odds_kfold: OddsOOSMetrics;
  odds_walkforward: OddsOOSMetrics;
  ablation: AblationEntry[];
  odds_ablation: OddsAblationEntry[];
  range_honesty: RangeHonestyReport;
  wf_undated_train_count: number;
}

export interface ExcludedBucket {
  reason: string;
  count: number;
}

export interface UniverseLedger {
  total: number;
  watchlist: number;
  early: number;
  ranked: number;
  live: number;
  live_clean: number;
  live_other: number;
  excluded_total: number;
  excluded: ExcludedBucket[];
}

export interface BootstrapRankStats {
  rank_p10: number;
  rank_p50: number;
  rank_p90: number;
  rank_width: number;
  top20_prob: number;
  ev_p25: number;
  ev_p75: number;
}

export interface FarmEconomics {
  capital_usd: number;
  airdrop_pool_usd: number;
  share_pct: number;
  gross_ev_usd: number;
  gas_cost_usd: number;
  gas_per_tx_usd: number;
  n_tx: number;
  fee_cost_usd: number;
  opp_cost_usd: number;
  total_cost_usd: number;
  hours: number;
  net_ev_usd: number;
  net_per_hour: number;
  ann_roi_pct: number;
  hold_days: number;
  best_chain: string;
  verdict: Verdict;
}

export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  lane: 'watchlist' | 'early';
  age_days: number | null;
  implied_value_usd: number;
  conditional_value_usd: number;
  launch_odds: number;
  ev_p25_usd: number;
  ev_p75_usd: number;
  rank_p10: number;
  rank_p50: number;
  rank_p90: number;
  rank_width: number;
  top20_prob: number;
  farm_net_ev_usd: number;
  farm_net_per_hour_usd: number;
  farm_verdict: Verdict;
  farm_gross_usd: number;
  farm_cost_usd: number;
  farm_hours: number;
  model: {
    version: string;
    base_multiple: number;
    growth_pct: number;
    growth_multiplier: number;
    maturity_multiplier: number;
    chain_multiplier: number;
    category_multiplier: number;
    category_alpha: number;
    conditional_value_usd: number;
    cond_p25_usd: number;
    cond_p75_usd: number;
    launch_odds: number;
    age_days: number | null;
    best_chain: string;
    hold_days: number;
    farm_gas_usd: number;
    farm_fee_usd: number;
    farm_opp_usd: number;
  };
  farm_steps: string[];
}

export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  age_days: number | null;
  lane: 'watchlist' | 'early';
  implied_value_usd: number;
  conditional_value_usd: number;
  cond_p25_usd: number;
  cond_p75_usd: number;
  launch_odds: number;
  ev_p25_usd: number;
  ev_p75_usd: number;
  rank_p10: number;
  rank_p50: number;
  rank_p90: number;
  rank_width: number;
  top20_prob: number;
  cat_mult: number;
  growth_multiplier: number;
  maturity_multiplier: number;
  farm_net_ev_usd: number;
  farm_net_per_hour_usd: number;
  farm_verdict: Verdict;
  farm_gross_usd: number;
  farm_cost_usd: number;
  farm_gas_usd: number;
  farm_fee_usd: number;
  farm_opp_usd: number;
  farm_hours: number;
  hold_days: number;
  best_chain: string;
  farm_steps: string[];
}

export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
  clean_peer: boolean;
}

export interface ParityReport {
  ok: boolean;
  checked: number;
  total: number;
  mismatches: string[];
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model: ModelConstants;
  model_version: string;
  size_curve: SizeCurveFit;
  launch_odds: LaunchOddsFit;
  launch_odds_fit: LaunchOddsFit;
  validation: ValidationReport;
  ledger: UniverseLedger;
  giants: GiantEntry[];
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  rows: RadarRow[];
  live: LiveRow[];
}

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

// ------------------------------------------------------------------ 1. Math & LinAlg

const DAY_MS = 86_400_000;

function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const round2 = (n: number): number => Math.round(n * 100) / 100;
const round3 = (n: number): number => Math.round(n * 1e3) / 1e3;
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const cmpSlug = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

export function median(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const a = values.slice().sort((x, y) => x - y);
  const m = Math.floor(a.length / 2);
  return a.length % 2 === 1 ? a[m]! : 0.5 * (a[m - 1]! + a[m]!);
}

export function mad(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const m = median(values);
  return 1.4826 * median(values.map((v) => Math.abs(v - m)));
}

export function quantile(sortedAsc: readonly number[], q: number): number {
  if (sortedAsc.length === 0) return 0;
  if (sortedAsc.length === 1) return sortedAsc[0]!;
  const pos = clamp(q, 0, 1) * (sortedAsc.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sortedAsc[lo]!;
  return sortedAsc[lo]! + (pos - lo) * (sortedAsc[hi]! - sortedAsc[lo]!);
}

function averageRanks(values: readonly number[]): number[] {
  const n = values.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => values[a]! - values[b]!);
  const ranks = new Array<number>(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && values[idx[j + 1]!] === values[idx[i]!]) j++;
    const avg = 0.5 * (i + 1 + j + 1);
    for (let k = i; k <= j; k++) ranks[idx[k]!] = avg;
    i = j + 1;
  }
  return ranks;
}

export function spearmanCorr(x: readonly number[], y: readonly number[]): number {
  const n = Math.min(x.length, y.length);
  if (n < 2) return 0;
  const rx = averageRanks(x.slice(0, n));
  const ry = averageRanks(y.slice(0, n));
  const mx = rx.reduce((a, b) => a + b, 0) / n;
  const my = ry.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const a = rx[i]! - mx;
    const b = ry[i]! - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  const den = Math.sqrt(dx * dy);
  return den > 1e-12 ? num / den : 0;
}

/** Gaussian elimination with partial pivoting and diagonal guard for small dense systems (p <= 8). */
export function solveLinearSystem(A: readonly (readonly number[])[], b: readonly number[]): number[] {
  const n = b.length;
  const M: number[][] = Array.from({ length: n }, (_, i) => [...A[i]!, b[i]!]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    let best = Math.abs(M[col]![col]!);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(M[r]![col]!);
      if (val > best) {
        best = val;
        piv = r;
      }
    }
    if (piv !== col) {
      const tmp = M[col]!;
      M[col] = M[piv]!;
      M[piv] = tmp;
    }
    const diag = Math.abs(M[col]![col]!) < 1e-12 ? (M[col]![col]! < 0 ? -1e-12 : 1e-12) : M[col]![col]!;
    for (let j = col; j <= n; j++) M[col]![j] = M[col]![j]! / diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r]![col]!;
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) M[r]![j] = M[r]![j]! - factor * M[col]![j]!;
    }
  }
  return M.map((row) => row[n]!);
}

function fnv1a32(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** Deterministic PRNG (Mulberry32) for reproducible bootstrap rank intervals. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

// ------------------------------------------------------------------ 2. Universe Classification

const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
// The watchlist's own exclusion rule, applied consistently across the board:
// wrapped, staked, bridged, or CEX products of tokens that already trade are
// not independent pre-token launches, however large their TVL is.
const EXCLUDED_CATEGORIES = new Set([
  'CEX',
  'Bridge',
  'Canonical Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
]);
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;

export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p)
    && p.tvl_usd > 0
    && !EXCLUDED_CATEGORIES.has(p.category ?? '')
    && !VERSIONED.test(p.name)
    && !WRAPPED_WORD.test(p.name)
    && !EXCHANGE_PREFIX.test(p.name);
}

/** Clean live-token market peers (mcap > 0, tvl > 0, non-excluded category, non-versioned). */
export function isCleanLivePeer(p: SnapshotProtocol): boolean {
  return !isPreToken(p)
    && p.mcap_usd !== null
    && p.mcap_usd > 0
    && p.tvl_usd > 0
    && !EXCLUDED_CATEGORIES.has(p.category ?? '')
    && !VERSIONED.test(p.name);
}

/** Rankable-domain universe for launch-odds classification (clean live + rankable pre-token). */
export function isOddsUniverse(p: SnapshotProtocol): boolean {
  return p.tvl_usd > 0
    && !EXCLUDED_CATEGORIES.has(p.category ?? '')
    && !VERSIONED.test(p.name)
    && !WRAPPED_WORD.test(p.name)
    && !EXCHANGE_PREFIX.test(p.name);
}

export interface UniversePartition {
  watchlist: SnapshotProtocol[];
  early: SnapshotProtocol[];
  ranked: SnapshotProtocol[];
  liveNonCex: SnapshotProtocol[];
  cleanLive: SnapshotProtocol[];
  oddsPool: SnapshotProtocol[];
  ledger: UniverseLedger;
  giants: GiantEntry[];
}

export function classifyUniverse(snapshot: Snapshot): UniversePartition {
  const wlSet = new Set(snapshot.watchlist);
  const watchlist: SnapshotProtocol[] = [];
  const earlyAll: SnapshotProtocol[] = [];
  const liveNonCex: SnapshotProtocol[] = [];
  const cleanLive: SnapshotProtocol[] = [];
  const oddsPool: SnapshotProtocol[] = [];
  const excludedCounts = new Map<string, number>();
  const excludedEntries: GiantEntry[] = [];

  const bumpExcluded = (reason: string, p?: SnapshotProtocol): void => {
    excludedCounts.set(reason, (excludedCounts.get(reason) ?? 0) + 1);
    if (p !== undefined) {
      excludedEntries.push({
        slug: p.slug,
        name: p.name,
        tvl_usd: p.tvl_usd,
        reason,
      });
    }
  };

  for (const p of snapshot.protocols) {
    if (isOddsUniverse(p)) oddsPool.push(p);
    if (isCleanLivePeer(p)) cleanLive.push(p);

    if (wlSet.has(p.slug)) {
      watchlist.push(p);
    } else if (isRankable(p)) {
      earlyAll.push(p);
    } else if (!isPreToken(p) && p.category !== 'CEX') {
      liveNonCex.push(p);
    } else {
      if (p.category === 'CEX') bumpExcluded('CEX (exchange custody)', p);
      else if (EXCLUDED_CATEGORIES.has(p.category ?? '')) bumpExcluded(`Excluded category: ${p.category}`, p);
      else if (VERSIONED.test(p.name)) bumpExcluded('Versioned deployment', p);
      else if (WRAPPED_WORD.test(p.name)) bumpExcluded('Wrapped or staked product', p);
      else if (EXCHANGE_PREFIX.test(p.name)) bumpExcluded('Exchange-branded product', p);
      else if (p.tvl_usd <= 0) bumpExcluded('Zero TVL', p);
      else bumpExcluded('Other excluded', p);
    }
  }

  earlyAll.sort((a, b) => b.tvl_usd - a.tvl_usd || cmpSlug(a.slug, b.slug));
  const early = earlyAll.slice(0, EARLY_ROWS);
  if (earlyAll.length > early.length) {
    for (const p of earlyAll.slice(EARLY_ROWS)) {
      bumpExcluded('Below early row cap', p);
    }
  }

  const ranked = [...watchlist, ...early];
  const excluded: ExcludedBucket[] = [...excludedCounts.entries()]
    .map(([reason, count]) => ({ reason, count }))
    .sort((a, b) => b.count - a.count || cmpSlug(a.reason, b.reason));
  const excludedTotal = excluded.reduce((acc, b) => acc + b.count, 0);
  const giants: GiantEntry[] = excludedEntries
    .slice()
    .sort((a, b) => b.tvl_usd - a.tvl_usd || cmpSlug(a.slug, b.slug))
    .slice(0, 6);

  const ledger: UniverseLedger = {
    total: snapshot.protocols.length,
    watchlist: watchlist.length,
    early: early.length,
    ranked: ranked.length,
    live: liveNonCex.length,
    live_clean: cleanLive.length,
    live_other: Math.max(0, liveNonCex.length - cleanLive.length),
    excluded_total: excludedTotal,
    excluded,
  };

  return { watchlist, early, ranked, liveNonCex, cleanLive, oddsPool, ledger, giants };
}

// ------------------------------------------------------------------ 3. Size-Curve (Huber IRLS + EB Shrinkage)

export type ExtraFeatureFn = (p: SnapshotProtocol) => number;

export interface SizeCurveConfig {
  active_features: SecondaryFeature[];
  lambda_feat: number;
  shrinkage_m0: number;
  use_category?: boolean;
  extra_feature?: ExtraFeatureFn;
}

function sizeFeatures(
  p: SnapshotProtocol,
  asOf: string,
  active: readonly SecondaryFeature[],
  extraFeature?: ExtraFeatureFn,
): number[] {
  const age = ageDays(asOf, p.listed_at);
  const x: number[] = [1, Math.log(Math.max(p.tvl_usd, 1))];
  if (active.includes('growth')) x.push(clamp(finite(p.change_7d, 0), -60, 120) / 100);
  if (active.includes('age')) x.push(Math.log(1 + Math.min(age ?? 365, 1825) / 365));
  if (active.includes('chains')) x.push(Math.log(1 + Math.max(p.chains.length, 1)));
  if (extraFeature !== undefined) x.push(extraFeature(p));
  return x;
}

export function fitSizeCurve(
  cleanLive: readonly SnapshotProtocol[],
  asOf: string,
  cfg: SizeCurveConfig,
): SizeCurveFit {
  const active = cfg.active_features.slice();
  const lambda = cfg.lambda_feat;
  const m0 = cfg.shrinkage_m0;
  const useCategory = cfg.use_category ?? true;
  const extraFeature = cfg.extra_feature;
  const n = cleanLive.length;
  const X = cleanLive.map((p) => sizeFeatures(p, asOf, active, extraFeature));
  const y = cleanLive.map((p) => Math.log(Math.max(p.mcap_usd ?? 1, 1)));
  const d = X.length > 0 ? X[0]!.length : 2;

  const ridgeSolve = (weights: readonly number[]): number[] => {
    const XtWX: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
    const XtWy = new Array<number>(d).fill(0);
    for (let i = 0; i < n; i++) {
      const wi = weights[i]!;
      const xi = X[i]!;
      const yi = y[i]!;
      for (let j = 0; j < d; j++) {
        const wxi = wi * xi[j]!;
        XtWy[j] = XtWy[j]! + wxi * yi;
        for (let k = 0; k < d; k++) {
          XtWX[j]![k] = XtWX[j]![k]! + wxi * xi[k]!;
        }
      }
    }
    XtWX[0]![0] = XtWX[0]![0]! + 1e-6;
    for (let j = 1; j < d; j++) XtWX[j]![j] = XtWX[j]![j]! + Math.max(lambda, 1e-3);
    return solveLinearSystem(XtWX, XtWy);
  };

  let beta = n > 0 ? ridgeSolve(new Array<number>(n).fill(1)) : new Array<number>(d).fill(0);
  const residualsOf = (b: readonly number[]): number[] =>
    y.map((yi, i) => {
      let pred = 0;
      const xi = X[i]!;
      for (let j = 0; j < d; j++) pred += xi[j]! * b[j]!;
      return yi - pred;
    });

  const initRes = residualsOf(beta);
  const initMad = mad(initRes);
  const delta = Math.max(0.5, 1.345 * (initMad > 1e-6 ? initMad : 1.0));

  for (let iter = 0; iter < 25; iter++) {
    const res = residualsOf(beta);
    const w = res.map((r) => Math.min(1, delta / Math.max(Math.abs(r), 1e-9)));
    const next = ridgeSolve(w);
    let sqDiff = 0;
    for (let j = 0; j < d; j++) sqDiff += (next[j]! - beta[j]!) ** 2;
    beta = next;
    if (Math.sqrt(sqDiff) < 1e-7) break;
  }

  const stage1Res = residualsOf(beta);
  const categoryEffects: Record<string, { n: number; raw_median: number; alpha: number; mult: number }> = {};
  if (useCategory) {
    const buckets = new Map<string, number[]>();
    for (let i = 0; i < n; i++) {
      const cat = cleanLive[i]!.category;
      if (cat === null) continue;
      let arr = buckets.get(cat);
      if (arr === undefined) {
        arr = [];
        buckets.set(cat, arr);
      }
      arr.push(stage1Res[i]!);
    }
    for (const cat of [...buckets.keys()].sort(cmpSlug)) {
      const arr = buckets.get(cat)!;
      const rawMed = median(arr);
      const alpha = clamp((arr.length / (arr.length + m0)) * rawMed, -2.0, 2.0);
      categoryEffects[cat] = {
        n: arr.length,
        raw_median: round4(rawMed),
        alpha: round4(alpha),
        mult: round4(Math.exp(alpha)),
      };
    }
  }

  // Final residuals after category calibration
  const finalRes = stage1Res.map((r, i) => {
    const cat = cleanLive[i]!.category;
    const alpha = cat !== null ? (categoryEffects[cat]?.alpha ?? 0) : 0;
    return r - alpha;
  });
  const resMean = finalRes.length > 0 ? finalRes.reduce((a, b) => a + b, 0) / finalRes.length : 0;
  const resVar = finalRes.length > 1
    ? finalRes.reduce((a, r) => a + (r - resMean) ** 2, 0) / (finalRes.length - 1)
    : 1.0;

  let idx = 2;
  const betaGrowth = active.includes('growth') ? beta[idx++]! : 0;
  const betaAge = active.includes('age') ? beta[idx++]! : 0;
  const betaChains = active.includes('chains') ? beta[idx++]! : 0;
  const betaExtra = extraFeature !== undefined ? beta[idx++]! : undefined;

  return {
    intercept: round4(beta[0] ?? 0),
    beta_tvl: round4(beta[1] ?? 0),
    beta_growth: round4(betaGrowth),
    beta_age: round4(betaAge),
    beta_chains: round4(betaChains),
    ...(betaExtra !== undefined ? { beta_extra: round4(betaExtra) } : {}),
    active_features: active,
    lambda_feat: lambda,
    huber_delta: round4(delta),
    shrinkage_m0: m0,
    residual_sd: round4(Math.sqrt(resVar)),
    residual_mad: round4(mad(finalRes)),
    n_train: n,
    category_effects: categoryEffects,
  };
}

export interface SizePrediction {
  log_cond: number;
  conditional_value_usd: number;
  cond_p25_usd: number;
  cond_p75_usd: number;
  cat_alpha: number;
  cat_mult: number;
  growth_mult: number;
  age_mult: number;
  chain_mult: number;
}

export function predictSizeCurve(
  p: Pick<SnapshotProtocol, 'tvl_usd' | 'change_7d' | 'listed_at' | 'chains' | 'category'>,
  asOf: string,
  fit: SizeCurveFit,
  extraValue?: number,
): SizePrediction {
  const age = ageDays(asOf, p.listed_at);
  const xTvl = Math.log(Math.max(p.tvl_usd, 1));
  const xGrowth = clamp(finite(p.change_7d, 0), -60, 120) / 100;
  const xAge = Math.log(1 + Math.min(age ?? 365, 1825) / 365);
  const xChains = Math.log(1 + Math.max(p.chains.length, 1));

  const growthTerm = fit.beta_growth * xGrowth;
  const ageTerm = fit.beta_age * xAge;
  const chainTerm = fit.beta_chains * xChains;
  const extraTerm = fit.beta_extra !== undefined && extraValue !== undefined ? fit.beta_extra * extraValue : 0;

  const y0 = fit.intercept + fit.beta_tvl * xTvl + growthTerm + ageTerm + chainTerm + extraTerm;
  const catAlpha = p.category !== null ? (fit.category_effects[p.category]?.alpha ?? 0) : 0;
  const yHat = y0 + catAlpha;
  const halfIqr = 0.6745 * fit.residual_sd;

  return {
    log_cond: yHat,
    conditional_value_usd: Math.max(1, Math.round(Math.exp(yHat))),
    cond_p25_usd: Math.max(1, Math.round(Math.exp(yHat - halfIqr))),
    cond_p75_usd: Math.max(1, Math.round(Math.exp(yHat + halfIqr))),
    cat_alpha: round4(catAlpha),
    cat_mult: round4(Math.exp(catAlpha)),
    growth_mult: round4(Math.exp(growthTerm)),
    age_mult: round4(Math.exp(ageTerm)),
    chain_mult: round4(Math.exp(chainTerm)),
  };
}

// ------------------------------------------------------------------ 4. Peer Launch Odds (Logistic IRLS + Platt T)

export interface LaunchOddsConfig {
  lambda_l2: number;
  cat_smoothing_m?: number;
  temperature?: number;
  extra_feature?: ExtraFeatureFn;
}

export function fitLaunchOdds(
  oddsPool: readonly SnapshotProtocol[],
  asOf: string,
  cfg: LaunchOddsConfig,
): LaunchOddsFit {
  const N = oddsPool.length;
  const lambda2 = cfg.lambda_l2;
  const mCat = cfg.cat_smoothing_m ?? 10;
  const extraFeature = cfg.extra_feature;
  const y = oddsPool.map((p) => (isPreToken(p) ? 0 : 1));
  const nLive = y.reduce((a, b) => a + b, 0);
  const baseRate = clamp(nLive / Math.max(N, 1), 1e-4, 1 - 1e-4);
  const baseLogOdds = Math.log(baseRate / (1 - baseRate));

  const knownAges: number[] = [];
  for (const p of oddsPool) {
    const a = ageDays(asOf, p.listed_at);
    if (a !== null) knownAges.push(a);
  }
  const ageFallback = knownAges.length > 0 ? median(knownAges) : 365;

  // Smoothed log-odds category target encoding computed strictly on training subset
  const catCounts = new Map<string, { n: number; c1: number }>();
  for (let i = 0; i < N; i++) {
    const cat = oddsPool[i]!.category;
    if (cat === null) continue;
    let st = catCounts.get(cat);
    if (st === undefined) {
      st = { n: 0, c1: 0 };
      catCounts.set(cat, st);
    }
    st.n += 1;
    st.c1 += y[i]!;
  }
  const catLogOdds: Record<string, number> = {};
  for (const cat of [...catCounts.keys()].sort(cmpSlug)) {
    const st = catCounts.get(cat)!;
    const pSmooth = clamp((st.c1 + mCat * baseRate) / (st.n + mCat), 1e-4, 1 - 1e-4);
    catLogOdds[cat] = round4(Math.log(pSmooth / (1 - pSmooth)) - baseLogOdds);
  }

  const rawVector = (p: SnapshotProtocol): number[] => {
    const age = ageDays(asOf, p.listed_at);
    const vec = [
      Math.log(Math.max(p.tvl_usd, 1)),
      Math.log(1 + Math.min(age ?? ageFallback, 2555) / 365),
      p.listed_at === null ? 1 : 0,
      clamp(finite(p.change_7d, 0), -60, 120) / 100,
      Math.log(1 + Math.max(p.chains.length, 1)),
      p.category !== null ? (catLogOdds[p.category] ?? 0) : 0,
    ];
    if (extraFeature !== undefined) vec.push(extraFeature(p));
    return vec;
  };

  const U = oddsPool.map(rawVector);
  const d = extraFeature !== undefined ? 7 : 6;
  const means = new Array<number>(d).fill(0);
  const stds = new Array<number>(d).fill(1);
  for (let j = 0; j < d; j++) {
    let sum = 0;
    for (let i = 0; i < N; i++) sum += U[i]![j]!;
    const mu = N > 0 ? sum / N : 0;
    let sq = 0;
    for (let i = 0; i < N; i++) sq += (U[i]![j]! - mu) ** 2;
    const sd = Math.max(Math.sqrt(sq / Math.max(N, 1)), 1e-6);
    means[j] = round4(mu);
    stds[j] = round4(sd);
  }

  const Z = U.map((u) => [1, ...u.map((v, j) => (v - means[j]!) / stds[j]!)]);
  const pDim = d + 1;
  let theta = new Array<number>(pDim).fill(0);
  theta[0] = baseLogOdds;

  const objective = (th: readonly number[]): number => {
    let nll = 0;
    for (let i = 0; i < N; i++) {
      let eta = 0;
      const zi = Z[i]!;
      for (let j = 0; j < pDim; j++) eta += zi[j]! * th[j]!;
      const pr = clamp(sigmoid(eta), 1e-12, 1 - 1e-12);
      nll -= y[i]! * Math.log(pr) + (1 - y[i]!) * Math.log(1 - pr);
    }
    let reg = 0;
    for (let j = 1; j < pDim; j++) reg += th[j]! * th[j]!;
    return (nll + 0.5 * lambda2 * reg) / Math.max(N, 1);
  };

  for (let iter = 0; iter < 20; iter++) {
    const grad = new Array<number>(pDim).fill(0);
    const H: number[][] = Array.from({ length: pDim }, () => new Array<number>(pDim).fill(0));
    for (let i = 0; i < N; i++) {
      const zi = Z[i]!;
      let eta = 0;
      for (let j = 0; j < pDim; j++) eta += zi[j]! * theta[j]!;
      const pi = sigmoid(eta);
      const diff = pi - y[i]!;
      const w = Math.max(pi * (1 - pi), 1e-6);
      for (let j = 0; j < pDim; j++) {
        grad[j] = grad[j]! + zi[j]! * diff;
        const wz = w * zi[j]!;
        for (let k = 0; k < pDim; k++) H[j]![k] = H[j]![k]! + wz * zi[k]!;
      }
    }
    H[0]![0] = H[0]![0]! + 1e-6;
    for (let j = 1; j < pDim; j++) {
      grad[j] = grad[j]! + lambda2 * theta[j]!;
      H[j]![j] = H[j]![j]! + Math.max(lambda2, 1e-3);
    }
    const step = solveLinearSystem(H, grad);
    const curLoss = objective(theta);
    let alpha = 1.0;
    let next = theta;
    while (alpha >= 1e-4) {
      const cand = theta.map((v, j) => v - alpha * step[j]!);
      if (objective(cand) <= curLoss + 1e-12) {
        next = cand;
        break;
      }
      alpha *= 0.5;
    }
    let sqDiff = 0;
    for (let j = 0; j < pDim; j++) sqDiff += (next[j]! - theta[j]!) ** 2;
    theta = next;
    if (Math.sqrt(sqDiff) < 1e-7) break;
  }

  return {
    intercept: round4(theta[0]!),
    weights: theta.slice(1).map(round4),
    means,
    stds,
    age_fallback_days: round2(ageFallback),
    base_rate: round4(baseRate),
    cat_smoothing_m: mCat,
    cat_log_odds: catLogOdds,
    temperature: round3(cfg.temperature ?? 1.0),
    lambda_l2: lambda2,
    n_train: N,
    n_live: nLive,
  };
}

export function launchLogit(
  p: Pick<SnapshotProtocol, 'tvl_usd' | 'change_7d' | 'listed_at' | 'chains' | 'category'>,
  asOf: string,
  fit: LaunchOddsFit,
  extraValue?: number,
): number {
  const age = ageDays(asOf, p.listed_at);
  const u = [
    Math.log(Math.max(p.tvl_usd, 1)),
    Math.log(1 + Math.min(age ?? fit.age_fallback_days, 2555) / 365),
    p.listed_at === null ? 1 : 0,
    clamp(finite(p.change_7d, 0), -60, 120) / 100,
    Math.log(1 + Math.max(p.chains.length, 1)),
    p.category !== null ? (fit.cat_log_odds[p.category] ?? 0) : 0,
  ];
  if (fit.weights.length > 6 && extraValue !== undefined) {
    u.push(extraValue);
  }
  let eta = fit.intercept;
  const d = Math.min(u.length, fit.weights.length);
  for (let j = 0; j < d; j++) {
    eta += fit.weights[j]! * ((u[j]! - fit.means[j]!) / Math.max(fit.stds[j]!, 1e-6));
  }
  return eta;
}

export function predictLaunchOdds(
  p: Pick<SnapshotProtocol, 'tvl_usd' | 'change_7d' | 'listed_at' | 'chains' | 'category'>,
  asOf: string,
  fit: LaunchOddsFit,
  extraValue?: number,
): number {
  const eta = launchLogit(p, asOf, fit, extraValue);
  const temp = Math.max(fit.temperature, 0.1);
  return round4(clamp(sigmoid(eta / temp), 0.05, 0.95));
}

function fitTemperature(logits: readonly number[], ys: readonly number[]): number {
  let bestT = 1.0;
  let bestNll = Infinity;
  for (let step = 25; step <= 150; step++) {
    const t = step * 0.02; // 0.50 .. 3.00
    let nll = 0;
    for (let i = 0; i < logits.length; i++) {
      const pr = clamp(sigmoid(logits[i]! / t), 1e-12, 1 - 1e-12);
      nll -= ys[i]! * Math.log(pr) + (1 - ys[i]!) * Math.log(1 - pr);
    }
    if (nll < bestNll) {
      bestNll = nll;
      bestT = t;
    }
  }
  return round3(bestT);
}

// ------------------------------------------------------------------ 5. OOS Validation & Dual-OOS Ablation Gate

/** Exact Mann-Whitney U ROC-AUC with average ranks for ties. */
export function computeRocAuc(probs: readonly number[], ys: readonly number[]): number {
  const n = Math.min(probs.length, ys.length);
  if (n < 2) return 0.5;
  const items = Array.from({ length: n }, (_, i) => ({ p: probs[i]!, y: ys[i]! })).sort((a, b) => a.p - b.p);
  let n1 = 0;
  let n0 = 0;
  let sumR1 = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && items[j + 1]!.p === items[i]!.p) j++;
    const avgRank = 0.5 * (i + 1 + j + 1);
    for (let k = i; k <= j; k++) {
      if (items[k]!.y === 1) {
        n1 += 1;
        sumR1 += avgRank;
      } else {
        n0 += 1;
      }
    }
    i = j + 1;
  }
  return n1 > 0 && n0 > 0 ? (sumR1 - (n1 * (n1 + 1)) / 2) / (n1 * n0) : 0.5;
}

export function computeBrier(probs: readonly number[], ys: readonly number[]): { brier: number; brier_base: number; bss: number } {
  const n = Math.min(probs.length, ys.length);
  if (n === 0) return { brier: 0.25, brier_base: 0.25, bss: 0 };
  let sq = 0;
  let sumY = 0;
  for (let i = 0; i < n; i++) {
    sq += (probs[i]! - ys[i]!) ** 2;
    sumY += ys[i]!;
  }
  const brier = sq / n;
  const pBar = sumY / n;
  const brierBase = pBar * (1 - pBar);
  const bss = brierBase > 1e-12 ? 1 - brier / brierBase : 0;
  return { brier, brier_base: brierBase, bss };
}

/** Expected Calibration Error across B = 5 quantile bins. */
export function computeEce(probs: readonly number[], ys: readonly number[], bins = 5): number {
  const n = Math.min(probs.length, ys.length);
  if (n === 0) return 0;
  const items = Array.from({ length: n }, (_, i) => ({ p: probs[i]!, y: ys[i]! })).sort((a, b) => a.p - b.p);
  let ece = 0;
  for (let b = 0; b < bins; b++) {
    const start = Math.floor((b * n) / bins);
    const end = Math.floor(((b + 1) * n) / bins);
    const count = end - start;
    if (count <= 0) continue;
    let sumP = 0;
    let sumY = 0;
    for (let i = start; i < end; i++) {
      sumP += items[i]!.p;
      sumY += items[i]!.y;
    }
    ece += (count / n) * Math.abs(sumY / count - sumP / count);
  }
  return ece;
}

function starterImplied(p: SnapshotProtocol, asOf: string): number {
  const age = ageDays(asOf, p.listed_at) ?? 365;
  const g = clamp(finite(p.change_7d, 0), -60, 120);
  const gMult = 1 + (g / 100) * 0.5;
  const mMult = 0.6 + (Math.min(Math.max(age, 0), 1095) / 1095) * 0.4;
  return Math.max(1, Math.round(p.tvl_usd * 0.25 * gMult * mMult));
}

function linear022Implied(p: SnapshotProtocol): number {
  return Math.max(1, Math.round(p.tvl_usd * 0.22));
}

function computeSizeMetrics(preds: readonly number[], actuals: readonly number[]): OOSMetrics {
  const n = Math.min(preds.length, actuals.length);
  if (n === 0) {
    return { n: 0, med_miss_factor: 1, log_mae: 0, log_rmse: 0, hit_2x: 0, hit_3x: 0, spearman: 0 };
  }
  const absLogErrs: number[] = [];
  let sumAbs = 0;
  let sumSq = 0;
  let hit2 = 0;
  let hit3 = 0;
  const ln2 = Math.log(2);
  const ln3 = Math.log(3);
  for (let i = 0; i < n; i++) {
    const err = Math.abs(Math.log(Math.max(preds[i]!, 1)) - Math.log(Math.max(actuals[i]!, 1)));
    absLogErrs.push(err);
    sumAbs += err;
    sumSq += err * err;
    if (err <= ln2) hit2 += 1;
    if (err <= ln3) hit3 += 1;
  }
  return {
    n,
    med_miss_factor: round3(Math.exp(median(absLogErrs))),
    log_mae: round4(sumAbs / n),
    log_rmse: round4(Math.sqrt(sumSq / n)),
    hit_2x: round4(hit2 / n),
    hit_3x: round4(hit3 / n),
    spearman: round4(spearmanCorr(preds, actuals)),
  };
}

export interface EvaluatedModels {
  sizeFit: SizeCurveFit;
  oddsFit: LaunchOddsFit;
  validation: ValidationReport;
}

export function evaluateOOS(snapshot: Snapshot, partition?: UniversePartition): EvaluatedModels {
  const part = partition ?? classifyUniverse(snapshot);
  const cleanLive = part.cleanLive;
  const oddsPool = part.oddsPool;
  const asOf = snapshot.as_of;

  // 1. Stratified 5-fold CV ordering for size-curve
  const sortedLive = cleanLive
    .slice()
    .sort((a, b) => Math.log(a.mcap_usd!) - Math.log(b.mcap_usd!) || cmpSlug(a.slug, b.slug));

  const runSizeKFold = (cfg: SizeCurveConfig): OOSMetrics => {
    const preds: number[] = [];
    const actuals: number[] = [];
    for (let f = 0; f < 5; f++) {
      const train = sortedLive.filter((_, i) => i % 5 !== f);
      const test = sortedLive.filter((_, i) => i % 5 === f);
      const fit = fitSizeCurve(train, asOf, cfg);
      for (const p of test) {
        const extraVal = cfg.extra_feature !== undefined ? cfg.extra_feature(p) : undefined;
        preds.push(predictSizeCurve(p, asOf, fit, extraVal).conditional_value_usd);
        actuals.push(p.mcap_usd!);
      }
    }
    return computeSizeMetrics(preds, actuals);
  };

  // 2. Walk-Forward 3-block expanding window (old -> new) for size-curve
  const datedLive = cleanLive
    .filter((p) => p.listed_at !== null)
    .sort((a, b) => a.listed_at!.localeCompare(b.listed_at!) || cmpSlug(a.slug, b.slug));
  const undatedLive = cleanLive.filter((p) => p.listed_at === null);
  const wfSizeCuts = [
    Math.floor(datedLive.length * 0.5),
    Math.floor(datedLive.length * 0.67),
    Math.floor(datedLive.length * 0.83),
    datedLive.length,
  ];

  const runSizeWalkForward = (cfg: SizeCurveConfig): OOSMetrics => {
    const preds: number[] = [];
    const actuals: number[] = [];
    for (let blk = 0; blk < 3; blk++) {
      const train = [...undatedLive, ...datedLive.slice(0, wfSizeCuts[blk]!)];
      const test = datedLive.slice(wfSizeCuts[blk]!, wfSizeCuts[blk + 1]!);
      if (test.length === 0) continue;
      const fit = fitSizeCurve(train, asOf, cfg);
      for (const p of test) {
        const extraVal = cfg.extra_feature !== undefined ? cfg.extra_feature(p) : undefined;
        preds.push(predictSizeCurve(p, asOf, fit, extraVal).conditional_value_usd);
        actuals.push(p.mcap_usd!);
      }
    }
    return computeSizeMetrics(preds, actuals);
  };

  // Tune lambda_feat in {0.5, 1.0, 2.0} via dual-OOS CV with spec category shrinkage m0 = 5 (n/(n+5))
  const bestM0 = 5;
  let bestLambda = 1.0;
  let bestTuneScore = Infinity;
  for (const lam of [0.5, 1.0, 2.0]) {
    const kf = runSizeKFold({ active_features: [], lambda_feat: lam, shrinkage_m0: bestM0, use_category: true });
    const wf = runSizeWalkForward({ active_features: [], lambda_feat: lam, shrinkage_m0: bestM0, use_category: true });
    const score = 0.5 * kf.log_mae + 0.5 * wf.log_mae;
    if (score < bestTuneScore) {
      bestTuneScore = score;
      bestLambda = lam;
    }
  }

  // Dual-OOS Ablation Gate (forward stepwise over growth, age, chains)
  const chosenFeatures: SecondaryFeature[] = [];
  const candidates: SecondaryFeature[] = ['growth', 'age', 'chains'];
  const ablation: AblationEntry[] = [];

  let baseKf = runSizeKFold({ active_features: [], lambda_feat: bestLambda, shrinkage_m0: bestM0, use_category: true });
  let baseWf = runSizeWalkForward({ active_features: [], lambda_feat: bestLambda, shrinkage_m0: bestM0, use_category: true });

  // Evaluate each candidate feature against current base; greedily promote the best passing feature
  const remaining = new Set<SecondaryFeature>(candidates);
  const testedFirstPass = new Map<SecondaryFeature, AblationEntry>();

  while (remaining.size > 0) {
    let bestFeat: SecondaryFeature | null = null;
    let bestGain = 0;
    let bestKf: OOSMetrics | null = null;
    let bestWf: OOSMetrics | null = null;

    for (const feat of candidates) {
      if (!remaining.has(feat)) continue;
      const trial = [...chosenFeatures, feat];
      const kf = runSizeKFold({ active_features: trial, lambda_feat: bestLambda, shrinkage_m0: bestM0, use_category: true });
      const wf = runSizeWalkForward({ active_features: trial, lambda_feat: bestLambda, shrinkage_m0: bestM0, use_category: true });
      const dKfMae = round4(kf.log_mae - baseKf.log_mae);
      const dWfMae = round4(wf.log_mae - baseWf.log_mae);
      const dKfMiss = round3(kf.med_miss_factor - baseKf.med_miss_factor);
      const dWfMiss = round3(wf.med_miss_factor - baseWf.med_miss_factor);
      const passesBoth = (kf.log_mae < baseKf.log_mae || kf.med_miss_factor < baseKf.med_miss_factor)
        && (wf.log_mae < baseWf.log_mae || wf.med_miss_factor < baseWf.med_miss_factor)
        && kf.log_mae <= baseKf.log_mae + 1e-6
        && wf.log_mae <= baseWf.log_mae + 1e-6;

      if (!testedFirstPass.has(feat)) {
        testedFirstPass.set(feat, {
          feature: feat,
          kept: false,
          kfold_delta_mae: dKfMae,
          wf_delta_mae: dWfMae,
          kfold_delta_miss: dKfMiss,
          wf_delta_miss: dWfMiss,
        });
      }

      if (passesBoth) {
        const gain = (baseKf.log_mae - kf.log_mae) + (baseWf.log_mae - wf.log_mae);
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = feat;
          bestKf = kf;
          bestWf = wf;
          testedFirstPass.set(feat, {
            feature: feat,
            kept: true,
            kfold_delta_mae: dKfMae,
            wf_delta_mae: dWfMae,
            kfold_delta_miss: dKfMiss,
            wf_delta_miss: dWfMiss,
          });
        }
      }
    }

    if (bestFeat === null || bestKf === null || bestWf === null) break;
    chosenFeatures.push(bestFeat);
    remaining.delete(bestFeat);
    baseKf = bestKf;
    baseWf = bestWf;
  }

  for (const feat of candidates) {
    const entry = testedFirstPass.get(feat);
    if (entry !== undefined) {
      ablation.push({ ...entry, kept: chosenFeatures.includes(feat) });
    }
  }

  // Placebo / rejected-candidate definitions strictly from snapshot fields
  const nextGrowthBySlug = new Map<string, number>();
  for (let i = 0; i < snapshot.protocols.length; i++) {
    const cur = snapshot.protocols[i]!;
    const nxt = i + 1 < snapshot.protocols.length ? snapshot.protocols[i + 1]! : null;
    const val = nxt !== null && nxt.change_7d !== null
      ? clamp(finite(nxt.change_7d, 0), -60, 120) / 100
      : 0;
    nextGrowthBySlug.set(cur.slug, val);
  }

  const slugLenFn: ExtraFeatureFn = (p) => Math.log(Math.max(p.slug.length, 1));
  const otherGrowthFn: ExtraFeatureFn = (p) => nextGrowthBySlug.get(p.slug) ?? 0;
  const carryXFn: ExtraFeatureFn = (p) => {
    const age = ageDays(asOf, p.listed_at);
    return (clamp(finite(p.change_7d, 0), -60, 120) / 100) * Math.log(1 + Math.min(age ?? 365, 1825) / 365);
  };
  const buildFamRateFn = (pool: readonly SnapshotProtocol[]): ExtraFeatureFn => {
    const counts = new Map<string | null, { total: number; live: number }>();
    for (const q of pool) {
      let st = counts.get(q.category);
      if (st === undefined) {
        st = { total: 0, live: 0 };
        counts.set(q.category, st);
      }
      st.total += 1;
      st.live += isPreToken(q) ? 0 : 1;
    }
    return (p: SnapshotProtocol): number => {
      const st = counts.get(p.category);
      return st !== undefined && st.total > 0 ? st.live / st.total : 0;
    };
  };

  // Evaluate size-curve placebo / candidate terms against the final gated base
  const sizePlacebos: { name: string; fn: ExtraFeatureFn }[] = [
    { name: 'sluglen', fn: slugLenFn },
    { name: 'othergrowth', fn: otherGrowthFn },
    { name: 'carryx', fn: carryXFn },
    { name: 'famrate', fn: buildFamRateFn(snapshot.protocols) },
  ];
  for (const { name, fn } of sizePlacebos) {
    const trialCfg: SizeCurveConfig = {
      active_features: chosenFeatures,
      lambda_feat: bestLambda,
      shrinkage_m0: bestM0,
      use_category: true,
      extra_feature: fn,
    };
    const kf = runSizeKFold(trialCfg);
    const wf = runSizeWalkForward(trialCfg);
    const dKfMae = round4(kf.log_mae - baseKf.log_mae);
    const dWfMae = round4(wf.log_mae - baseWf.log_mae);
    const dKfMiss = round3(kf.med_miss_factor - baseKf.med_miss_factor);
    const dWfMiss = round3(wf.med_miss_factor - baseWf.med_miss_factor);
    const passesBoth = (kf.log_mae < baseKf.log_mae || kf.med_miss_factor < baseKf.med_miss_factor)
      && (wf.log_mae < baseWf.log_mae || wf.med_miss_factor < baseWf.med_miss_factor)
      && kf.log_mae <= baseKf.log_mae + 1e-6
      && wf.log_mae <= baseWf.log_mae + 1e-6;
    ablation.push({
      feature: name,
      kept: passesBoth,
      kfold_delta_mae: dKfMae,
      wf_delta_mae: dWfMae,
      kfold_delta_miss: dKfMiss,
      wf_delta_miss: dWfMiss,
    });
  }

  const finalSizeCfg: SizeCurveConfig = {
    active_features: chosenFeatures,
    lambda_feat: bestLambda,
    shrinkage_m0: bestM0,
    use_category: true,
  };

  // Empirical range honesty on walk-forward and K-fold splits using each split's residual_sd
  let wfRangeN = 0;
  let wfIn50 = 0;
  let wfIn80 = 0;
  for (let blk = 0; blk < 3; blk++) {
    const train = [...undatedLive, ...datedLive.slice(0, wfSizeCuts[blk]!)];
    const test = datedLive.slice(wfSizeCuts[blk]!, wfSizeCuts[blk + 1]!);
    if (test.length === 0) continue;
    const fit = fitSizeCurve(train, asOf, finalSizeCfg);
    const half50 = 0.6745 * fit.residual_sd;
    const half80 = 1.2816 * fit.residual_sd;
    for (const p of test) {
      const pred = predictSizeCurve(p, asOf, fit);
      const actual = p.mcap_usd!;
      wfRangeN += 1;
      if (actual >= Math.exp(pred.log_cond - half50) && actual <= Math.exp(pred.log_cond + half50)) wfIn50 += 1;
      if (actual >= Math.exp(pred.log_cond - half80) && actual <= Math.exp(pred.log_cond + half80)) wfIn80 += 1;
    }
  }

  let kfRangeN = 0;
  let kfIn50 = 0;
  let kfIn80 = 0;
  for (let f = 0; f < 5; f++) {
    const train = sortedLive.filter((_, i) => i % 5 !== f);
    const test = sortedLive.filter((_, i) => i % 5 === f);
    const fit = fitSizeCurve(train, asOf, finalSizeCfg);
    const half50 = 0.6745 * fit.residual_sd;
    const half80 = 1.2816 * fit.residual_sd;
    for (const p of test) {
      const pred = predictSizeCurve(p, asOf, fit);
      const actual = p.mcap_usd!;
      kfRangeN += 1;
      if (actual >= Math.exp(pred.log_cond - half50) && actual <= Math.exp(pred.log_cond + half50)) kfIn50 += 1;
      if (actual >= Math.exp(pred.log_cond - half80) && actual <= Math.exp(pred.log_cond + half80)) kfIn80 += 1;
    }
  }

  const rangeHonesty: RangeHonestyReport = {
    wf_n: wfRangeN,
    p25_p75_wf: wfRangeN > 0 ? round4(wfIn50 / wfRangeN) : 0,
    p10_p90_wf: wfRangeN > 0 ? round4(wfIn80 / wfRangeN) : 0,
    kf_n: kfRangeN,
    p25_p75_kf: kfRangeN > 0 ? round4(kfIn50 / kfRangeN) : 0,
    p10_p90_kf: kfRangeN > 0 ? round4(kfIn80 / kfRangeN) : 0,
  };

  // Final Size-Curve OOS metrics vs baselines on identical splits
  const kfRadar3 = runSizeKFold(finalSizeCfg);
  const kfLinear = computeSizeMetrics(sortedLive.map(linear022Implied), sortedLive.map((p) => p.mcap_usd!));
  const kfStarter = computeSizeMetrics(sortedLive.map((p) => starterImplied(p, asOf)), sortedLive.map((p) => p.mcap_usd!));

  // LOOCV (K = n)
  const looPreds: number[] = [];
  const looActuals: number[] = [];
  for (let i = 0; i < sortedLive.length; i++) {
    const train = sortedLive.filter((_, idx) => idx !== i);
    const p = sortedLive[i]!;
    const fit = fitSizeCurve(train, asOf, finalSizeCfg);
    looPreds.push(predictSizeCurve(p, asOf, fit).conditional_value_usd);
    looActuals.push(p.mcap_usd!);
  }
  const looRadar3 = computeSizeMetrics(looPreds, looActuals);

  const wfTestLive = datedLive.slice(wfSizeCuts[0]!);
  const wfRadar3 = runSizeWalkForward(finalSizeCfg);
  const wfLinear = computeSizeMetrics(wfTestLive.map(linear022Implied), wfTestLive.map((p) => p.mcap_usd!));
  const wfStarter = computeSizeMetrics(wfTestLive.map((p) => starterImplied(p, asOf)), wfTestLive.map((p) => p.mcap_usd!));

  // 3. Launch Odds 5-Fold Stratified CV + lambda_l2 selection + OOF temperature scaling
  const liveOdds = oddsPool
    .filter((p) => !isPreToken(p))
    .sort((a, b) => a.tvl_usd - b.tvl_usd || cmpSlug(a.slug, b.slug));
  const preOdds = oddsPool
    .filter((p) => isPreToken(p))
    .sort((a, b) => a.tvl_usd - b.tvl_usd || cmpSlug(a.slug, b.slug));

  let bestLam2 = 1.0;
  let bestTemp = 1.0;
  let bestOddsBrier = Infinity;
  let bestOddsKf: OddsOOSMetrics = { n: 0, auc: 0.5, brier: 0.25, brier_base: 0.25, bss: 0, ece: 0 };

  for (const lam2 of [0.5, 1.0, 2.0, 5.0]) {
    const oofLogits: number[] = [];
    const oofYs: number[] = [];
    for (let f = 0; f < 5; f++) {
      const train = [
        ...liveOdds.filter((_, i) => i % 5 !== f),
        ...preOdds.filter((_, i) => i % 5 !== f),
      ];
      const test = [
        ...liveOdds.filter((_, i) => i % 5 === f),
        ...preOdds.filter((_, i) => i % 5 === f),
      ];
      const fit = fitLaunchOdds(train, asOf, { lambda_l2: lam2, temperature: 1.0 });
      for (const p of test) {
        oofLogits.push(launchLogit(p, asOf, fit));
        oofYs.push(isPreToken(p) ? 0 : 1);
      }
    }
    const temp = fitTemperature(oofLogits, oofYs);
    const oofProbs = oofLogits.map((l) => clamp(sigmoid(l / temp), 0.05, 0.95));
    const auc = computeRocAuc(oofProbs, oofYs);
    const { brier, brier_base, bss } = computeBrier(oofProbs, oofYs);
    const ece = computeEce(oofProbs, oofYs, 5);
    if (brier < bestOddsBrier) {
      bestOddsBrier = brier;
      bestLam2 = lam2;
      bestTemp = temp;
      bestOddsKf = {
        n: oofYs.length,
        auc: round4(auc),
        brier: round4(brier),
        brier_base: round4(brier_base),
        bss: round4(bss),
        ece: round4(ece),
      };
    }
  }

  // 4. Launch Odds Walk-Forward 3-block expanding window (zero test leakage: T = 1.0)
  const datedOdds = oddsPool
    .filter((p) => p.listed_at !== null)
    .sort((a, b) => a.listed_at!.localeCompare(b.listed_at!) || cmpSlug(a.slug, b.slug));
  const undatedOdds = oddsPool.filter((p) => p.listed_at === null);
  const wfOddsCuts = [
    Math.floor(datedOdds.length * 0.5),
    Math.floor(datedOdds.length * 0.67),
    Math.floor(datedOdds.length * 0.83),
    datedOdds.length,
  ];
  const wfOddsProbs: number[] = [];
  const wfOddsYs: number[] = [];
  for (let blk = 0; blk < 3; blk++) {
    const train = [...undatedOdds, ...datedOdds.slice(0, wfOddsCuts[blk]!)];
    const test = datedOdds.slice(wfOddsCuts[blk]!, wfOddsCuts[blk + 1]!);
    if (test.length === 0) continue;
    const fit = fitLaunchOdds(train, asOf, { lambda_l2: bestLam2, temperature: 1.0 });
    for (const p of test) {
      wfOddsProbs.push(predictLaunchOdds(p, asOf, fit));
      wfOddsYs.push(isPreToken(p) ? 0 : 1);
    }
  }
  const wfOddsB = computeBrier(wfOddsProbs, wfOddsYs);
  const oddsWf: OddsOOSMetrics = {
    n: wfOddsYs.length,
    auc: round4(computeRocAuc(wfOddsProbs, wfOddsYs)),
    brier: round4(wfOddsB.brier),
    brier_base: round4(wfOddsB.brier_base),
    bss: round4(wfOddsB.bss),
    ece: round4(computeEce(wfOddsProbs, wfOddsYs, 5)),
  };

  // 5. Launch Odds Dual-OOS Placebo Gate (lambda_l2 = 5, T = 1.0, anti-leakage per fold/block)
  const evalOddsGate = (
    extraForTrain?: (train: readonly SnapshotProtocol[]) => ExtraFeatureFn,
  ): { oofAuc: number; oofBrier: number; wfAuc: number; wfBrier: number } => {
    const gateLam = 5.0;
    const oofProbs: number[] = [];
    const oofYs: number[] = [];
    for (let f = 0; f < 5; f++) {
      const train = [
        ...liveOdds.filter((_, i) => i % 5 !== f),
        ...preOdds.filter((_, i) => i % 5 !== f),
      ];
      const test = [
        ...liveOdds.filter((_, i) => i % 5 === f),
        ...preOdds.filter((_, i) => i % 5 === f),
      ];
      const extraFn = extraForTrain !== undefined ? extraForTrain(train) : undefined;
      const fit = fitLaunchOdds(train, asOf, { lambda_l2: gateLam, temperature: 1.0, extra_feature: extraFn });
      for (const p of test) {
        const extraVal = extraFn !== undefined ? extraFn(p) : undefined;
        oofProbs.push(predictLaunchOdds(p, asOf, fit, extraVal));
        oofYs.push(isPreToken(p) ? 0 : 1);
      }
    }
    const oofAuc = computeRocAuc(oofProbs, oofYs);
    const oofBrier = computeBrier(oofProbs, oofYs).brier;

    const wfProbs: number[] = [];
    const wfYs: number[] = [];
    for (let blk = 0; blk < 3; blk++) {
      const train = [...undatedOdds, ...datedOdds.slice(0, wfOddsCuts[blk]!)];
      const test = datedOdds.slice(wfOddsCuts[blk]!, wfOddsCuts[blk + 1]!);
      if (test.length === 0) continue;
      const extraFn = extraForTrain !== undefined ? extraForTrain(train) : undefined;
      const fit = fitLaunchOdds(train, asOf, { lambda_l2: gateLam, temperature: 1.0, extra_feature: extraFn });
      for (const p of test) {
        const extraVal = extraFn !== undefined ? extraFn(p) : undefined;
        wfProbs.push(predictLaunchOdds(p, asOf, fit, extraVal));
        wfYs.push(isPreToken(p) ? 0 : 1);
      }
    }
    const wfAuc = computeRocAuc(wfProbs, wfYs);
    const wfBrier = computeBrier(wfProbs, wfYs).brier;
    return { oofAuc, oofBrier, wfAuc, wfBrier };
  };

  const baseOddsGate = evalOddsGate();
  const oddsPlacebos: { name: string; forTrain: (train: readonly SnapshotProtocol[]) => ExtraFeatureFn }[] = [
    { name: 'sluglen', forTrain: () => slugLenFn },
    { name: 'othergrowth', forTrain: () => otherGrowthFn },
    { name: 'carryx', forTrain: () => carryXFn },
    { name: 'famrate', forTrain: (train) => buildFamRateFn(train) },
  ];
  const oddsAblation: OddsAblationEntry[] = oddsPlacebos.map(({ name, forTrain }) => {
    const res = evalOddsGate(forTrain);
    const passesAll = res.oofAuc > baseOddsGate.oofAuc
      && res.oofBrier < baseOddsGate.oofBrier
      && res.wfAuc > baseOddsGate.wfAuc
      && res.wfBrier < baseOddsGate.wfBrier;
    return {
      feature: name,
      kept: passesAll,
      oof_delta_auc: round4(res.oofAuc - baseOddsGate.oofAuc),
      oof_delta_brier: round4(res.oofBrier - baseOddsGate.oofBrier),
      wf_delta_auc: round4(res.wfAuc - baseOddsGate.wfAuc),
      wf_delta_brier: round4(res.wfBrier - baseOddsGate.wfBrier),
    };
  });

  // Fit final production models on full training universes
  const sizeFit = fitSizeCurve(cleanLive, asOf, finalSizeCfg);
  const oddsFit = fitLaunchOdds(oddsPool, asOf, { lambda_l2: bestLam2, temperature: bestTemp });

  const validation: ValidationReport = {
    cv_miss: kfRadar3.med_miss_factor,
    wf_miss: wfRadar3.med_miss_factor,
    starter_miss: kfStarter.med_miss_factor,
    linear_cv_miss: kfLinear.med_miss_factor,
    linear_wf_miss: wfLinear.med_miss_factor,
    loocv_miss: looRadar3.med_miss_factor,
    odds_auc: bestOddsKf.auc,
    odds_brier: bestOddsKf.brier,
    odds_brier_skill: bestOddsKf.bss,
    odds_ece: bestOddsKf.ece,
    spearman: kfRadar3.spearman,
    cv_mae_ln: kfRadar3.log_mae,
    wf_mae_ln: wfRadar3.log_mae,
    size_kfold: { radar3: kfRadar3, linear_022: kfLinear, starter_r1: kfStarter },
    size_loocv: { radar3: looRadar3, linear_022: kfLinear },
    size_walkforward: { radar3: wfRadar3, linear_022: wfLinear, starter_r1: wfStarter },
    odds_kfold: bestOddsKf,
    odds_walkforward: oddsWf,
    ablation,
    odds_ablation: oddsAblation,
    range_honesty: rangeHonesty,
    wf_undated_train_count: undatedLive.length,
  };

  return { sizeFit, oddsFit, validation };
}

// ------------------------------------------------------------------ 6. Deterministic Pairs Bootstrap (B = 200)

export function runBootstrapRanks(
  snapshot: Snapshot,
  chosen: readonly SnapshotProtocol[],
  partition: UniversePartition,
  sizeFit: SizeCurveFit,
  oddsFit: LaunchOddsFit,
  B = 200,
): Map<string, BootstrapRankStats> {
  const m = chosen.length;
  const cleanLive = partition.cleanLive;
  const liveOdds = partition.oddsPool.filter((p) => !isPreToken(p));
  const preOdds = partition.oddsPool.filter((p) => isPreToken(p));
  const seed = (fnv1a32(snapshot.as_of) ^ 0x20261207) >>> 0;
  const rng = mulberry32(seed);

  const rankHistory: number[][] = Array.from({ length: m }, () => new Array<number>(B));
  const evHistory: number[][] = Array.from({ length: m }, () => new Array<number>(B));
  const slugs = chosen.map((p) => p.slug);
  const sizeCfg: SizeCurveConfig = {
    active_features: sizeFit.active_features,
    lambda_feat: sizeFit.lambda_feat,
    shrinkage_m0: sizeFit.shrinkage_m0,
    use_category: true,
  };
  const oddsCfg: LaunchOddsConfig = {
    lambda_l2: oddsFit.lambda_l2,
    cat_smoothing_m: oddsFit.cat_smoothing_m,
    temperature: oddsFit.temperature,
  };

  const sampleWithReplacement = (arr: readonly SnapshotProtocol[]): SnapshotProtocol[] => {
    const out = new Array<SnapshotProtocol>(arr.length);
    for (let i = 0; i < arr.length; i++) {
      out[i] = arr[Math.floor(rng() * arr.length)]!;
    }
    return out;
  };

  const order = Array.from({ length: m }, (_, i) => i);
  const scores = new Array<number>(m);

  for (let b = 0; b < B; b++) {
    const sizeSample = sampleWithReplacement(cleanLive);
    const oddsSample = [...sampleWithReplacement(liveOdds), ...sampleWithReplacement(preOdds)];
    const sFit = fitSizeCurve(sizeSample, snapshot.as_of, sizeCfg);
    const oFit = fitLaunchOdds(oddsSample, snapshot.as_of, oddsCfg);

    for (let i = 0; i < m; i++) {
      const p = chosen[i]!;
      const vCond = predictSizeCurve(p, snapshot.as_of, sFit).conditional_value_usd;
      const pLaunch = predictLaunchOdds(p, snapshot.as_of, oFit);
      const ev = Math.max(1, Math.round(vCond * pLaunch));
      scores[i] = ev;
      evHistory[i]![b] = ev;
    }

    order.sort((ia, ib) => scores[ib]! - scores[ia]! || cmpSlug(slugs[ia]!, slugs[ib]!));
    for (let r = 0; r < m; r++) {
      rankHistory[order[r]!]![b] = r + 1;
    }
  }

  const out = new Map<string, BootstrapRankStats>();
  for (let i = 0; i < m; i++) {
    const ranksSorted = rankHistory[i]!.slice().sort((a, b) => a - b);
    const evsSorted = evHistory[i]!.slice().sort((a, b) => a - b);
    const p10 = clamp(Math.round(quantile(ranksSorted, 0.1)), 1, m);
    const p50 = clamp(Math.round(quantile(ranksSorted, 0.5)), 1, m);
    const p90 = clamp(Math.round(quantile(ranksSorted, 0.9)), 1, m);
    let top20 = 0;
    for (let b = 0; b < B; b++) if (ranksSorted[b]! <= 20) top20 += 1;
    out.set(slugs[i]!, {
      rank_p10: p10,
      rank_p50: p50,
      rank_p90: p90,
      rank_width: p90 - p10,
      top20_prob: round3(top20 / B),
      ev_p25: Math.max(1, Math.round(quantile(evsSorted, 0.25))),
      ev_p75: Math.max(1, Math.round(quantile(evsSorted, 0.75))),
    });
  }
  return out;
}

// ------------------------------------------------------------------ 7. Farm Economics & 8-Step Costed Plan

const ULTRA_LOW_GAS_CHAINS = new Set(['solana', 'sui', 'aptos', 'ton', 'tron', 'near']);
const L2_LOW_GAS_KEYWORDS = [
  'arbitrum',
  'base',
  'optimism',
  'polygon',
  'bsc',
  'binance',
  'op_bnb',
  'avalanche',
  'scroll',
  'linea',
  'zksync',
  'blast',
  'mantle',
  'berachain',
  'sonic',
];

export function gasPerTxForChain(chain: string): number {
  const c = chain.trim().toLowerCase();
  if (ULTRA_LOW_GAS_CHAINS.has(c)) return 0.03;
  for (const kw of L2_LOW_GAS_KEYWORDS) {
    if (c === kw || c.startsWith(`${kw} `) || c.startsWith(`${kw}_`)) return 0.15;
  }
  if (c === 'ethereum') return 4.5;
  return 0.5;
}

export function bestChainAndGas(chains: readonly string[]): { chain: string; gas: number } {
  if (chains.length === 0) return { chain: 'its main chain', gas: 0.5 };
  let bestChain = chains[0]!;
  let bestGas = gasPerTxForChain(bestChain);
  for (let i = 1; i < chains.length; i++) {
    const ch = chains[i]!;
    const g = gasPerTxForChain(ch);
    if (g < bestGas) {
      bestGas = g;
      bestChain = ch;
    }
  }
  return { chain: bestChain, gas: bestGas };
}

function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

function protocolFeeRate(category: string | null): number {
  const c = (category ?? '').toLowerCase();
  if (
    c.includes('dex')
    || c.includes('perpetual')
    || c.includes('derivative')
    || c.includes('bridge')
    || c.includes('prediction')
  ) {
    return 0.003;
  }
  return 0.001;
}

export function classifyVerdict(
  netEvUsd: number,
  netPerHour: number,
  expectedValueUsd: number,
  launchOdds: number,
  ageDaysVal: number | null,
  rankWidth: number,
): Verdict {
  // FARM requires a worthwhile hourly wage ($5+/hr) and >=35% launch odds;
  // MARGINAL captures positive net EV earning $1-$5/hr below the FARM bar.
  if (netEvUsd > 0 && netPerHour >= 5 && launchOdds >= 0.35) return 'FARM';
  if (netEvUsd > 0 && netPerHour >= 1) return 'MARGINAL';
  if (netEvUsd > 0 && expectedValueUsd >= 5_000_000 && launchOdds >= 0.3) return 'WATCH';
  if (netEvUsd > -10 && (launchOdds < 0.35 || (ageDaysVal !== null && ageDaysVal < 90) || rankWidth > 60)) return 'WAIT';
  return 'SKIP';
}

export function computeFarmEconomics(
  p: Pick<SnapshotProtocol, 'tvl_usd' | 'category' | 'chains'>,
  conditionalValueUsd: number,
  launchOdds: number,
  ageDaysVal: number | null,
  rankWidth: number,
  capitalUsd = DEFAULT_CAPITAL_USD,
): FarmEconomics {
  const expectedValue = Math.max(1, Math.round(conditionalValueUsd * launchOdds));
  const airdropPool = expectedValue * AIRDROP_POOL_PCT;
  const denom = Math.max(p.tvl_usd, 100_000) * SYBIL_DILUTION + capitalUsd;
  const share = capitalUsd / denom;
  const grossEv = airdropPool * share;

  const holdDays = holdDaysFor(ageDaysVal);
  const nTx = 4 + Math.ceil(holdDays / 7);
  const { chain: bestChain, gas: gasPerTx } = bestChainAndGas(p.chains);
  const gasCost = nTx * gasPerTx;
  const feeCost = capitalUsd * protocolFeeRate(p.category);
  const oppCost = capitalUsd * OPP_COST_RATE * (holdDays / 365);
  const totalCost = gasCost + feeCost + oppCost;

  const hours = 0.6 + 0.15 * (holdDays / 7) + 0.25;
  const netEv = grossEv - totalCost;
  const netPerHour = netEv / hours;
  const annRoiPct = capitalUsd > 0 ? (netEv / capitalUsd) * (365 / holdDays) * 100 : 0;

  const verdict = classifyVerdict(netEv, netPerHour, expectedValue, launchOdds, ageDaysVal, rankWidth);

  return {
    capital_usd: round2(capitalUsd),
    airdrop_pool_usd: Math.round(airdropPool),
    share_pct: round4(share * 100),
    gross_ev_usd: round2(grossEv),
    gas_cost_usd: round2(gasCost),
    gas_per_tx_usd: round2(gasPerTx),
    n_tx: nTx,
    fee_cost_usd: round2(feeCost),
    opp_cost_usd: round2(oppCost),
    total_cost_usd: round2(totalCost),
    hours: round2(hours),
    net_ev_usd: round2(netEv),
    net_per_hour: round2(netPerHour),
    ann_roi_pct: round2(annRoiPct),
    hold_days: holdDays,
    best_chain: bestChain,
    verdict,
  };
}

export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's official page.`;
  return s;
}

function fmtDollars(v: number): string {
  if (Math.abs(v) >= 100) return `$${Math.round(v).toLocaleString('en-US')}`;
  return `$${v.toFixed(2)}`;
}

function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  const cap = fmtDollars(capital);
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) {
    return `Supply ${cap} of USDC or blue-chip collateral to ${name} on ${chain}, draw a small low-LTV borrow, and repay part of it to log both supply and borrow activity.`;
  }
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) {
    return `Provide ${cap} of liquidity to ${name}'s primary pool on ${chain}, stake the LP receipt if supported, and keep the position active through snapshots.`;
  }
  if (c.includes('bridge') || c.includes('canonical')) {
    return `Bridge ${cap} of USDC onto ${chain} through ${name}, then execute one follow-up swap or deposit on the destination chain.`;
  }
  if (c.includes('staking') || c.includes('restak')) {
    return `Stake ${cap} of the chain's base asset through ${name} on ${chain} and keep the receipt token in the same farming wallet.`;
  }
  if (c.includes('perpetual') || c.includes('derivative') || c.includes('options')) {
    return `Deposit ${cap} of USDC margin on ${name} (${chain}), execute a small delta-hedged trade, and keep margin active without excessive leverage.`;
  }
  if (c.includes('prediction')) {
    return `Deposit ${cap} into ${name} on ${chain}, place small balanced market positions across active events, and settle them cleanly.`;
  }
  if (c.includes('curator') || c.includes('allocator') || c.includes('onchain capital')) {
    return `Allocate ${cap} into a core ${name} vault on ${chain} and hold the vault share token continuously in the farming wallet.`;
  }
  if (c.includes('stable') || c.includes('basis')) {
    return `Mint or deposit ${cap} into ${name}'s core stable or basis-yield product on ${chain} and retain the receipt token in the same wallet.`;
  }
  if (c.includes('rwa')) {
    return `Mint or deposit ${cap} into ${name}'s yield-bearing RWA instrument on ${chain} and hold the balance in the farming wallet.`;
  }
  if (c.includes('insurance')) {
    return `Provide ${cap} of underwriting capital or active cover on ${name} (${chain}) and keep the policy active across snapshots.`;
  }
  if (c.includes('farm') || c.includes('vault')) {
    return `Deposit ${cap} into ${name}'s flagship vault on ${chain} and hold the receipt shares until the hold window completes.`;
  }
  return `Deposit ${cap} of USDC into ${name}'s primary contract on ${chain} and keep the position open for the qualifying window.`;
}

export function farmSteps(p: SnapshotProtocol, age: number | null, econ?: FarmEconomics): FarmStep[] {
  const e = econ ?? computeFarmEconomics(p, Math.max(1, Math.round(p.tvl_usd * 0.22)), 0.5, age, 40, DEFAULT_CAPITAL_USD);
  const chain = e.best_chain;
  const secondChain = p.chains.find((c) => c !== chain) ?? null;
  const weeks = Math.ceil(e.hold_days / 7);
  const setupGas = round2(2 * e.gas_per_tx_usd);
  const weeklyGas = round2(weeks * e.gas_per_tx_usd);
  const exitGas = round2(2 * e.gas_per_tx_usd);
  const weeklyMins = Math.round(weeks * 9);
  const flowNote = p.change_7d === null
    ? 'unreported 7d TVL flow'
    : `${p.change_7d >= 0 ? '+' : ''}${p.change_7d.toFixed(1)}% 7d TVL flow`;

  return [
    {
      text: `Create a dedicated farming wallet on ${chain}, store its seed phrase offline, and fund it with ${fmtDollars(e.capital_usd)} plus a ${fmtDollars(e.gas_cost_usd)} native gas buffer (${e.n_tx} planned transactions at ~${fmtDollars(e.gas_per_tx_usd)}/tx).`,
      cost: `${fmtDollars(e.gas_per_tx_usd)} gas for initial wallet funding`,
      time: '10 minutes',
    },
    {
      text: `Verify ${p.name}'s official domain, contract addresses, and security audits, and confirm ${p.name} still has no token on record before approving any token allowance.`,
      cost: '$0.00 (read-only verification)',
      time: '10 minutes',
    },
    {
      text: `Route ${fmtDollars(e.capital_usd)} of working capital onto ${chain}${secondChain ? ` (lowest-gas option among ${p.chains.length} supported chains; secondary chain ${secondChain})` : ''}, leaving a small gas reserve for weekly transactions and exit.`,
      cost: `~${fmtDollars(e.gas_per_tx_usd)} gas on ${chain} plus any bridge spread`,
      time: '10 minutes',
    },
    {
      text: actionFor(p, e.capital_usd, chain),
      cost: `${fmtDollars(e.capital_usd)} deployed capital, ~${fmtDollars(setupGas)} setup gas, and ~${fmtDollars(e.fee_cost_usd)} protocol/slippage fee`,
      time: '15 minutes to enter',
    },
    {
      text: `Execute one organic qualifying action per week on ${chain}${secondChain ? ` (and optionally once on ${secondChain})` : ''} for ${weeks} weeks — such as compounding, rebalancing, swapping, or governance voting — to remain active across snapshots.`,
      cost: `~${fmtDollars(weeklyGas)} total weekly gas (${weeks} tx at ~${fmtDollars(e.gas_per_tx_usd)}/tx)`,
      time: `${weeklyMins} minutes total (~9 minutes per week)`,
    },
    {
      text: `Hold the core position for at least ${e.hold_days} days without full withdrawal so time-weighted points accrue, while checking protocol TVL (${flowNote}) each week for risk events.`,
      cost: `${fmtDollars(e.capital_usd)} locked capital plus ~${fmtDollars(e.opp_cost_usd)} opportunity cost (3% p.a. over ${e.hold_days} days)`,
      time: `${e.hold_days} days passive hold`,
    },
    {
      text: `Open ${p.name}'s official points or rewards portal directly from its verified site near day ${e.hold_days}; claim only through published official contracts and never via chat or email links.`,
      cost: `~${fmtDollars(e.gas_per_tx_usd)} claim gas if a token launches ($0.00 to check)`,
      time: '10 minutes',
    },
    {
      text: `Log wallet address, timestamps, transaction hashes, and realized costs (model estimate: ${fmtDollars(e.total_cost_usd)} all-in over ${e.hours.toFixed(2)}h, verdict ${e.verdict}), then unwind in two staged withdrawals on ${chain}.`,
      cost: `~${fmtDollars(exitGas)} exit gas (${fmtDollars(e.total_cost_usd)} estimated total farm cost)`,
      time: '15 minutes to log and unwind',
    },
  ];
}

// ------------------------------------------------------------------ 8. Board, Radar & Parity Verification

export function liveRows(snapshot: Snapshot, partition?: UniversePartition): LiveRow[] {
  const part = partition ?? classifyUniverse(snapshot);
  return part.liveNonCex
    .slice()
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd || cmpSlug(a.slug, b.slug))
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
      clean_peer: isCleanLivePeer(p),
    }));
}

export function radarRow(row: BoardRow): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    mcap_usd: row.mcap_usd,
    listed_at: row.listed_at,
    age_days: row.age_days,
    lane: row.lane,
    implied_value_usd: row.implied_value_usd,
    conditional_value_usd: row.conditional_value_usd,
    cond_p25_usd: row.model.cond_p25_usd,
    cond_p75_usd: row.model.cond_p75_usd,
    launch_odds: row.launch_odds,
    ev_p25_usd: row.ev_p25_usd,
    ev_p75_usd: row.ev_p75_usd,
    rank_p10: row.rank_p10,
    rank_p50: row.rank_p50,
    rank_p90: row.rank_p90,
    rank_width: row.rank_width,
    top20_prob: row.top20_prob,
    cat_mult: row.model.category_multiplier,
    growth_multiplier: row.model.growth_multiplier,
    maturity_multiplier: row.model.maturity_multiplier,
    farm_net_ev_usd: row.farm_net_ev_usd,
    farm_net_per_hour_usd: row.farm_net_per_hour_usd,
    farm_verdict: row.farm_verdict,
    farm_gross_usd: row.farm_gross_usd,
    farm_cost_usd: row.farm_cost_usd,
    farm_gas_usd: row.model.farm_gas_usd,
    farm_fee_usd: row.model.farm_fee_usd,
    farm_opp_usd: row.model.farm_opp_usd,
    farm_hours: row.farm_hours,
    hold_days: row.model.hold_days,
    best_chain: row.model.best_chain,
    farm_steps: row.farm_steps,
  };
}

export function verifyBoardParity(board: readonly BoardRow[], radar: RadarData): ParityReport {
  const mismatches: string[] = [];
  if (board.length !== radar.rows.length) {
    mismatches.push(`row count mismatch: board=${board.length}, radar=${radar.rows.length}`);
  }
  const n = Math.min(board.length, radar.rows.length);
  for (let i = 0; i < n; i++) {
    const b = board[i]!;
    const r = radar.rows[i]!;
    if (b.slug !== r.slug || b.rank !== r.rank || b.implied_value_usd !== r.implied_value_usd) {
      mismatches.push(`row ${i + 1} (${b.slug}): board/radar mismatch`);
      continue;
    }
    // Re-score from exported size_curve and launch_odds_fit to prove exact reproducibility
    const pred = predictSizeCurve(r, radar.as_of, radar.size_curve);
    const odds = predictLaunchOdds(r, radar.as_of, radar.launch_odds_fit);
    const ev = Math.max(1, Math.round(pred.conditional_value_usd * odds));
    if (ev !== b.implied_value_usd) {
      mismatches.push(`row ${i + 1} (${b.slug}): recomputed ev=${ev} !== board=${b.implied_value_usd}`);
    }
  }
  return {
    ok: mismatches.length === 0 && board.length === radar.board_size,
    checked: n - mismatches.length,
    total: board.length,
    mismatches,
  };
}

export function buildBoard(snapshot: Snapshot, model: ModelConstants = MODEL): BoardRow[] {
  return buildRadar(snapshot, model).board;
}

export function buildRadar(snapshot: Snapshot, model: ModelConstants = MODEL): { board: BoardRow[]; radar: RadarData } {
  const partition = classifyUniverse(snapshot);
  const { sizeFit, oddsFit, validation } = evaluateOOS(snapshot, partition);
  const wlSet = new Set(snapshot.watchlist);
  const chosen = partition.ranked;

  const bootMap = runBootstrapRanks(snapshot, chosen, partition, sizeFit, oddsFit, 200);

  const scored = chosen.map((p) => {
    const age = ageDays(snapshot.as_of, p.listed_at);
    const sizePred = predictSizeCurve(p, snapshot.as_of, sizeFit);
    const odds = predictLaunchOdds(p, snapshot.as_of, oddsFit);
    const implied = Math.max(1, Math.round(sizePred.conditional_value_usd * odds));
    const boot = bootMap.get(p.slug) ?? {
      rank_p10: 1,
      rank_p50: 1,
      rank_p90: chosen.length,
      rank_width: Math.max(0, chosen.length - 1),
      top20_prob: 0,
      ev_p25: implied,
      ev_p75: implied,
    };
    const econ = computeFarmEconomics(p, sizePred.conditional_value_usd, odds, age, boot.rank_width, model.default_capital_usd);
    const rawGrowth = clamp(finite(p.change_7d, 0), -60, 120);
    return { p, age, sizePred, odds, implied, boot, econ, rawGrowth };
  });

  scored.sort((a, b) => b.implied - a.implied || cmpSlug(a.p.slug, b.p.slug));

  const board: BoardRow[] = scored.map((s, idx) => ({
    rank: idx + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token',
    lane: wlSet.has(s.p.slug) ? 'watchlist' : 'early',
    age_days: s.age,
    implied_value_usd: s.implied,
    conditional_value_usd: s.sizePred.conditional_value_usd,
    launch_odds: s.odds,
    ev_p25_usd: s.boot.ev_p25,
    ev_p75_usd: s.boot.ev_p75,
    rank_p10: s.boot.rank_p10,
    rank_p50: s.boot.rank_p50,
    rank_p90: s.boot.rank_p90,
    rank_width: s.boot.rank_width,
    top20_prob: s.boot.top20_prob,
    farm_net_ev_usd: s.econ.net_ev_usd,
    farm_net_per_hour_usd: s.econ.net_per_hour,
    farm_verdict: s.econ.verdict,
    farm_gross_usd: s.econ.gross_ev_usd,
    farm_cost_usd: s.econ.total_cost_usd,
    farm_hours: s.econ.hours,
    model: {
      version: MODEL_VERSION,
      base_multiple: model.base_multiple,
      growth_pct: round2(s.rawGrowth),
      growth_multiplier: s.sizePred.growth_mult,
      maturity_multiplier: s.sizePred.age_mult,
      chain_multiplier: s.sizePred.chain_mult,
      category_multiplier: s.sizePred.cat_mult,
      category_alpha: s.sizePred.cat_alpha,
      conditional_value_usd: s.sizePred.conditional_value_usd,
      cond_p25_usd: s.sizePred.cond_p25_usd,
      cond_p75_usd: s.sizePred.cond_p75_usd,
      launch_odds: s.odds,
      age_days: s.age,
      best_chain: s.econ.best_chain,
      hold_days: s.econ.hold_days,
      farm_gas_usd: s.econ.gas_cost_usd,
      farm_fee_usd: s.econ.fee_cost_usd,
      farm_opp_usd: s.econ.opp_cost_usd,
    },
    farm_steps: farmSteps(s.p, s.age, s.econ).map(stepText),
  }));

  const live = liveRows(snapshot, partition);
  const earlyCount = board.filter((r) => r.lane === 'early').length;

  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model,
    model_version: MODEL_VERSION,
    size_curve: sizeFit,
    launch_odds: oddsFit,
    launch_odds_fit: oddsFit,
    validation,
    ledger: partition.ledger,
    giants: partition.giants,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: earlyCount,
    live_size: live.length,
    rows: board.map(radarRow),
    live,
  };

  return { board, radar };
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
