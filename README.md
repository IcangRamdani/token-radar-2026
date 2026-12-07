# token-radar-2026

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/IcangRamdani/token-radar-2026/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/IcangRamdani/token-radar-2026/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Token Radar: 198 pre-token protocols ranked by implied value, with a farm plan for each one.

The board covers all 40 watchlist protocols (TVL at least $50M, no token on record) plus 158 more pre-token protocols below the floor — every rankable pre-token protocol in the sealed snapshot. Live-token protocols are set aside with their market caps, never mixed into the ranking.

## The model (radar-2)

```
implied = round(tvl_usd x 0.22
  x (1 + clamp(change_7d, -80, 150) / 100 x 0.7)
  x (0.55 + min(age_days, 1460) / 1460 x 0.45)
  x (1 + min(chains - 1, 4) x 0.02))
```

Implied value follows only from the snapshot's own figures: TVL, seven-day growth, age with no token, and chain breadth. No protocol name is special-cased. Wrapped, staked, bridged and exchange protocols are excluded from the ranking, as the watchlist rule requires.

The dashboard is a static, offline page: sort and filter the board, open any protocol for its model breakdown and its six-step farm plan (each step with a cost and a time), or switch to the live-token view.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json
```

That writes `board.json`, `data.js`, `dashboard/`, `screenshots/` and `dossier.json` into `out/`.

---

<sub>Entered on [make.fun](https://make.fun/?ref=icang003&utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
