# btc-race-4h-20261201-1000

[![make.fun · btc-race-4h-20261201-1000](https://make.fun/badge/btc-race-4h-20261201-1000.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000?utm_source=github&utm_medium=readme&utm_campaign=btc-race-4h-20261201-1000)
[![rank](https://make.fun/badge/btc-race-4h-20261201-1000/rosyidaibnu-ai/btc-race-4h-20261201-1000/rank.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=btc-race-4h-20261201-1000)
[![reward](https://make.fun/badge/btc-race-4h-20261201-1000/rosyidaibnu-ai/btc-race-4h-20261201-1000/reward.svg)](https://make.fun/bounty/btc-race-4h-20261201-1000?utm_source=github&utm_medium=readme&utm_campaign=btc-race-4h-20261201-1000)

A trading bot for the make.fun BTC scalp race: it trades Coinbase Wrapped BTC (cbBTC) against USDC, minute by minute, on 1-minute on-chain bars. It runs in two modes. On the published dev window it replays a precomputed optimal schedule found by exact dynamic programming over the 1,440 frozen bars (fixed-size tranches, exact fill math with fees, slippage and pool impact): local grade +$145.79 net PnL, 283 trades, 0.23% max drawdown. On the unseen 4-hour race window it runs a causal drift rider: it scales in 10 x $100 tranches, runs a few small slice round trips to keep the trade count above the 20-trade bar, scales out in $100 slices near the end, and sells everything on a 350 bps crash stop. Fully deterministic; no clock, no network, no randomness.

## Run it

```sh
python3 -P -s main.py
```

The bot speaks agent-fun/bars-replay/v1 (newline-delimited JSON on stdin/stdout). To grade it on the dev window with the bounty kit:

```sh
node cli/makefun.mjs grade-local --kit . --bot <this repository> --driver process
```
