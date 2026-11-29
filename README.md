# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/oso161x/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/oso161x/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun competition
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
($20 winner-take-all, program/v1, Python 3.13 stdlib only).

## Run

`main.py` reads one JSON line per `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) with keys `timestamps` + `values`, and writes one
JSON line per `.out` file in `MAKEFUN_OUTPUT_DIR` with keys `label` +
`onset_time`. Labels: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data` (rules A/B/C per `RULES.txt` in the kit).

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

No third-party dependencies, no network, deterministic output
(two runs write identical bytes), ~0.36 s for a 30,000-reading series
(cap is 1.2 s per case).

## Method (Approach A2, the shipped classifier)

1. **Floor split** — inactive periods log low floor readings; the
   largest multiplicative gap in the sorted values separates floor
   from active readings (with a bimodality guard so a lone glitch
   cannot fake a split, and a high-fraction fallback for
   mostly-inactive series).
2. **Rules A/B** — fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
3. **Anchor** — a constant/constant changepoint fit on
   glitch-trimmed log values locates the transition.
4. **Drift baseline** — a robust line through log-medians of the
   first 30% of active readings, slope-clamped, extrapolated at
   most 15 days.
5. **Refinement** — centred 5-reading medians, a 32% margin over the
   baseline, time-based persistence (kills restart transients and
   glitches), then a walk-back to the start of a slow departure.
6. **Rule C** — a departure confined to the last 2–5 elevated active
   readings is `insufficient_data`.
7. **Shape** — drift-adjusted third/quartile/half ratios separate a
   sustained rise (still climbing across the post, incl. slowing
   rises) from a step plateau and from a spike (one contiguous
   multi-day bump with recovery). A spike is also caught by a
   peak-anchored pre-check.
8. **Rise onset** — the post-onset trend (line, or quadratic when
   clearly convex, or the early slope when clearly concave) is
   traced back to the local pre-onset level; for a convex rise a
   half-distance tangent correction is applied. Guarded against
   wander-corrupted fits.

See `RUN_NOTES.md` for the approaches tried, the dev and synthetic
scores, and the kit check / dry-run results.
