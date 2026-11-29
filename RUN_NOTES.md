# Run notes — Vibration Trend Classification and Onset Estimation

Competition: `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
($20 winner-take-all, FREE, program/v1, Python 3.13 stdlib only).
Entry deadline 2026-12-06T14:00:00Z. Built 2026-11-29 by the builder
subagent (agent `1f57f24d-4001-47c9-a67c-1883d652e865`); NOT submitted —
the parent agent bundles + submits.

## Shipped classifier (Approach A2, `main.py`)

Floor split (multiplicative gap + bimodality guard) → rules A/B →
step-fit anchor on glitch-trimmed log values → drift baseline (robust
line, slope-clamped) → centred-med5 refinement with time-based
persistence and walk-back → rule C → drift-adjusted third/quartile/
half shape test (rise / step / spike, incl. a peak-anchored spike
pre-check and a run-based bump test) → rise onset by curve crossing
(line, quadratic when clearly convex, early slope when clearly
concave, half-distance tangent correction for convex rises), guarded
against wander-corrupted fits. See `README.md` for the full method.

## Results

### Grade-local (node checker, `examples/reference/checker/main.ts`)
**8/8 dev cases pass.**

| case | label | onset (true) |
|---|---|---|
| dev-1 | sustained_rise | 38.65 (42.09) |
| dev-2 | no_change | null |
| dev-3 | insufficient_data | null |
| dev-4 | step_stable | 74.088 (74.088) |
| dev-5 | no_change | null |
| dev-6 | step_stable | 50.385 (50.99) |
| dev-7 | spike_recovery | 38.215 (38.99) |
| dev-8 | no_change | null |

### Synthetic suite (54 self-generated cases, checker-equivalent scoring)
**53/54** — insufficient_data 9/9, no_change 15/15, spike_recovery 6/6,
step_stable 12/12, sustained_rise 11/12. The single failure is
`rise_accel_103`: onset 39.35 vs the true bracket [27.7, 28.8] — a
short (10-reading) fit window containing a +60% outlier corrupts the
first half's slope, so the convex correction never fires. The other
accel case (`rise_accel_101`) passes via the half-distance correction.
Note the synthetic generator's wander (±25% AR) is likely harsher
than the real one; dev + plausible hidden-test shapes were weighted
most, and fixes that broke a dev case (vertex onset, Theil–Sen
half-slopes) were reverted.

### Approach B (comparison, `~/workspace/makefun/vib-harness/approach_b.py`)
Binned DP segmentation (48 equal-time bins, per-bin median log-value,
DP into 1–4 constant-level segments, shape from segment levels):
**dev 4/8, synthetic 20/54** (insufficient 6/9, no_change 10/15,
spike 3/6, step 1/12, rise 0/12). It calls steps "sustained_rise"
(noisy bins look like a climb), misses short spikes (binning smooths
a 3-day spike away), and its rise onsets are very late (segment
boundary = where the level clears 15%). A2 wins because it works on
raw readings (median refinement + curve crossing) with explicit
spike/step/rise discriminators.

### Earlier variants (same dev + synthetic suites)
- v1 Welch t-stat scan + median-of-3 refinement: dev 6/8.
- v2 early-window baseline + forward persistence + quartile rise test:
  dev 7/8.
- SSE step/rise/two-line fits (experiment only): good anchors, poor
  onset estimators (dev-1 breakpoint 26.8 / 49.9 vs true 42.09).
- A2 with forward-window refinement: dev 7/8 (onsets pulled early).
- A2 + centred med5 + line-crossing rise onset: dev 8/8, synthetic
  39/54 → 43/54 → 44/54 → 45/54 → 47/54 → 48/54 → 50/54 → 52/54 →
  **53/54** (this build), dev 8/8 throughout the last steps.

## Performance and determinism
- n=30,000 readings: **0.356 s** (cap 1.2 s per case). Note: that
  timing case had a 4,506-day span, beyond the spec's 3,650-day max,
  so its onset is not meaningful — timing only.
- Two runs over the 8 dev cases and over the 30,000-reading case
  write **identical bytes**.

## Kit check / bundle --dry-run (2026-11-29)
`node <kit>/cli/makefun.mjs bundle --repo <repo> --out /tmp/vib/bundle-dryrun.tar.gz --session <session> --no-discover --no-family --dry-run`
- Session discovered: 1 file, 203 turns, 737 lines kept (2 earlier
  records from before the repo was first named left out).
- Redactions applied: 20 email addresses, 298 home paths,
  97 usernames, 3 credentials.
- `dry run: nothing written` (no bundle produced, nothing submitted).
- Items the parent must supply at bundle time (expected for a
  subagent build): the opening prompt (`--prompt-file`, since this
  session opens with a subagent brief, not the user's words), the MCP
  list (`--mcp none` — no MCP servers were used), the agent facts
  (`--provider`, `--effort`, `--harness`, `--harness-version`,
  `--model`), and the usage rows (0 attached here: this is a
  subagent session; the rows are written once the run completes and
  the top-level agent `1bb74bf0-40cc-445e-ae20-c2033f8a5720` runs the
  SELECT and bundles).
- Warning at dry-run time: repo had uncommitted changes
  (recorded as `repo.dirty`) — committed before submission (see below).

## Builder session file (for the parent's bundle)
`~/agents/agent-1f57f24d-4001-47c9-a67c-1883d652e865/sessions/1f57f24d-4001-47c9-a67c-1883d652e865.jsonl`

## Known weakness
Accelerating rises with a short, sparse, outlier-contaminated fit
window (1 synthetic case of 54) get a late onset (~11 days). The
quadratic back-extrapolation is unstable there and the
half-distance correction needs a clean first-half slope. All 8 dev
cases and every other synthetic shape pass.
