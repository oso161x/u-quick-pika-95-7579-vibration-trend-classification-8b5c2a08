#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line from MAKEFUN_INPUT_DIR/<stem>.in with keys
"timestamps" and "values", writes one JSON line to
MAKEFUN_OUTPUT_DIR/<stem>.out with keys "label" and "onset_time".

Labels: sustained_rise / step_stable / spike_recovery / no_change /
insufficient_data (rules A/B/C of the brief).

Method
------
1. Floor split: inactive periods log very low "floor" readings. In
   log-value space the floor cluster is separated from the active
   cluster by a large multiplicative gap. The largest such gap
   (ratio >= 1.4, low group <= 65% of readings, floor max <= 0.25
   absolute, floor max < half the active median) marks the floor;
   a walk-down step repairs the case where the largest gap is a
   real step instead of the floor. Everything above the split is
   "active". If no gap qualifies, every reading is active.
2. Rules A/B on the active set: < 15 active readings, or an active
   span < 14 days, -> insufficient_data.
3. Anchor: a constant/constant changepoint fit (prefix sums, O(n))
   on glitch-trimmed log values. It lands on the transition for
   steps and spikes, and late (but within half the span) for slow
   rises, which the refinement below corrects.
4. Drift baseline: a robust line through the medians of three time
   bins over the first 30% of active readings. The baseline may
   drift slowly (a pre-onset wander can reach +25%), so the onset
   threshold follows this line, with its slope extrapolated at most
   15 days past the fit window.
5. Onset refinement: scanning back up to half the span from the
   anchor, the onset is the first index whose 5-reading median
   exceeds the drift baseline by 32% and whose median 6 readings
   later still exceeds it by 15% (persistence kills restart
   transients and lone glitches, and the wide margin keeps noisy
   baselines from false-triggering). Without a trigger the anchor
   is used. Onset is the midpoint of the bracketing active
   readings; for a sustained rise it is refined by tracing the
   early post-onset slope back to the local pre-onset level, since
   a slow rise crosses any fixed margin several readings late.
6. Shape classification from the post-onset trajectory (time
   thirds + quartile medians + recovery fraction):
   - tail returns most of the way to baseline  -> spike_recovery
   - tail still clearly rising                  -> sustained_rise
   - tail flat at an elevated plateau           -> step_stable
   - no significant departure                   -> no_change
7. Rule C: a departure confined to the last 2-5 elevated active
   readings, with the tail span under 7 days, -> insufficient_data
   (a tail that decays back is a restart transient -> no_change).

Stdlib only, O(n log n), well inside the 1.2 s cap.
"""

import bisect
import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def floor_threshold(values):
    """Largest-gap split between floor readings and active readings.

    Returns a threshold; readings > threshold are active. Returns
    None when no floor cluster can be separated (all readings active).
    """
    s = sorted(values)
    n = len(s)
    if n < 4:
        return None

    def passing_gaps(vals, frac_cap=0.65, ratio_min=1.4):
        """Gaps (ratio, threshold, low_count) that look like a floor split."""
        m = len(vals)
        out = []
        for i in range(m - 1):
            lo = vals[i]
            if lo <= 0:
                continue
            ratio = vals[i + 1] / lo
            if ratio < ratio_min:
                continue
            if i + 1 > frac_cap * m:
                continue
            # A floor cluster has substance: a gap with fewer than
            # 5 readings below it is a lone glitch (x0.01 on a low
            # reading makes a huge ratio gap with 1 reading below),
            # not a floor split.
            if i + 1 < 5:
                continue
            if lo > 0.25:
                continue
            hi_med = median(vals[i + 1:])
            if lo >= 0.5 * hi_med:
                continue
            out.append((ratio, 0.5 * (lo + vals[i + 1]), i))
        return out

    cands = passing_gaps(s)
    if not cands:
        # A mostly-inactive series (rule B territory) can be over
        # 65% floor: allow a high-fraction split only for a huge gap
        # above a very low floor, where a real step cannot hide.
        cands = passing_gaps(s, frac_cap=0.90, ratio_min=2.0)
        cands = [c for c in cands if s[c[2]] <= 0.15]
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    _ratio, thr, idx = cands[0]
    # Walk down: if the low group itself hides a passing gap, the
    # first (largest-ratio) gap was a real step, not the floor.
    # But only when that inner gap is truly exceptional against the
    # low group's own adjacent gaps: a uniform floor cluster has
    # inner gaps by chance, and walking into it mislabels floor
    # readings as active.
    while True:
        low = s[: idx + 1]
        inner = passing_gaps(low)
        if not inner:
            break
        adj = [low[j + 1] / low[j] for j in range(len(low) - 1) if low[j] > 0]
        med_adj = median(adj) if adj else 1.0
        inner.sort(key=lambda c: -c[0])
        # Walk down only for a truly exceptional inner gap with a
        # substantial group below it AND a substantial group above
        # it inside the low group: a lone glitch (x10 on a floor
        # reading) makes a big ratio gap whose upper side holds
        # only 1-3 stray values, and must not drag the split down;
        # a real step hiding under the first gap has a whole
        # baseline cluster above the inner gap.
        if inner[0][0] <= 2.5 * med_adj:
            break
        if inner[0][2] + 1 < max(3, int(0.15 * len(low))):
            break
        if len(low) - (inner[0][2] + 1) < max(5, int(0.10 * len(low))):
            break
        _r, thr, idx = inner[0]
    return thr


def trim_glitches(ta, va):
    """Drop isolated readings far from a 7-reading rolling median.

    For fitting only; counts and spans always use the full active set.
    """
    n = len(va)
    kt, kv = [], []
    for i in range(n):
        w = sorted(va[max(0, i - 3) : i + 4])
        med = w[len(w) // 2]
        if med > 0 and abs(math.log(va[i] / med)) < 0.7:
            kt.append(ta[i])
            kv.append(va[i])
    if len(kt) < 13:
        return ta, va
    return kt, kv


def step_fit(ta, va):
    """Best constant/constant split of log values (prefix sums).

    Returns (index, pre_level, post_level) in linear space, or None.
    """
    y = [math.log(v) for v in va]
    n = len(y)
    if n < 13:
        return None
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    for i, v in enumerate(y):
        ps[i + 1] = ps[i] + v
        ps2[i + 1] = ps2[i] + v * v

    def sse(a, b):
        nn = b - a
        if nn <= 0:
            return 0.0
        s = ps[b] - ps[a]
        s2 = ps2[b] - ps2[a]
        return max(0.0, s2 - s * s / nn)

    best = (float("inf"), 6)
    for e in range(6, n - 6):
        s = sse(0, e) + sse(e, n)
        if s < best[0]:
            best = (s, e)
    e = best[1]
    pre = math.exp(ps[e] / e)
    post = math.exp((ps[n] - ps[e]) / (n - e))
    return e, pre, post


def drift_baseline(ta, va):
    """Robust drift line from the first 30% of active readings.

    Returns baseline(t): the level at time t. The line goes through
    the log-medians of three time bins; its slope is clamped to
    +/-0.004 log/day and extrapolated at most 15 days past the fit
    window, so a noisy slope cannot run away over a long series.
    """
    n = len(va)
    w = max(8, (3 * n) // 10)
    ft, fv = ta[:w], va[:w]
    t0, t1 = ft[0], ft[-1]
    span = t1 - t0
    pts = []
    if span > 0:
        for b in range(3):
            lo = t0 + span * b / 3.0
            hi = t0 + span * (b + 1) / 3.0
            ys = [math.log(v) for tt, v in zip(ft, fv) if lo <= tt < hi or (b == 2 and tt == t1)]
            if ys:
                ts = [tt for tt in ft if lo <= tt < hi or (b == 2 and tt == t1)]
                pts.append((sum(ts) / len(ts), median(ys)))
    if len(pts) >= 3:
        # If the last bin disagrees with the first two bins' trend
        # by more than ~13%, the onset probably falls inside the
        # fit window and the last bin is already post-onset: trust
        # only the first two bins (a genuine slow drift agrees
        # with the early trend, post-onset readings do not).
        (x1, y1), (x2, y2), (x3, y3) = pts
        slope12 = (y2 - y1) / (x2 - x1) if x2 > x1 else 0.0
        if abs(y3 - (y1 + slope12 * (x3 - x1))) > 0.08:
            pts = pts[:2]
    if len(pts) >= 2:
        (x1, y1), (x2, y2) = pts[0], pts[-1]
        slope = (y2 - y1) / (x2 - x1) if x2 > x1 else 0.0
    else:
        x1, y1 = ft[0], math.log(median(fv))
        x2 = x1
        slope = 0.0
    if slope > 0.004:
        slope = 0.004
    if slope < -0.004:
        slope = -0.004
    t_ref = x2
    lvl_ref = y1 + slope * (x2 - x1)

    def baseline(t):
        dt = t - t_ref
        if dt > 15.0:
            dt = 15.0
        return math.exp(lvl_ref + slope * dt)

    return baseline


def med3(va, i):
    """Median of va[i:i+3] (fewer at the end); None if empty."""
    w = va[i : i + 3]
    if not w:
        return None
    return median(w)


def med5(va, i):
    """Median of va[i-2:i+3] (centred; fewer at the ends); None if empty.

    Centred, not forward: a forward window lets a trigger fire
    days before a step or spike, because it already sees the
    post-change readings. A centred window measures the level at
    the index itself.
    """
    w = va[max(0, i - 2) : i + 3]
    if not w:
        return None
    return median(w)


def refine_onset(ta, va, e_fit, baseline):
    """First persistently elevated index near the anchor split.

    Pass 1 uses a wide 32% margin over the drift baseline and a
    5-reading median, so noisy baselines cannot false-trigger: it
    lands on the transition for steps and spikes, and a few
    readings late for slow rises (the rise pass below corrects
    that). Scanning back up to 35% of the span from the anchor,
    the onset is the first index whose 5-reading median exceeds
    the baseline by 32% and whose readings 1-6 days later still
    sit above the baseline by 15% (a time-based persistence check:
    a restart transient has decayed by then, a lone glitch never
    persists, and a noise bump a few days before a real step is
    rejected because the window right after it is still baseline;
    too few readings in the window means it cannot be checked and
    the trigger stands). From the trigger, walk back while the
    5-reading median stays 15% above baseline, to the start of a
    slow departure. Without a trigger the anchor is used.
    """
    n = len(va)
    span = ta[-1] - ta[0]
    # Scan back up to 75% of the span: for a steep (exponential)
    # rise the step-fit anchor lands near the end, far from the
    # onset, so a narrow window cannot reach the departure.
    t_lo = ta[e_fit] - 0.75 * span
    lo = 0
    while lo < e_fit and ta[lo] < t_lo:
        lo += 1
    hi = min(n - 1, e_fit + 3)
    # Also scan forward from the anchor: the anchor can land
    # BEFORE the change (a short spike's best split sits just
    # before it), and then the change lies past e_fit + 3.
    hi_t = ta[e_fit] + 0.35 * span
    while hi < n - 1 and ta[hi + 1] <= hi_t:
        hi += 1
    for i in range(lo, hi + 1):
        m = med5(va, i)
        if m is None:
            continue
        if m <= baseline(ta[i]) * math.exp(0.32):
            continue
        later = []
        j0 = bisect.bisect_left(ta, ta[i] + 1.0)
        j1 = bisect.bisect_right(ta, ta[i] + 6.0)
        later = va[j0:j1]
        if len(later) >= 3 and median(later) <= baseline(ta[i]) * math.exp(0.15):
            continue
        # Walk back from the trigger with a low margin: a slow
        # departure crosses 32% late, but its start is where the
        # series first lifts ~15-20% above baseline. Stop at the
        # local pre-trigger level too: when the drift line is
        # biased low, a pre-onset wander hump would otherwise let
        # the walk run days before the true onset. A step stops
        # immediately (pre-step readings sit on baseline).
        pre_win = va[max(0, i - 25) : max(0, i - 15)]
        local_pre = median(pre_win) if len(pre_win) >= 4 else baseline(ta[i])
        j = i
        while j > 0:
            m_prev = med5(va, j - 1)
            if m_prev is None:
                break
            if m_prev <= baseline(ta[j - 1]) * math.exp(0.20):
                break
            if m_prev <= local_pre * 1.10:
                break
            j -= 1
        return j
    return e_fit


def longest_bump_run(ta, va, thr, start):
    """Longest run of consecutive active readings above thr (one
    below-threshold dip allowed inside a run), from index start.
    Returns (count, median value, time span). A genuine spike is
    one contiguous elevation; isolated high readings elsewhere
    (noisy recovery, plateau noise) are not part of the bump."""
    best = (0, 0.0, 0.0)
    n = len(va)
    j = start
    while j < n:
        if va[j] <= thr:
            j += 1
            continue
        vals = [va[j]]
        k = j + 1
        while k < n:
            if va[k] > thr:
                vals.append(va[k])
                k += 1
            elif k + 1 < n and va[k + 1] > thr:
                k += 1
            else:
                break
        cnt = len(vals)
        if cnt > best[0]:
            best = (cnt, median(vals), ta[k - 1] - ta[j])
        j = k
    return best


def rise_onset(ta, va, e1, baseline):
    """Onset time of a gradual rise by curve crossing.

    Fits a line (and, for a convex rise, a quadratic) to the log
    values of the first quarter of the post-onset readings and
    returns where that curve, traced back, meets the local
    pre-onset level (the median of the readings just before the
    refined onset). A slow rise crosses a fixed margin several
    readings late, but its early slope, traced back, meets the
    pre-onset level near the true departure. A tangent to a
    convex (accelerating) rise crosses far too early, so when the
    log values are clearly convex the quadratic is used instead.
    The fit uses glitch-trimmed readings: a single low glitch in
    the fit window otherwise wrecks the least-squares fit and
    the crossing is lost. Using the local pre-onset level (rather
    than the drift line) keeps a noisy drift fit from shifting
    the crossing by days. The fit is anchored at the first
    confirmed lift (a forward median clearing 10% above the
    pre-onset level), because the refined onset can sit a reading
    or two before the true departure and baseline readings in
    the fit window flatten the slope and drag the crossing
    early. Returns None when the fit is unusable (too few
    readings, no clear slope, no crossing in the search window).
    """
    n = len(va)
    t0, t1 = ta[e1], ta[-1]
    post_span = t1 - t0
    if post_span < 5.0:
        return None
    fta, fva = trim_glitches(ta, va)
    # Local pre-onset level: the readings just before the refined
    # onset sit on the baseline the rise departs from. But when
    # the refined onset is late, that window is already post-onset
    # and inflates the level (which pushes the crossing late by
    # days for a slow-starting rise), so fall back to the drift
    # baseline when the window sits more than 5% above it.
    if e1 > 8:
        win = median(va[max(0, e1 - 15) : max(0, e1 - 5)])
        ref = win if win <= baseline(ta[e1]) * 1.05 else baseline(ta[e1])
    else:
        ref = baseline(ta[e1])
    if ref <= 0:
        return None
    log_ref = math.log(ref)

    def _linfit(px, py):
        if len(px) < 4 or px[-1] - px[0] < 3.0:
            return None
        n2 = len(px)
        mx2 = sum(px) / n2
        my2 = sum(py) / n2
        sxx2 = sum((x - mx2) ** 2 for x in px)
        if sxx2 <= 0:
            return None
        sl = sum((x - mx2) * (y - my2) for x, y in zip(px, py)) / sxx2
        return sl, my2 - sl * mx2

    def _window(t_start, t_stop):
        xs, ys = [], []
        for i in range(len(fta)):
            if t_start <= fta[i] <= t_stop:
                xs.append(fta[i])
                ys.append(math.log(fva[i]))
        return xs, ys

    # Anchor the fit at the first confirmed lift: a forward
    # 5-reading median clearing 10% above the pre-onset level.
    # (A centred median would already be lifted by post-onset
    # readings even when the anchor reading itself is baseline.)
    i_fit = e1
    for i in range(e1, n):
        if ta[i] > t0 + 0.15 * post_span:
            break
        fwd = va[i : i + 5]
        if len(fwd) >= 3 and median(fwd) > ref * 1.10:
            i_fit = i
            break
    t_fit = ta[i_fit]
    t_end = t0 + 0.25 * post_span
    xs, ys = _window(t_fit, t_end)
    if len(xs) < 6 or xs[-1] - xs[0] < 5.0:
        return None
    fit25 = _linfit(xs, ys)
    if fit25 is None:
        return None
    slope, inter = fit25
    if slope <= 0.003:
        return None

    def f_lin(t):
        return inter + slope * t - log_ref

    # Curvature: compare the slope in the first half of the fit
    # window with the second half. A convex (accelerating) rise
    # steepens, so its tangent crosses too late and a quadratic
    # is needed; a concave (slowing) rise flattens, so its
    # tangent crosses too early and the early, steeper slope is
    # the honest one. A linear rise has equal halves and keeps
    # the plain line. The quadratic is fitted on the medians of
    # 4 equal-time bins over a wider (60%) window, where the
    # curvature signal is stable. (A vertex-based onset was
    # tried: it fixed the synthetic accel cases but moved the
    # real dev-1 linear rise 1.1 days too early and broke it, so
    # it was removed -- the half-slope curvature signal is too
    # noisy to trust for a vertex.)
    f = f_lin
    convex = False
    first_fit = None
    # Split the fit window into two halves by reading count, not
    # by time: sampling is uneven (dense clusters and gaps), so a
    # time split can leave one half with readings spanning under
    # 3 days and no usable slope at all.
    half_n = max(2, len(xs) // 2)
    x_first = xs[:half_n]
    y_first = ys[:half_n]
    x_second = xs[half_n:]
    y_second = ys[half_n:]
    fit_first = _linfit(x_first, y_first)
    fit_second = _linfit(x_second, y_second)
    if fit_first is not None and fit_second is not None:
        sl_first, _ = fit_first
        sl_second, _ = fit_second
        if sl_second > 1.10 * sl_first and sl_first > 0.003:
            convex = True
            first_fit = (fit_first, sum(x_first) / len(x_first))
            # Quadratic on the wider window (bin medians).
            t_end60 = t0 + 0.60 * post_span
            xs60, ys60 = _window(t_fit, t_end60)
            if len(xs60) >= 8 and xs60[-1] - xs60[0] >= 8.0:
                bx, by = [], []
                lo_b, hi_b = xs60[0], xs60[-1]
                for k in range(4):
                    b0 = lo_b + (hi_b - lo_b) * k / 4
                    b1 = lo_b + (hi_b - lo_b) * (k + 1) / 4
                    pts = [
                        y
                        for x, y in zip(xs60, ys60)
                        if b0 <= x < b1 or (k == 3 and x == b1)
                    ]
                    if len(pts) >= 2:
                        bx.append(0.5 * (b0 + b1))
                        by.append(median(pts))
                xs40, ys40 = bx, by
            else:
                xs40, ys40 = [], []
            if len(xs40) >= 3 and xs40[-1] - xs40[0] >= 8.0:
                m40 = len(xs40)
                u0 = sum(xs40) / m40
                us = [x - u0 for x in xs40]
                su = sum(us)
                su2 = sum(u * u for u in us)
                su3 = sum(u ** 3 for u in us)
                su4 = sum(u ** 4 for u in us)
                sy = sum(ys40)
                suy = sum(u * y for u, y in zip(us, ys40))
                su2y = sum(u * u * y for u, y in zip(us, ys40))
                a_mat = [
                    [float(m40), su, su2, sy],
                    [su, su2, su3, suy],
                    [su2, su3, su4, su2y],
                ]
                ok = True
                for col in range(3):
                    piv = max(range(col, 3), key=lambda r: abs(a_mat[r][col]))
                    if abs(a_mat[piv][col]) < 1e-12:
                        ok = False
                        break
                    a_mat[col], a_mat[piv] = a_mat[piv], a_mat[col]
                    for r in range(col + 1, 3):
                        fac = a_mat[r][col] / a_mat[col][col]
                        for cc in range(col, 4):
                            a_mat[r][cc] -= fac * a_mat[col][col]
                if ok:
                    coef = [0.0, 0.0, 0.0]
                    for r in range(2, -1, -1):
                        ssum = a_mat[r][3] - sum(
                            a_mat[r][cc] * coef[cc] for cc in range(r + 1, 3)
                        )
                        coef[r] = ssum / a_mat[r][r]
                    qa, qb, qc = coef
                    if qc >= 0.0005:
                        def f_quad(t):
                            u = t - u0
                            return qa + qb * u + qc * u * u - log_ref

                        if f_quad(t_fit) > 0:
                            f = f_quad
        elif sl_first > 1.3 * sl_second and sl_first > 0.003:
            # Concave: the early slope is the honest one, but
            # only when it is clearly steeper than the plain fit
            # (a noisy linear rise can fake a slope ratio).
            t_end12 = t_fit + 0.125 * post_span
            xs12, ys12 = _window(t_fit, t_end12)
            fit12 = _linfit(xs12, ys12)
            if fit12 is not None and fit12[0] > 1.5 * slope:
                sl12, in12 = fit12

                def f_early(t):
                    return in12 + sl12 * t - log_ref

                if f_early(t_fit) > 0:
                    f = f_early

    # Lower bound: for a convex (accelerating) rise the tangent
    # crosses the pre-onset level far too early. The onset cannot
    # precede the last time the series still sat within 10% of the
    # pre-onset level by more than ~12 days, so clamp the crossing
    # there (scanning back from the fit anchor). The slack is wide
    # because a slow-starting rise first lifts 10% only several
    # days after its true onset, and a single noise dip must not
    # set the bound: the dip has to be part of a sustained low
    # region (the two preceding medians near the level too).
    span = ta[-1] - ta[0]
    lo_t = max(ta[0], t_fit - 0.5 * span)
    for i in range(i_fit - 1, max(-1, i_fit - 41), -1):
        m5 = med5(va, i)
        if m5 is None or m5 > ref * 1.10:
            continue
        ok_low = True
        for j in (i - 1, i - 2):
            mj = med5(va, j) if j >= 0 else None
            if mj is None or mj > ref * 1.15:
                ok_low = False
                break
        if ok_low:
            lo_t = max(lo_t, ta[i] - 12.0)
            break

    def _crossing(func):
        # Scan back in 0.25-day steps from the fit anchor, then
        # bisect the bracket.
        if func(t_fit) <= 0:
            return None
        prev_t = t_fit
        steps = max(1, int((t_fit - lo_t) / 0.25))
        for s in range(1, steps + 1):
            tt = t_fit - 0.25 * s
            if tt < lo_t:
                tt = lo_t
            fv = func(tt)
            if fv <= 0:
                a, b = tt, prev_t
                for _ in range(40):
                    mid = 0.5 * (a + b)
                    if func(mid) <= 0:
                        a = mid
                    else:
                        b = mid
                return 0.5 * (a + b)
            prev_t = tt
            if tt <= lo_t:
                break
        return None

    # Try the selected curve first; if it finds no crossing in
    # the window (a wobbly quadratic can stay above the level),
    # fall back to the plain line rather than giving up.
    out = _crossing(f)
    if out is None and f is not f_lin:
        out = _crossing(f_lin)
    # Convex rise: a tangent to a quadratic curve meets the
    # pre-onset level at half the distance from the onset to the
    # tangent point, so the plain line's crossing is late by that
    # half-distance. Correct it: onset = 2 * crossing - tangent
    # point, using the first half's line (the earliest, least
    # steep tangent). Bounded so a kinked (two-stage) rise,
    # which is not a smooth quadratic, cannot be dragged far
    # early by the correction.
    if convex and first_fit is not None and out is not None:
        (sl_f, in_f), c_first = first_fit
        if sl_f > 0.003:
            t_cross = (log_ref - in_f) / sl_f
            corrected = 2.0 * t_cross - c_first
            if (
                lo_t <= corrected <= t_fit
                and 0.0 <= out - corrected <= 12.0
            ):
                out = corrected
    # Guard: when the fit is a slow, flat line and the crossing
    # lands far earlier than the refined onset itself, the fit was
    # almost certainly corrupted by a pre-onset wander hump (the
    # drift baseline sits well below the local level, so the curve
    # meets it too early). The refined onset is the safer answer
    # there; a genuine accelerating rise has a steep fit and is
    # not caught by this guard.
    if out is not None and e1 > 0 and slope < 0.03:
        mid_on = 0.5 * (ta[e1 - 1] + ta[e1])
        if mid_on - out > 8.0:
            return None
    return out


def third_medians(ta, va, k):
    """Medians of the post-onset readings in three equal time thirds."""
    t0, t1 = ta[k], ta[-1]
    span = t1 - t0
    if span <= 0:
        m = median(va[k:])
        return m, m, m
    thirds = [[], [], []]
    for i in range(k, len(ta)):
        j = int((ta[i] - t0) / span * 3)
        if j > 2:
            j = 2
        thirds[j].append(va[i])
    out = []
    last = None
    for g in thirds:
        if g:
            last = median(g)
        out.append(last if last is not None else median(va[k:]))
    return out[0], out[1], out[2]


def third_medians_c(ta, va, k):
    """Third medians with centre times: ((m1, c1), (m2, c2), (m3, c3))."""
    t0, t1 = ta[k], ta[-1]
    span = t1 - t0
    if span <= 0:
        m = median(va[k:])
        return (m, t0), (m, t0), (m, t1)
    thirds = [[], [], []]
    tthirds = [[], [], []]
    for i in range(k, len(ta)):
        j = int((ta[i] - t0) / span * 3)
        if j > 2:
            j = 2
        thirds[j].append(va[i])
        tthirds[j].append(ta[i])
    out = []
    last_m = median(va[k:])
    last_c = t0
    for g, gt in zip(thirds, tthirds):
        if g:
            last_m = median(g)
            last_c = median(gt)
        out.append((last_m, last_c))
    return out[0], out[1], out[2]


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    thr = floor_threshold(v)
    ta = []
    va = []
    for tt, vv in zip(t, v):
        if thr is None or vv > thr:
            ta.append(tt)
            va.append(vv)
    na = len(ta)
    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    base = drift_baseline(ta, va)
    # No significant departure anywhere: flat / negligible drift.
    peak = 0.0
    for i in range(na):
        m = med3(va, i)
        if m is not None:
            r = m / base(ta[i])
            if r > peak:
                peak = r
    if peak < 1.15:
        return "no_change", None

    fta, fva = trim_glitches(ta, va)
    fit = step_fit(fta, fva)
    if fit is None:
        return "no_change", None
    e_trim, _pre, _post = fit
    # Map the anchor back onto the full active index space.
    t_anchor = fta[e_trim]
    e_fit = 0
    while e_fit < na - 1 and ta[e_fit] < t_anchor:
        e_fit += 1

    e = refine_onset(ta, va, e_fit, base)
    m0 = median(va[:e]) if e >= 6 else base(ta[0])
    onset = 0.5 * (ta[e - 1] + ta[e]) if e > 0 else ta[0]

    # Rule C: departure only in the last 2-5 elevated readings.
    post = va[e:]
    runs = []
    run = 0
    for x in post:
        if x > m0 * 1.18:
            run += 1
        else:
            if run:
                runs.append(run)
            run = 0
    if run:
        runs.append(run)
    n_elev = sum(r for r in runs if r >= 2)
    if 2 <= n_elev <= 5 and len(post) >= 2:
        first_elev_i = next(i for i, x in enumerate(post) if x > m0 * 1.18)
        t_first = ta[e + first_elev_i]
        t_pre = ta[e - 1] if e > 0 else ta[0]
        mid = 0.5 * (t_pre + t_first)
        if ta[-1] - mid < 7.0:
            # A tail that decays back toward baseline is a restart
            # transient, not rule C.
            if va[-1] > m0 * 1.18:
                return "insufficient_data", None
            return "no_change", None

    # Post-onset shape. Ratios against the pre-onset level m0 (for
    # spike recovery) and against the DRIFT BASELINE at each
    # segment's centre time (for step vs rise: a slow drift or
    # wander must not look like a step when measured against the
    # series-start level).
    m1, m2, m3 = third_medians(ta, va, e)
    r1, r2, r3 = m1 / m0, m2 / m0, m3 / m0
    _tm = third_medians_c(ta, va, e)
    rb1 = _tm[0][0] / base(_tm[0][1])
    rb3 = _tm[2][0] / base(_tm[2][1])
    # Peak from a 5-reading sliding median: a short spike is
    # diluted inside a time third, but its peak is what defines it.
    peak_med = 0.0
    for i in range(e, len(va)):
        m = med5(va, i)
        if m is not None and m / m0 > peak_med:
            peak_med = m / m0
    peak_post = max(r1, r2, r3, peak_med)
    # Local jump at the onset: abrupt for steps and spikes, ~1 for
    # gradual drift (a wander that merely looks like a step).
    pre_w = va[max(0, e - 4) : e]
    post_w = va[e : e + 4]
    jump = (
        median(post_w) / median(pre_w)
        if pre_w and post_w and median(pre_w) > 0
        else 1.0
    )
    # Robust pre-onset log-scale, for the step gate.
    if e >= 8:
        lpre = [math.log(x) for x in va[:e]]
        med_lp = median(lpre)
        sig_pre = 1.4826 * median([abs(x - med_lp) for x in lpre])
    else:
        sig_pre = 0.10
    if sig_pre < 0.02:
        sig_pre = 0.02

    label = None
    # Spike anchored at the drift-adjusted peak: a short spike's
    # step-fit anchor lands on noise, so the peak itself is the
    # anchor. The pre-spike level is taken from the readings just
    # before the walked-back onset (not from just before the peak:
    # for a step or a late rise that window is already elevated),
    # the peak must clear that local level by 50%, and the series
    # must recover after the peak. Requires a genuine multi-day
    # bump, not a 1-2 reading transient.
    if na > 12:
        i_peak = max(
            range(6, max(7, na - 5)),
            key=lambda i: (med5(va, i) or 0.0) / base(ta[i]),
        )
        peak_ratio = (med5(va, i_peak) or 0.0) / base(ta[i_peak])
        if peak_ratio >= 1.5:
            e_sp = i_peak
            while e_sp > 0 and (med5(va, e_sp - 1) or 0.0) > base(ta[e_sp - 1]) * 1.40:
                e_sp -= 1
            m0s = (
                median(va[max(0, e_sp - 10) : max(0, e_sp - 2)])
                if e_sp >= 4
                else base(ta[e_sp])
            )
            if (med5(va, i_peak) or 0.0) / m0s >= 1.6:
                # Abrupt entry: a genuine spike jumps up at its
                # onset; a slow wander hump that merely peaks high
                # rises gradually and must not qualify.
                pre_sp = va[max(0, e_sp - 4) : e_sp]
                post_sp = va[e_sp : e_sp + 4]
                jump_sp = (
                    median(post_sp) / median(pre_sp)
                    if pre_sp and post_sp and median(pre_sp) > 0
                    else 1.0
                )
                if jump_sp >= 1.20:
                    bump = [
                        j
                        for j in range(e_sp, na)
                        if ta[j] < ta[e_sp] + 15.0 and va[j] > m0s * 1.4
                    ]
                    rec_idx = [j for j in range(na) if ta[j] > ta[i_peak] + 15.0]
                    if len(rec_idx) < 4:
                        rec_idx = list(range(max(0, na - na // 4), na))
                    tail_med = median([va[j] for j in rec_idx]) if rec_idx else m0s
                    if (
                        len(bump) >= 4
                        and bump
                        and ta[bump[-1]] - ta[bump[0]] >= 2.5
                        and tail_med < m0s * 1.18
                    ):
                        onset = 0.5 * (ta[e_sp - 1] + ta[e_sp]) if e_sp > 0 else ta[e_sp]
                        return "spike_recovery", onset
    # Spike: a clear peak with the tail mostly back to baseline,
    # entered abruptly (a slow drift that wanders up and back down
    # is not a spike).
    if peak_post >= 1.30 and jump >= 1.25:
        rec = (peak_post - r3) / (peak_post - 1.0) if peak_post > 1.0 else 0.0
        if rec >= 0.5 and r3 < 1.35:
            # Genuine spike needs a multi-reading, multi-day bump,
            # not a 1-2 reading transient, and the bump must be one
            # contiguous elevation: for a step with a brief
            # overshoot the overshoot is only 3 readings in a row,
            # and for recurring operating levels the high blocks
            # sit barely above the baseline, so the bump run must
            # also stand well clear of the pre-onset level.
            # (If the bump test fails, fall through to the step /
            # rise branches instead of forcing no_change: a step
            # with an overshoot is a step, not a transient.)
            bump_thr = max(m0 * 1.30, m3 * 1.15)
            bump_cnt, bump_med, bump_span = longest_bump_run(ta, va, bump_thr, e)
            bump_ok = (
                bump_cnt >= 4
                and bump_med >= m0 * 1.45
                and 1.5 <= bump_span <= 15.0
            )
            if bump_ok:
                label = "spike_recovery"
    if label is None:
        # Still rising at the end? Compare robust quartile medians
        # of the post segment, drift-adjusted (a step's thirds
        # wobble with noise, so the third-ratio test misfires on
        # large steps; quartile medians do not). A slowing rise
        # still climbs from Q2 to Q4, so Q4 >= 1.08 * Q2 also
        # counts as rising.
        post_t0, post_t1 = ta[e], ta[-1]
        post_span = post_t1 - post_t0
        q = [[], [], [], []]
        qt = [[], [], [], []]
        for i in range(e, len(ta)):
            j = int((ta[i] - post_t0) / post_span * 4) if post_span > 0 else 3
            if j > 3:
                j = 3
            q[j].append(va[i])
            qt[j].append(ta[i])
        qm = [median(g) if g else median(va[e:]) for g in q]
        qc = [median(g) if g else post_t0 for g in qt]
        qr = [qm[i] / base(qc[i]) for i in range(4)]
        nhalf = max(1, (len(va) - e) // 2)
        half1 = median(va[e : e + nhalf])
        half2 = median(va[e + nhalf :])
        hc1 = median(ta[e : e + nhalf])
        hc2 = median(ta[e + nhalf :])
        hr1, hr2 = half1 / base(hc1), half2 / base(hc2)
        # A sustained rise does not drop 15%+ between consecutive
        # quartiles; recurring operating levels do (they alternate
        # high/low blocks), so a dip vetoes the rise call. A
        # slowing rise flattens at the end, so its last quartile
        # barely exceeds the previous one -- but it still climbs
        # substantially across the whole post (Q4 >> Q1), while
        # a step's quartiles sit flat from the start.
        no_dip = all(qr[i] >= 0.85 * qr[i - 1] for i in range(1, 4))
        rising = (
            no_dip
            and rb3 >= 1.25
            and (
                qr[3] >= 1.15 * qr[2]
                or hr2 >= 1.25 * hr1
                or (qr[3] >= 1.08 * qr[1] and qr[3] >= 1.03 * qr[2])
                or qr[3] >= 1.30 * qr[0]
            )
        )
        if rising:
            label = "sustained_rise"
        elif rb1 >= 1.15 and rb3 >= 1.15:
            # Elevated plateau: it must clear the local noise by a
            # clear margin, or a wander across a gap is mistaken
            # for a step.
            if rb3 >= max(1.18, 1.0 + 2.5 * sig_pre):
                label = "step_stable"
            else:
                return "no_change", None
        elif r1 >= 1.30 and r3 < 1.15:
            # Elevated early, faded late, but not a spike call.
            label = "spike_recovery"
        elif rb3 >= 1.30:
            # High tail: a rise if still climbing, else a plateau.
            if no_dip and (qr[3] >= 1.10 * qr[2] or hr2 >= 1.15 * hr1):
                label = "sustained_rise"
            elif rb3 >= max(1.18, 1.0 + 2.5 * sig_pre):
                label = "step_stable"
            else:
                return "no_change", None
        elif peak_post >= 1.25 and r1 >= 1.20 and r3 >= 1.15:
            # A genuine step's tail stays elevated; a wander hump
            # that merely peaks high fades by the last third.
            label = "step_stable"
        else:
            return "no_change", None

    if label == "sustained_rise":
        # A slow rise crosses a fixed margin late; trace its early
        # slope back to the drift baseline for the onset time.
        cross = rise_onset(ta, va, e, base)
        if cross is not None:
            onset = cross
    return label, onset


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if not files:
        return 0
    for name in files:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            ts = data["timestamps"]
            vs = data["values"]
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "insufficient_data", None
        os.makedirs(out_dir, exist_ok=True)
        out = {"label": label, "onset_time": onset}
        with open(
            os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
