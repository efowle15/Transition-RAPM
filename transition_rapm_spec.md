# Transition RAPM v3: model spec

This model rates NHL skaters at 5v5 on four things: exits from their own zone, entries into the offensive zone, and the opponents' version of each. It uses public play-by-play (pbp) and shift charts. It has three parts:

- A hidden Markov model (HMM) that infers which zone the puck was in between recorded events.
- A per-second ridge logistic regression with offense and defense terms for every skater.
- Conversions to per-60 rates and to territory (O-zone time).

Ratings in the benchmark files use 2023-24 through 2026-27 (games through Dec. 7, 2026), pooled with season decay.

The validation kit (files in this folder) is:

| File | What it is |
|---|---|
| `zone_model_params_2024-25_onward.json`, `zone_model_params_2023-24.json` | Fitted HMM parameters (section 3) |
| `zone_model_fit_check_2025-26.csv` | Observed vs. predicted gap endings, constant-rate vs. binned HMM |
| `worked_game_2025020500_gaps.csv` | Every gap between anchors for MTL @ NYR, Dec. 13, 2025 |
| `worked_game_2025020500_zone_posterior.csv` | Per-second zone posteriors for that game (5v5 seconds only) |
| `worked_game_2025020500_rows.csv` | Every un-aggregated model row for that game |
| `benchmark_league_counts.csv` | Season-level exposure and event counts |
| `benchmark_context_exit_logistic.csv`, `benchmark_context_entry_logistic.csv`, `benchmark_context_territory.csv` | Fitted context coefficients |
| `benchmark_players.csv` | 22 players spread across the range: raw logits, per-60 rates, territory |
| `benchmark_reliability_odd_even.csv`, `benchmark_year_over_year.csv`, `benchmark_territory_odd_even_2025-26.csv` | Stability results |

The fastest check is to rebuild `worked_game_2025020500_rows.csv` from the raw game and diff it.

---

## 1. Data

| Source | Endpoint |
|---|---|
| Play-by-play | `https://api-web.nhle.com/v1/gamecenter/{gameId}/play-by-play` |
| Shift charts | `https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={gameId}` (use `typeCode == 517` rows only) |
| Shift fallback when shift charts are empty | HTML TOI reports `https://www.nhl.com/scores/htmlreports/{season}/TH{gnum}.HTM` and `TV{gnum}.HTM` |
| Head coaches | `https://api-web.nhle.com/v1/gamecenter/{gameId}/right-rail` → `gameInfo.homeTeam/awayTeam.headCoach.default` |
| Arena | pbp `venue.default` |

- **Games:** regular season only. Periods 1–3 only; overtime and shootouts are excluded.
- **Time:** game clock seconds within each period (`timeInPeriod` → seconds elapsed).

## 2. Definitions

**5v5 second.** Second `t` (the interval `(t−1, t]`) is 5v5 if the shift charts show exactly 5 skaters and 1 goalie for each team on the ice.

- A player is on the ice for second `t` if `shift_start < t ≤ shift_end`.
- Do not use pbp `situationCode` for row eligibility. (It is used only in the xG model, section 9.)

**Zone of an event** (from coordinates):

- `|xCoord| ≤ 25` → neutral zone (N).
- Otherwise the end is determined by `homeTeamDefendingSide`:
  - `x < 0` with the home team defending `left` → home D zone.
  - `x > 0` with the home team defending `right` → home D zone.
  - Everything else → away D zone.
- Zones are coded `0` = home D zone, `1` = N, `2` = away D zone.

**Anchors.** These are located events that fix the puck's zone:

- Anchor types: `faceoff`, `shot-on-goal`, `missed-shot`, `blocked-shot`, `goal`, `hit`, `giveaway`, `takeaway`.
- Events without coordinates are skipped.
- `penalty` coordinates are not used as anchors, because they mark the infraction, not the puck.

**Stoppages:** `stoppage`, `period-end`, `game-end`, `penalty`. A `goal` is an anchor and then ends live play.

**Live play.** Play starts at a faceoff and ends at the next stoppage (or goal). Each faceoff records:

- its time
- its zone
- whether the home team won it (`eventOwnerTeamId` = the winner)
- `post_icing`: whether the most recent stoppage before it had reason `icing`

**Within-second compression.** Events are processed in `sortOrder` and grouped by second.

- If an anchor falls in the same second as the previous anchor but in a different zone, the previous gap's end zone is replaced with the new zone (provided that gap was an event-ended gap ending at this second). The zone run restarts at that second.
- If no such gap exists, the change is only reflected going forward.

**Gaps.** Between consecutive anchors within live play (at times `t0 < t1`), there is a gap of `g = t1 − t0` seconds, of type `E`, with end zone = the anchor's zone.

From the last anchor (time `t0`) to a stoppage at time `ts > t0`, there is a gap of `g = ts − t0`. Its type depends on the stoppage reason. `nz` below is the zone of the next faceoff.

| Stoppage reason | Type | End zone |
|---|---|---|
| `goalie-stopped-after-sog`, `puck-frozen`, `skater-puck-frozen`, `puck-in-netting`, `net-dislodged-defensive-skater`, `net-dislodged-by-goaltender`, `goalie-puck-frozen-played-from-beyond-center` | T | `nz` |
| `offside` | T | 1 (N) |
| `icing` | T | the start zone of the gap. An icing never counts as an exit or entry. |
| any other `stoppage` reason, when `nz` is a D zone | T | `nz` |
| anything else (other stoppages with a neutral-zone faceoff, `period-end`, `penalty`) | F | none |

**Zone run start (`run0`)**, used for the time-in-zone control:

- After a faceoff, `run0` = the faceoff time.
- When a gap's end zone differs from its start zone, `run0` = the midpoint `(t0 + t1) / 2`.
- When the zone changes within a second, `run0` = that second.

## 3. Zone HMM

**States.** There are three: home D zone, N, away D zone. Each gap starts with its start zone known exactly.

**Per-second parameters.** These depend on `k`, the number of seconds since the gap's anchor. They are binned by `k ∈ [1,2), [2,3), [3,5), [5,8), [8,13), [13,21), [21,∞)`, giving 7 bins:

| Parameter | Meaning |
|---|---|
| `pDN[b]` | D zone → N |
| `pDD[b]` | D zone → the other D zone within one second |
| `pN[b]` | N → a D zone, split 50/50 between the two |
| `rD[b]`, `rN[b]` | chance an anchor is recorded during the second, puck in a D zone or in N |

Transition matrix (rows are "from", columns are "to"; order home D, N, away D):

```
[[1-pDN-pDD, pDN,  pDD      ],
 [pN/2,      1-pN, pN/2     ],
 [pDD,       pDN,  1-pDN-pDD]]
```

**What the model sees each second (emissions):**

- Seconds `1..g−1` of every gap: no anchor recorded, probability `1 − r_z`.
- Second `g`:
  - Type `E`: an anchor recorded in the end zone (`r_z`, masked to the end zone).
  - Type `T`: no anchor recorded, masked to the end zone.
  - Type `F`: no anchor recorded, no mask.

**Inference.** Run forward-backward over each gap to get the pairwise posterior `ξ_k(a, b) = P(zone at end of second k−1 = a, zone at end of second k = b)`.

- Posteriors depend only on `(start, end, g, type)`, so they can be cached.
- Mirror the frame so the start is the home D zone or N. Mirror back when building rows.

**Fitting.** Baum-Welch on all gaps of a season, with parameters symmetric between the two D zones.

- The 2025-26 fit is used for 2024-25 onward.
- 2023-24 uses its own fit, because of the giveaway/takeaway recording change.
- Against a constant-rate HMM, the binned version improves log-likelihood by 12,909 at a cost of 30 extra parameters (AIC gain ≈ 12,850).
- Parameters are in the JSON files.

## 4. Rows

For each 5v5 second inside a gap, with posterior `ξ = ξ_k`:

- **Exit rows** (for each D zone `a` with total mass `m = Σ_b ξ(a, b) ≥ 0.003`; the "offense" team is the team whose D zone it is):
  - `y = 1` with weight `m − ξ(a, a)`.
  - `y = 0` with weight `ξ(a, a)`.
- **End-to-end** (`ξ(a, other D) > 0`): also add entry rows. The exiting team gets `y = 1` and the other team gets `y = 0`, each with weight `ξ(a, other D)`.
- **Entry rows** (neutral-zone mass `m = Σ_b ξ(N, b) ≥ 0.003`). There are two rows, one per team on offense:
  - Home on offense: `y = 1` weight `ξ(N, away D)`, `y = 0` weight `m − ξ(N, away D)`.
  - Away on offense: `y = 1` weight `ξ(N, home D)`, `y = 0` weight `m − ξ(N, home D)`.
- **Small weights:** drop any row component with weight `< 0.003`.

Each row carries:

| Field | Definition |
|---|---|
| `off_side` | 0 = home on offense, 2 = away |
| `score_off` | offense team goals minus defense team goals, counting goals strictly before the second |
| `period` | 1–3 |
| `zone_dur_bin` | if the row's zone equals the gap's start zone: `t − run0` binned `≤2, ≤5, ≤10, ≤20, >20` → 0–4; otherwise 5 (hidden state) |
| `since_fo_bin` | `t − faceoff time` binned `≤3, ≤10, ≤30, ≤60, >60` → 0–4 |
| `fo_flags` | bit flags, set only when `t − faceoff time ≤ 10`: 1 = faceoff in the offense team's D zone; 2 = faceoff in the offense team's O zone; 4 = offense team won it; 8 = post-icing faceoff in the offense team's D zone (offense iced it); 16 = post-icing faceoff in the defense team's D zone (defense iced it) |
| `fatigue_off_bin`, `fatigue_def_bin` | mean of `t − shift_start` over the 5 skaters, `floor(mean / 20)` capped at 4 |
| players | 5 offense skater ids, 5 defense skater ids |

**Aggregation.** Rows with an identical key (kind, `off_side`, period, `score_off`, the bins, flags, and sorted offense and defense players) are summed within a game into weight `W = Σw` and events `Σ w·y`. Fit on the event rate `ȳ = Σ w·y / W`.

## 5. Regression

There are two separate fits: exits (kind 0) and entries (kind 1). Every term is categorical.

| Block | Levels | Penalty multiplier |
|---|---|---|
| intercept | 1 | 0 |
| period × score_off (score clipped to ±3) | 21 | 0.001 |
| home (offense team is home) | 2 | 0.001 |
| zone_dur_bin | 6 | 0.001 |
| since_fo_bin | 5 | 0.001 |
| fo_flags (full bitmask as a category) | 32 | 0.001 |
| fatigue_off_bin, fatigue_def_bin | 5 each | 0.001 |
| head coach, offense team | ~70 | 1/9 |
| head coach, defense team | ~70 | 1/9 |
| arena | ~35 | 1/4 |
| skater on offense | ~1,250 | 1 |
| skater on defense | ~1,250 | 1 |

All levels are included; none is dropped as a reference.

**Objective** (logistic, minimized with L-BFGS):

`Σ_i W_i·s_i·[log(1 + e^{η_i}) − ȳ_i·η_i] + ½·λ·Σ_j pen_j·β_j²`

- `s_i` is the season decay weight: 2026-27 = 1.0, 2025-26 = 0.5, 2024-25 = 0.25, 2023-24 = 0.125.
- `W` is in seconds.

**Penalty strength `λ`.** Chosen by 2-fold cross-validation, split by game-id parity, on 2025-26 alone:

| Model | λ |
|---|---|
| Logistic, exits | 600 |
| Logistic, entries | 1000 |
| Poisson, exits | 600 |
| Poisson, entries | 1000 |
| Linear, exits | 1e4 |
| Linear, entries | 3e4 |
| Territory (linear) | 3e4 |

**Centering.** Center the offense coefficients within forwards and within defensemen, using a mean weighted by each player's exposure (`ΣW·s` while on offense). Do the same for defense coefficients.

**Baseline rates** (pooled, decay-weighted): exit chance per D-zone second = 0.05157; entry chance per neutral-zone second per team = 0.06711.

## 6. Native per-60 versions

These use the same rows, terms and penalty multipliers.

- **Poisson (log link):** the loss is `Σ W·s·(e^η − ȳ·η)`. Convert the centered coefficient `c` to per 60 of zone time as `base60·(e^c − 1)`.
  - Exits: `base60` = 185.6 per 60 minutes of D-zone time.
  - Entries: `base60` = 241.6 per 60 minutes of neutral-zone time, per team.
- **Linear:** the target is `3600·ȳ` and the loss is `½·Σ W·s·(η − 3600ȳ)²`. The coefficient is the per-60 rate directly.

## 7. Territory model (stint level)

**Stints.** A stint is a run of consecutive 5v5 seconds with the same 10 skaters, within a period, covered by the HMM. Mean stint length is 8.6 seconds.

For each stint:

- Sum the end-of-second zone posteriors to get expected seconds in each zone.
- Write two rows, one per team on offense.
- **Target:** `60 × (O-zone seconds) / (stint seconds)`, i.e. O-zone minutes per 60.
- **Weight:** stint seconds × season decay.

**Terms:**

- period × score
- home
- start type, with 6 levels relative to the offense team:
  - `FO_O`, `FO_N`, `FO_D`: a faceoff in that zone at second `t0 − 1`
  - `OTF_O`, `OTF_N`, `OTF_D`: otherwise, the most likely zone at `t0 − 1`
- fatigue for each side (mean elapsed shift time at the stint's start, same bins)
- coaches and arenas, with the same penalty multipliers as section 5
- skaters on offense and on defense
- Linear ridge, λ = 3e4.

**Conversion to xG.** Territory xG/60 = (offense O-zone min/60 − defense O-zone min/60) × 60 × 0.0019416. The constant is league 5v5 xG per second of O-zone time (2023-24 through 2026-27).

## 8. Markov conversion (transition xG/60)

The model has three states for team A: A's D zone, N, A's O zone. Per second:

- A's D zone → N at `x_A` (A's exit rate).
- N → A's O zone at `e_A`.
- N → A's D zone at `e_B`.
- A's O zone → N at `x_B` (the opponent's exit rate).

Stationary distribution: `π_D ∝ e_B/x_A`, `π_N ∝ 1`, `π_O ∝ e_A/x_B`.

Net xG/60 = `3600 × 0.0019416 × (π_O − π_D)`. A player's four centered logits shift the matching rates (by inverse-logit of the baseline plus his effect); his value is the change from league average.

**Caveat.** This overstates spread by about 2× compared with the territory model. Territory xG/60 regressed on transition xG/60 has a slope of 0.48 and r = 0.925. Treat the territory model as the calibrated xG number.

## 9. xG model (used only for the O-zone value constant)

- **Shots:** 5v5 unblocked attempts (`situationCode == '1551'`), excluding empty-net shots.
- **Fit:** logistic regression on 2023-24 through 2025-26. Missed-shot recording changes before 2023-24.
- **Features:**
  - distance and distance²/100
  - log(1 + distance)
  - angle and angle²/100
  - rebound (same-team attempt within 3 seconds, no stoppage between)
  - rebound × angle
  - rush (previous located event within 4 seconds, in the shooter's neutral zone or D zone)
  - behind the net
  - shot type
- **Accuracy:** test AUC 0.756 on 2026-27. Calibrated to within 0.2% of actual goals.

## 10. Results to match

| Check | Value | Tolerance |
|---|---|---|
| Exits per game, both teams (2025-26) | 108.05 | ±1% |
| Entries per game, both teams (2025-26) | 113.41 | ±1% |
| D-zone seconds per game, both teams (2025-26) | 2,079.5 | ±1% |
| Neutral-zone seconds per game (2025-26) | 847.6 | ±1% |
| Worked game: exit rows, total weight, events | 9,684 / 2,369.09 / 117.04 | exact, given the same parsing |
| Worked game: entry rows, total weight, events | 13,498 / 1,809.59 / 128.40 | exact |
| Player logits vs. `benchmark_players.csv` | — | r > 0.98 |
| Odd/even full-season reliability, net (2025-26) | 0.78 transition, 0.82 territory | ±0.05 |

## 11. Choices someone might reasonably make differently

- An icing never counts as an exit or an entry.
- Gaps that end in an `F` stoppage still produce rows, weighted by an HMM posterior with no endpoint constraint.
- Penalty coordinates are ignored.
- The HMM parameters are global (not team- or player-specific), and the E-step is not iterated with player effects.
- Traded players keep one rating, not one per team.
- There is no back-to-back term.
- Coaches are matched by game. Arena terms absorb scorekeeper bias.
