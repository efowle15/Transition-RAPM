# Transition RAPM

5-on-5 transition ratings for every NHL skater: how much each player moves offensive-zone time, and the expected goals that come with it, through zone exits and entries. Built from public NHL play-by-play, shift charts and EDGE goal tracking. Model details are in [`transition_rapm_spec.md`](transition_rapm_spec.md).

The site lives in `site/` and is published with GitHub Pages. It refreshes every night.

## What runs each night

`.github/workflows/nightly.yml` runs `scripts/nightly.sh` at 11:17 UTC (3:17 a.m. Pacific), then deploys `site/` to GitHub Pages:

1. Pull any newly final 2026-27 games: play-by-play, shifts, head coaches and current rosters. The NHL's shift-chart feed has been returning nothing for many 2026-27 games since mid-December 2026, so shifts fall back to the NHL's HTML time-on-ice reports, which match the feed exactly where both exist.
2. Pull EDGE goal tracking for new 5v5 goals.
3. Re-run the zone model on 2026-27.
4. Refit the 3-season window (2024-25 to now) and 2026-27 alone.
5. Rebuild those two views of the site and the "data through" date, then commit the new games and data back to the repo.

A night with no new games only refreshes rosters. To run it by hand, open **Actions → Nightly refresh and deploy → Run workflow** (tick "force" to refit with no new games). A full run takes about 45 minutes.

The other site views (2023-24, 2024-25 and 2025-26 alone, and the 2023-24 to 2025-26 window) don't change, so they aren't refit.

## Layout

| Path | What it is |
|---|---|
| `site/` | The web page and its data files, one per view, plus `meta.json` (data-through date). In single-season views, `sd` is the SD of `x`, the net impact (2023-24 is modeled from minutes and position) |
| `site/data_gar.json` | The GAR page's data: one row per skater-season, 2007-08 to 2026-27, from the prior-informed RAPM ratings with aging built in the NHL_Rookie_Analysis repo. The page's rating (goals above average per 1,200 minutes) is `b`, his GAR (above replacement) is `ag`. Their SDs, for the 90% ranges, are `rsd` and `agsd`. The parts of the rating are `r5o`, `r5d`, `rpp`, `rpk`, `rf`, `rpl` and `rpn`, and the parts of GAR are `aeo`, `aed` (even strength: 5v5, 4v4 and 3v3), `app`, `apk`, `af`, `apl` (playmaking), `apn`, `aot` (goalie pulled, shorthanded offense) and `arp` (average down to replacement). Earlier seasons are fixed; 2026-27 is refit nightly there (`scripts/nightly_gar.py`), which pushes this file and `site/gar_meta.json` (data-through date shown on the page). |
| `site/ages.json` | Each player's birth date, for both pages' Age column and filter (his age on October 1 of the season) and the cards (his age today, or that October 1 for a past season). The nightly GAR job in NHL_Rookie_Analysis adds new players |
| `site/transition-methodology.html`, `site/gar-methodology.html` | How each model works, in plain English. Written by hand (styles in `site/site.css`, shared with `index.html`); the nightly jobs don't touch them, so update them when a model changes. |
| `v3/` | Model code, fitted parameters and the processed 2024-25 and 2025-26 seasons the 3-season window needs |
| `data/raw_gz/20262027/` | Every 2026-27 game saved so far: play-by-play plus shifts, gzipped |
| `data/ppt_compact_gz/` | EDGE goal tracking for 2026-27 (puck path and players on ice), gzipped |
| `data/coaches/` | Head coach by game |
| `scripts/nightly.sh` | The nightly job |

The model code uses absolute paths under `/home/claude`; the workflow links the checkout there. To run locally, do the same (`sudo ln -s "$PWD" /home/claude`), then `pip install -r requirements.txt` and `bash scripts/nightly.sh`.

## Visitor counts

GitHub Pages has no built-in analytics. For a free counter, make a site at [goatcounter.com](https://www.goatcounter.com), then in `site/index.html` uncomment the GoatCounter line near the top and put your code in place of `YOURCODE`. Pushing that change redeploys the site.

Data: NHL play-by-play and EDGE data. Site and cards: @fowleball15.
