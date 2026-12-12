# Bond Analysis Model

## Overview

Screens US corporate bonds (IG + HY) and US Treasuries into BUY / LEAN BUY /
HOLD / PASS, and accumulates a daily snapshot corpus. Free data sources only.

**A subproject of stock-analysis-model, in `bonds/`.** It came in with its
history from the standalone Bond-Analysis- repo on 2026-10-28 (`git log` of
the "Add 'bonds/'" commit's second parent). It still has no code dependency on
the stock model in either direction: it runs from this folder on its own
interpreter (`~/.venvs/bonds-model`, built by the parent's
`scripts/setup_submodels.sh`), because its `data/`, `models/` and `scripts/`
are namespace packages the parent's installed packages would shadow. It reads
the equity snapshots in the parent's `output/` when present (issuer
fundamentals already computed), and degrades gracefully to SEC XBRL when they
are absent. The parent's nightly `scripts/run_daily.sh` runs it (step
`sidemodels`, 17:00 weekdays) and draws `bond_report_<date>.json` as Financial
Model › Bond Valuations. Until cutover the standalone repo and its 17:00
scheduled task keep publishing the old page; the sections below on scheduling
and publishing describe that standalone setup.

## What this is, and is not

A monthly-refreshed, fundamentally-anchored relative-value and credit-quality
screen over the **fund-held** US bond universe, with a daily mark-to-curve
overlay. It is not a bond desk: no live marks, no true OAS, no agency ratings,
no covenants. See "Honest limits" below — those constraints are load-bearing
and every one of them shows up in the report.

## Tech Stack

- Python 3.14 (`.venv/`)
- pandas, numpy, pyarrow, requests, lxml, jinja2, openpyxl, yfinance, curl_cffi
- **No scipy.** `models/solver.py` hand-rolls Brent + Newton so root-finding is
  testable and can honour the "return None, never raise" contract.

## Project Structure

```
data/     - ingestion clients (Treasury curve, FRED, N-PORT, TreasuryDirect,
            CUSIP crosswalk, issuer fundamentals) + vendored kernel modules
models/   - fixed-income analytics, all greenfield (daycount, schedule,
            pricing, curve, risk, spreads, total_return, credit)
scripts/  - scoring kernel, gate definitions, pipeline entry points, reporting
templates/- report.html (Jinja2 shell + client-side JS renderer)
tools/    - kernel_diff.py, the vendored-code drift report
tests/    - pytest; golden-value tests for the bond math
output/   - run artifacts (git-ignored); the accumulating snapshot corpus
docs/     - published report; tracked only on the `pages-live` branch
```

No `__init__.py` anywhere — scripts do `sys.path.insert(0, repo_root)`, the
same convention as the equity model.

## Data sources (all free)

| Source | Gives us | Cadence / lag |
|---|---|---|
| **SEC Form N-PORT Data Sets** (DERA bulk quarterly TSV) | per-CUSIP marks from every registered fund's holdings, plus coupon, maturity, default/arrears/PIK flags | monthly period-end, ~60-day lag |
| **home.treasury.gov** par yield curve archive files, one per year (older query endpoints as fallback) | full-tenor daily par curve; when every address fails, the saved file at any age, then FRED `DGS*` for the days it lacks (`curve_source` and `curve_from_stale_cache` in the run meta; `daily_checks.py ratings` alerts on either) | daily, T+1, no key |
| **FRED** | `DGS*` constant-maturity yields; ICE BofA OAS by rating bucket; IG maturity slices for the spread term structure | daily, free key (keyless `fredgraph.csv` fallback) |
| **TreasuryDirect** | exact coupon/maturity per Treasury CUSIP | weekly refresh, no key |
| **TreasuryDirect FedInvest** | observed end-of-day price (buy/sell/EOD) for every marketable Treasury; price history only, the model does not read it | daily, history to 2008+, CSRF form, no key |
| **SEC XBRL / equity snapshot** | issuer fundamentals for the credit scorecard | quarterly filings |
| **yfinance** | bond ETF total-return benchmarks | daily |

**Not used: FINRA TRACE.** The API Platform is $1,650/mo for firm credentials;
free credentials get aggregate datasets only, not per-CUSIP prices. Do not
build on it.

## Key design decisions

**The scoring kernel is vendored, not shared.** `scripts/scoring_kernel.py` is
copied from the equity model, not symlinked — a symlink would mean an edit over
there silently changes bond ratings, and a fresh clone or CI checkout would
break. `python tools/kernel_diff.py` reports drift function-by-function and
never auto-applies.

**Applicable vs missing is the central mechanism.** A gate whose
`applicable(row)` is False is excluded from numerator *and* denominator; a gate
with missing data scores 0 and stays in the denominator. This is what lets a
Treasury and a corporate bond share one rating scale: a Treasury masks every
credit gate, the whole Credit category drops out, and the composite
renormalises over the surviving categories. Upstream marks that path
"unreachable — defensive only"; here it is the normal path for every Treasury.
`tests/test_kernel.py` pins it.

**Per-asset-class rating thresholds, from v1.** Because a Treasury scores 10
gates across 3 categories and a corporate 25 across 5, their composites are not
on one scale. One threshold set would systematically mis-rate a class.

**Snapshots are parquet, not JSON.** ~30k rows x ~120 keys of pretty JSON would
be 45-75 MB/day — the exact problem that forced the equity repo onto a
single-commit `pages-live` branch. Parquet is ~5-10 MB/day and makes
backtest/calibrate (which load dozens of snapshots) roughly 10x faster.

**Publishing uses `pages-live` from day one.** Copy artifacts into the
worktree, `git commit --amend`, force-push. History never accumulates
artifacts.

## Honest limits

These are not caveats to bury; they belong on the report itself.

- **No real daily prices.** Marks are monthly at ~60-day lag. Every daily
  number is an extrapolation (spread aged forward on the FRED bucket-OAS move)
  and is labelled `clean_price_est`, never `price`.
- **No true OAS.** That needs a call schedule and a swaption vol surface,
  neither of which is free. We report Z-spread and compare it to a fair
  spread anchored on the median observed spread of the model's own credit
  buckets (`scripts/calibrate_credit.py`), not on the published index. For callables
  priced above par with an unknown call schedule, the signal is weak — that
  case is a HOLD cap rather than a pretence.
- **No agency ratings.** The implied bucket is a fundamentals scorecard
  calibrated against market spreads. It will disagree with Moody's/S&P —
  sometimes correctly (that is the divergence signal), sometimes not.
- **No covenants.** Seniority is regex-inferred from the N-PORT title and
  defaults to senior unsecured, marked `seniority_source='default'`.
- **Coverage is what funds hold.** A bond no registered fund owns is invisible.
  The universe is survivorship-shaped toward index-eligible, liquid names.
- **Validation status (backtest of 2026-09-14, model 2026.09.15).** Marked-to-
  marked excess returns over duration-matched Treasuries, 88,520 bond-months,
  11 monthly periods (2025-05 to 2026-03), fundamentals point-in-time via SEC
  XBRL for ~46% of bonds per period. Output: `output/backtest/`.

  | test | result | periods |
  |---|---|---|
  | spread level (carry) Q5-Q1 | +34.9 bp/month | 8/11 PASS |
  | spread mispricing Q5-Q1 | +26.4 bp/month | 10/11 PASS |
  | divergence rising - falling | positive | 9/11 PASS |
  | implied bucket orders spread change | not monotone | FAIL |
  | BUY+LEAN - HOLD+PASS (after caps) | -1.1 bp/month | 5/11 FAIL |
  | same, raw ratings (before caps) | +2.4 bp/month | 7/11 |
  | composite Q5-Q1 | +15.6 bp/month, not monotone | 9/11 FAIL |

  **The rating does not predict returns; spread mispricing does.** Do not tune
  thresholds or weights against these returns to make the rating pass: that
  fits the model to the test and brings back look-ahead. Hindsight still in
  the test: term-structure factors, credit cutpoints and class thresholds were
  fitted on later data (the backtest prints this every run).
- **A stale mark can masquerade as mispricing.** "The market hasn't caught up"
  is often "our data hasn't caught up". Divergence only counts as a fallen
  angel when the fundamental deterioration predates the mark date.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Pipeline (see the plan for the full milestone sequence):

```bash
python scripts/ingest_nport.py --quarter 2026q1        # monthly, 30-90 min; prunes older ~440 MB ZIPs whose marks exist
python scripts/build_universe.py --month 2026-06
python scripts/analyze_bonds.py --as-of 2026-08-06     # daily, 5-15 min
python scripts/report_html.py                          # render the HTML page + bond_report_<date>.json
python scripts/publish.py                              # amend + force-push pages-live
```

`report_html.py` also writes `output/bond_report_<date>.json`: the page's
content as data (tiles, caveats, distributions, chart points, the table),
built by `report_data`, the same function the page is drawn from. The equity
model's report reads the newest one on or before its own run date from this
sibling `output/` and draws it as Investing › Bond Valuations, in its
own styling; that tab is meant to replace this page. It is a file contract,
not a code dependency: bump `REPORT_DATA_VERSION` on any change of shape.

## Conventions

- Ingestion clients are classes; analytics are standalone pure functions.
- Analytics never raise on bad input — they return `None`, and the caller sets
  a diagnostic field that a rating cap keys off.
- Every row records where its data came from and how old it is
  (`_fundamentals_source`, `_fundamentals_asof`, `mark_date`, `mark_age_days`,
  `cusip_match_method`, `cusip_match_confidence`).
- Enrichment scripts are idempotent: strip, recompute, reattach.

## Scheduling

Use the Claude scheduled-task mechanism, **not launchd**. A launchd-spawned
git/python cannot reach a repo under the TCC-protected `~/Desktop` — the
Real-Estate-Model repo documents this lesson; inherit it rather than
rediscovering it.

The task definition lives in `scheduling/daily-bond-analysis.SKILL.md`; keep
`~/.claude/scheduled-tasks/daily-bond-analysis/SKILL.md` identical to it. The
desktop app stores the task's **working folder and approved Bash rules**
separately, in its own `scheduled-tasks.json`. Two failures came from there,
not from this code:

- **A deleted working folder skips the run silently.** 2026-09-10 and -11 were
  skipped with `cwd no longer exists: ~/Desktop/Workspace Folder` in
  `~/Library/Logs/Claude/main.log`. Change the folder in the app, never by
  editing the JSON while the app runs.
- **An unapproved command stalls the run until someone clicks.** 2026-09-09
  waited from 07:03 to 15:05 on a Bash prompt, and 2026-09-14 never finished:
  the session ran in `default` permission mode and the agent appended an
  output redirect to the Step 1 command, so no stored rule matched. The skill
  now forbids altering commands. When a step's command changes, run the task
  once by hand and choose always-allow for each step.

### Moving the run to another Mac

The MacBook skipped every weekday it was asleep at 07:00 (10-12..10-15; the run
has since moved to 17:00 with the stock model), so
the run is moving to the always-on Mac mini. What has to move is only what git
cannot carry: `output/` and `data/cache/` (~1 GB), the `.env` values, and the
task itself. The equity snapshots do **not** have to move: the daily run never
opens one (they are baked into `universe_<quarter>.parquet` at build time).

1. Target: clone to the same path, then `scheduling/setup_mini.sh`. It builds
   the venv, runs the tests, checks `gh`, `.env`, data and power settings, and
   prints what is left. Re-run it until it exits 0.
2. Target: `scripts/set_fred_key.sh`, plus `SEC_USER_AGENT=` in `.env`.
3. Old machine: pause the task in the app and remove
   `~/.claude/scheduled-tasks/daily-bond-analysis` (two publishers have
   happened before), then `ssh-copy-id <target>` once and
   `scheduling/push_to_mini.sh <target> --go`.
4. Target: create the task from `scheduling/daily-bond-analysis.SKILL.md`
   (weekdays 17:00, working folder = the repo), add Claude to Login Items, and
   "Run now" once while watching to approve each command.

When `daily_checks.py gaps` reports a missed run, grep
`~/Library/Logs/Claude/main.log` for `daily-bond-analysis` around 17:00 of that
day before suspecting the pipeline.

## Snapshot versions

Every `run_meta_*.json` carries `model_version`, `git_sha`, `params_hash` and
fingerprints of the calibration files (`scripts/model_version.py`). Bump
`MODEL_VERSION` whenever a change moves ratings for unchanged inputs, and note
it in that module's docstring. `daily_checks.py ratings` skips the drift check
across a version change instead of alerting on the model's own move.

## Price history

`scripts/build_price_history.py` rebuilds `output/history/` from caches. **Not
in the nightly run yet:** until cutover the standalone repo's daily task builds
the history the iOS app shows, and the parent's `publish_bond_history.py` reads
it there. The older marks and the FedInvest cache are there too, so a build
here now would be short. Each file says in its name whether it is observed or
modelled, and nothing may blur that line:

| file | kind | source | span |
|---|---|---|---|
| `marks_monthly.parquet` | observed, monthly, ~60-day lag | every `data/cache/nport/*_marks.parquet` | whatever quarters are ingested (2019q4 is the first published) |
| `treasury_daily.parquet` | observed, daily | FedInvest day cache `data/cache/fedinvest/` | 2019-01-01 on (`--since` to go deeper) |
| `estimates_daily.parquet` | **modelled**, daily | `clean_price_est` from each `output/results_*.parquet` | 2026-08-06 on |

Marks are keyed on calendar **month**, not `report_date`. Funds date one
month-end two ways (2025-05-30 vs -31), and the odd date often comes from 1-3
funds. The row with the most funds wins. `--show CUSIP` prints all three
series for one bond.

**Older quarters are not inert.** `backtest.py` reads *every* cached marks
file, so once 2019q4-2025q2 are in the cache a backtest spans those years too
(more periods, but no longer comparable with the validation table above).
`fit_term_structure.py` starts at `FIRST_QUARTER` (2025q3), the window it was
calibrated on; `--since` overrides it and the fitted file records it. The
daily run reads only the newest quarter, so it is unaffected.

## New N-PORT quarter

`daily_checks.py nport` alerts when DERA publishes a quarter not yet ingested.
Then, reviewing each report before applying the next step:

```bash
python scripts/ingest_nport.py --quarter 2026q3     # ~5 min from cache; downloads ~440 MB otherwise
python scripts/fetch_equity_snapshot.py --as-of 2026-09-30   # the quarter's newest mark date
python scripts/build_universe.py --quarter 2026q3
python scripts/fit_term_structure.py                 # review, then --apply
python scripts/analyze_bonds.py
python scripts/calibrate_credit.py output/results_<today>.parquet    # review, then --apply
python scripts/analyze_bonds.py
python scripts/calibrate_thresholds.py output/results_<today>.parquet  # review, then --apply
python scripts/analyze_bonds.py
```

`calibrate_credit --apply` refuses cutpoints whose buckets do not widen in
spread; if it refuses, investigate the scorecard rather than forcing it.
`ingest_nport.py` prunes older ZIPs whose marks already exist.
