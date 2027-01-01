#!/bin/bash
# Nightly stock-analysis pipeline, end to end, in one deterministic script.
#
# Replaces the step-by-step commands that used to live only in
# scheduled-tasks/daily-stock-analysis/SKILL.md. When Claude drove each step
# by hand, the chain broke easily: on 2026-09-09 the analysis finished after
# midnight, the $(date)-named enrichment paths pointed at a file that did not
# exist, and the snapshot was never archived or published. Here RUNDATE is
# fixed once, every step's exit code is recorded, and the scheduled task only
# launches this script and summarizes run_summary_<RUNDATE>.json.
#
# Usage:
#   scripts/run_daily.sh                      full run (preflight → publish)
#   scripts/run_daily.sh --from enrich --date 2026-09-09
#                                             resume an existing snapshot from a step
#   scripts/run_daily.sh --from publish --date 2026-09-09   republish only
#   scripts/run_daily.sh --from analyze --date 2026-09-11   re-run a failed session the
#                                             next day (an interrupted analysis resumes
#                                             from output/.checkpoint)
#   scripts/run_daily.sh --dry-run            print the plan, run nothing
#   scripts/run_daily.sh --force              skip the market-open gate, and publish
#                                             a run under the coverage floor
#
# Steps, in order (names are valid --from values):
#   preflight  market_open.py gate (exit 10 = closed → whole run skipped)
#   prices     refresh output/prices parquets and the output/fx rate
#              store (data/fx_store.py)                    (non-blocking)
#   pull       fast-forward main so the run uses merged code; a checkout left on a
#              merged branch with no uncommitted edits goes back to main first
#              (non-blocking)
#   sidemodels start the bond model (bonds/), the currency screener
#              (currencies/) and the crypto market table
#              (scripts/crypto_market.py) in the background, the first two in
#              their own folders on their own interpreters; the enrich step's
#              re-render waits for them (at most 30 min) and draws their
#              reports as Investing › Bonds, Currencies and Crypto
#                                                          (non-blocking)
#   analyze    analyze_stock.py                            (BLOCKING), then the
#              companyfacts cache backup to Supabase Storage (non-blocking)
#   enrich     FDIC, REIT, XBRL, FDA enrichment, price top-up for new entrants,
#              price cache backup, re-render, portfolio alerts (non-blocking each)
#   archive    Supabase publish (non-blocking unless DB_PRIMARY=1), then gzip
#              snapshot + state files to data/snapshots, commit, push
#              (BLOCKING for publish)
#   reports    portfolio, gate N/A, momentum, store sync check, database
#              night check (non-blocking)
#   publish    coverage floor (scripts/check_coverage.py: a run under it is
#              archived but not published), then copy artifacts to pages-live,
#              amend, force-push, then deploy to Cloudflare Pages and check
#              the live site there (non-blocking; degraded if unconfigured)
#   compact    gzip aged output/ artifacts, keeping the newest 5 snapshots plain
#              (non-blocking; scripts/compact_output.py)
#
# Every run that reaches the end, a market-closed skip included, then emails
# its summary (scripts/email_summary.py; needs SMTP_USER and
# SMTP_APP_PASSWORD in .env, and is skipped without them).
#
# Kept in step with scheduled-tasks/cloud-daily-stock-analysis/run.sh, which
# ran alone from 2026-09-10 until the Mac mini move (MAC-MINI-SETUP.md). The
# Supabase and Cloudflare steps only run when their secrets are set (.env or
# the environment), so a dev box behaves as before.
#
# Exit codes: 0 success or market-closed skip; 1 a blocking step failed;
# 3 finished, but at least one non-blocking step failed or the run was under
# the coverage floor (archived, not published).
set -uo pipefail

# The checkout this script lives in; STOCK_MODEL_REPO overrides.
REPO="${STOCK_MODEL_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# The pipeline's interpreter lives OUTSIDE the repo so deleting or recreating
# a worktree cannot take it with it (the phase-1-api worktree's .venv, which
# every routine used, was removed on 2026-09-13 mid-run). Rebuild it with
# scheduled-tasks/RECOVERY.md step 3; override with PYTHON=... .
VPY="${PYTHON:-$HOME/.venvs/stock-model/bin/python}"
# The subprojects' interpreters, outside the repo for the same reason
# (scripts/setup_submodels.sh builds them).
BONDS_PY="${BONDS_PYTHON:-$HOME/.venvs/bonds-model/bin/python}"
CCY_PY="${CURRENCIES_PYTHON:-$HOME/.venvs/currencies-model/bin/python}"
SIDE_WAIT_SEC="${SIDE_WAIT_SEC:-1800}"
PAGES_WT="$REPO/.claude/worktrees/pages-live"
SNAP_WT="$REPO/.claude/worktrees/snapshots-data"
LOGDIR="$HOME/Library/Logs/StockModel"
STEPS=(preflight prices pull sidemodels analyze enrich archive reports publish compact)
# Cloudflare Pages response headers and the deploy workflow, copied onto
# pages-live as the cloud publish does.
PAGES_HEADERS="$REPO/scheduled-tasks/cloud-daily-stock-analysis/pages_headers"
WRANGLER_VERSION="${WRANGLER_VERSION:-4.141.0}"
DB_PRIMARY="${DB_PRIMARY:-0}"
# The snapshot is rewritten several times tonight (enrich steps, re-render);
# with a database backend selected, sync_snapshot_file would republish each
# time. The archive step publishes once instead. Readers stay on the local
# DuckDB store unless SNAPSHOT_STORE_BACKEND says otherwise: unlike the cloud
# container, this machine keeps it warm.
export DB_DEFER_PUBLISH=1
# Snapshots left as plain JSON by the compact step. A --from resume of a date
# older than these finds only results_<date>.json.gz; it is restored below.
KEEP_PLAIN=5

# ---------------------------------------------------------------- arguments
FROM="preflight"; RUNDATE=""; DRY_RUN=0; FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from)    FROM="$2"; shift 2 ;;
    --date)    RUNDATE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --force)   FORCE=1; shift ;;
    -h|--help) sed -n '2,55p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case " ${STEPS[*]} " in *" $FROM "*) ;; *) echo "--from must be one of: ${STEPS[*]}" >&2; exit 2 ;; esac
if [ -n "$RUNDATE" ] && ! [[ "$RUNDATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "--date must be YYYY-MM-DD" >&2; exit 2
fi
step_index() { local i; for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" = "$1" ] && echo "$i"; done; }
FROM_I=$(step_index "$FROM")
if [ "$FROM_I" -gt "$(step_index analyze)" ] && [ -z "$RUNDATE" ]; then
  echo "--from $FROM needs --date YYYY-MM-DD (the snapshot to resume)" >&2; exit 2
fi
# New York dates, as the archive carries them, whatever the machine's zone.
export TZ="${TZ:-America/New_York}"
# Fixed once, at start: a 12-20 h run crosses midnight.
RUNDATE="${RUNDATE:-$(date +%F)}"

# Keep the Mac awake for the whole run (re-exec under caffeinate once). The
# 2026-09-09 run lost 85 minutes to a sleep mid-analysis. -s only holds on AC
# power; a battery run is flagged in the summary.
if [ "$DRY_RUN" = 0 ] && [ -z "${RUN_DAILY_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null; then
  export RUN_DAILY_CAFFEINATED=1
  exec caffeinate -ims "$0" --from "$FROM" --date "$RUNDATE" \
       $([ "$FORCE" = 1 ] && echo --force)
fi

cd "$REPO" || { echo "repo not found: $REPO" >&2; exit 1; }
mkdir -p "$LOGDIR"
SNAPSHOT="output/results_$RUNDATE.json"
HTML="output/stock_analysis_results_$RUNDATE.html"
SUMMARY="output/run_summary_$RUNDATE.json"
STEPLOG="$(mktemp -t run_daily_steps)"
NOTES="$(mktemp -t run_daily_notes)"

note() { echo "[run_daily] $*"; printf '%s\n' "$*" >>"$NOTES"; }
trap 'rm -f "$STEPLOG" "$NOTES"' EXIT

if [ "$DRY_RUN" = 0 ]; then
  exec > >(tee -a "$LOGDIR/daily_$RUNDATE.log") 2>&1

  # One run at a time: an overrunning night must not collide with the next.
  LOCK="output/.run_daily.lock"
  if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "[run_daily] another run is in progress (pid $(cat "$LOCK")); exiting"
    exit 1
  fi
  echo $$ >"$LOCK"
  trap 'rm -f "$LOCK" "$STEPLOG" "$NOTES"' EXIT
fi

SSL_CERT_FILE="$("$VPY" -c 'import certifi; print(certifi.where())')"
export SSL_CERT_FILE REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"
# enrich_xbrl and the other step scripts do not parse .env themselves, and
# the Supabase/Cloudflare/cache steps read their secrets from the
# environment. Load it with analyze_stock.py's rules: KEY=VALUE lines,
# # comments, a value already in the environment wins.
if [ -f .env ]; then
  eval "$("$VPY" - .env <<'PYEOF'
import os, re, shlex, sys
for line in open(sys.argv[1], encoding='utf-8'):
    line = line.strip()
    if not line or line.startswith('#') or '=' not in line:
        continue
    k, v = line.split('=', 1)
    k, v = k.strip(), v.strip()
    if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', k) and k not in os.environ:
        print(f'export {k}={shlex.quote(v)}')
PYEOF
)"
fi
export SEC_EMAIL="${SEC_EMAIL:-}"
# The report's address (Cloudflare Pages, behind the Access login): linked from
# the portfolio alerts and checked by publish_cloudflare. Set after .env loads.
SITE_URL="${CF_PAGES_URL:-https://${CF_PAGES_PROJECT:-stock-analysis-model}.pages.dev/}"

echo "=== run_daily start $(date) RUNDATE=$RUNDATE from=$FROM dry_run=$DRY_RUN ==="
[ -z "$SEC_EMAIL" ] && note "SEC_EMAIL is not set (.env) — SEC requests use a placeholder User-Agent"
if pmset -g batt 2>/dev/null | grep -q "Battery Power"; then
  note "running on battery — the Mac can still sleep; plug in for unattended runs"
fi

# The compact step gzips all but the newest $KEEP_PLAIN snapshots, but the
# enrich/render scripts rewrite results_<date>.json in place. Resuming an
# older date therefore restores the plain file first (gunzip checks the CRC)
# and drops the .gz, so a later compact does not find two differing copies.
if [ "$FROM_I" -ge "$(step_index analyze)" ] && [ ! -f "$SNAPSHOT" ] && [ -f "$SNAPSHOT.gz" ]; then
  if [ "$DRY_RUN" = 1 ]; then
    note "would restore $SNAPSHOT from $SNAPSHOT.gz"
  elif gunzip -c "$SNAPSHOT.gz" >"$SNAPSHOT.tmp" && mv "$SNAPSHOT.tmp" "$SNAPSHOT"; then
    rm -f "$SNAPSHOT.gz"
    note "restored $SNAPSHOT from its compacted .gz"
  else
    rm -f "$SNAPSHOT.tmp"
    note "could not restore $SNAPSHOT from $SNAPSHOT.gz"
  fi
fi

# ---------------------------------------------------------------- helpers
BLOCKED=0      # set when a blocking step failed: later steps are skipped
SOFT_FAIL=0

# run NAME BLOCKING CMD... — run one command, record rc and duration.
run() {
  local name="$1" blocking="$2"; shift 2
  if [ "$BLOCKED" = 1 ]; then
    printf '%s\t%s\t%s\t%s\n' "$name" "skipped" 0 "$blocking" >>"$STEPLOG"; return 0
  fi
  echo; echo "--- [$name] $(date +%T): $*"
  if [ "$DRY_RUN" = 1 ]; then
    printf '%s\t%s\t%s\t%s\n' "$name" "dry-run" 0 "$blocking" >>"$STEPLOG"; return 0
  fi
  local t0 rc; t0=$(date +%s)
  "$@"; rc=$?
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "$blocking" >>"$STEPLOG"
  echo "--- [$name] rc=$rc"
  if [ "$rc" != 0 ]; then
    if [ "$blocking" = blocking ]; then BLOCKED=1; else SOFT_FAIL=1; fi
  fi
  return "$rc"
}
wants() { [ "$FROM_I" -le "$(step_index "$1")" ]; }
has_supabase() { [ -n "${SUPABASE_URL:-}" ] && [ -n "${SUPABASE_SERVICE_ROLE_KEY:-}" ]; }

write_summary() {
  local status="$1"
  [ "$DRY_RUN" = 1 ] && { echo "=== dry run: $status ==="; return; }
  "$VPY" - "$STEPLOG" "$NOTES" "$SUMMARY" "$RUNDATE" "$status" <<'PYEOF'
import json, sys, datetime
steplog, notes, out, rundate, status = sys.argv[1:6]
steps = []
for line in open(steplog, encoding='utf-8'):
    name, rc, secs, blocking = line.rstrip('\n').split('\t')
    steps.append({'step': name, 'rc': int(rc) if rc.lstrip('-').isdigit() else rc,
                  'seconds': int(secs), 'blocking': blocking == 'blocking'})
doc = {'rundate': rundate, 'status': status,
       'finished_at': datetime.datetime.now().isoformat(timespec='seconds'),
       'total_seconds': sum(s['seconds'] for s in steps),
       'steps': steps,
       'notes': [n for n in open(notes, encoding='utf-8').read().splitlines() if n]}
with open(out, 'w', encoding='utf-8') as f:
    json.dump(doc, f, indent=2)
print(f'[run_daily] summary -> {out}')
PYEOF
}

# Mail the run's outcome (scripts/email_summary.py) once the summary exists,
# so a skip, a failure and a success all reach the inbox. Not a step: it runs
# after the summary is written and never changes the status or exit code.
# Without SMTP_USER / SMTP_APP_PASSWORD it prints why and sends nothing.
email_summary() {
  [ "$DRY_RUN" = 1 ] && { echo "=== dry run: no summary email ==="; return; }
  "$VPY" scripts/email_summary.py --date "$RUNDATE" --summary "$SUMMARY" \
      --log "$LOGDIR/daily_$RUNDATE.log" \
    || echo "[run_daily] summary email not sent (rc=$?)"
}

finish() {
  local status="$1" code="$2"
  write_summary "$status"
  email_summary
  echo "=== run_daily end $(date) status=$status rc=$code ==="
  exit "$code"
}

# ---------------------------------------------------------------- preflight
if wants preflight; then
  if [ "$FORCE" = 1 ]; then
    note "market-open gate bypassed (--force)"
  else
    run preflight gate "$VPY" scripts/market_open.py --date "$RUNDATE"
    rc=$(tail -1 "$STEPLOG" | cut -f2)
    if [ "$rc" = 10 ]; then
      note "market closed — run skipped"
      finish skipped 0
    elif [ "$rc" != 0 ] && [ "$rc" != dry-run ]; then
      # Fail open: a gate bug costs one wasted run; failing closed would
      # silently stop the corpus growing.
      note "market_open.py failed (rc=$rc) — continuing anyway"
      SOFT_FAIL=1
    fi
  fi
fi

# ---------------------------------------------------------------- prices
if wants prices; then
  # shellcheck disable=SC2046
  run prices soft "$VPY" scripts/download_prices.py --output-dir output/prices --max-age-days 2 \
      --tickers $(ls output/prices/ | sed -n 's/\.parquet$//p') SPY QQQ IWM DIA \
      $("$VPY" -c 'from data.etf_holdings import fund_tickers; print(*fund_tickers())')
  # Companies the results once showed that have no price file
  # (data/kept_companies.py): the ones Yahoo answers for rejoin tonight's
  # analysis. On their own, because most are dead and a run of empty answers
  # slows the downloader down for everyone after them.
  KEPT_TK=$("$VPY" scripts/kept_companies.py no-prices --results-dir output --prices-dir output/prices 2>/dev/null)
  if [ -n "$KEPT_TK" ]; then
    # shellcheck disable=SC2086
    run prices_kept soft "$VPY" scripts/download_prices.py --output-dir output/prices --max-age-days 2 --tickers $KEPT_TK
  fi
  # Daily FX history per currency (data/fx_store.py): the majors plus every
  # currency the last snapshot reports in. The analysis converts foreign
  # filers with it; soft, because a currency the store lacks or holds only
  # up to an earlier date is fetched again on first use (data/fx_convert.py).
  run fx_rates soft "$VPY" scripts/fx_rates.py refresh --run-date "$RUNDATE"
fi

# ---------------------------------------------------------------- pull
# The whole run executes this checkout's code, so it wants main. A checkout
# left on a branch that is already merged into origin/main, with no
# uncommitted edits, has nothing to lose, so it goes back to main. On
# 2026-10-27 the run started on claude/bond-tab (merged that afternoon) and
# analyzed with code from before two merged PRs. Anything else (commits not
# on main, uncommitted edits) is someone's work in progress and is left as
# it is, as before. Untracked files never block the switch; git refuses a
# switch that would overwrite one.
pull_main() {
  local branch
  branch="$(git rev-parse --abbrev-ref HEAD)" || return 1
  if [ "$branch" != main ]; then
    git fetch -q origin main || return 1
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      echo "checkout is on '$branch' with uncommitted changes; left as is"; return 0
    fi
    if ! git merge-base --is-ancestor HEAD origin/main; then
      echo "checkout is on '$branch', which has commits not on main; left as is"; return 0
    fi
    git switch -q main || return 1
    echo "checkout was on '$branch' (merged into main, no uncommitted changes); switched to main"
  fi
  git pull -q --ff-only origin main
}

if wants pull; then
  if ! run pull soft pull_main; then
    note "git pull --ff-only failed — rendering from the current checkout (stale templates possible)"
  elif [ "$DRY_RUN" = 0 ] && [ "$(git rev-parse --abbrev-ref HEAD)" != main ]; then
    note "checkout is on '$(git rev-parse --abbrev-ref HEAD)', not main (unmerged commits or uncommitted changes) — skipped the fast-forward; the render uses this branch's code"
  fi
fi

# ---------------------------------------------------------------- sidemodels
# The bond model and the currency screener run beside the stock analysis,
# never in its way: started here, waited for only by the re-render, and a
# failure (or a missing interpreter) costs their tab, never the night.
SIDE_PIDS=()
sidemodels_start() {
  local slog="$LOGDIR/sidemodels_$RUNDATE"
  [ -x "$BONDS_PY" ] && [ -x "$CCY_PY" ] || { echo "sidemodels: run scripts/setup_submodels.sh ($BONDS_PY, $CCY_PY)"; return 1; }
  (cd bonds || exit 1
   SSL_CERT_FILE=$("$BONDS_PY" -m certifi 2>/dev/null) && export SSL_CERT_FILE
   "$BONDS_PY" scripts/analyze_bonds.py --as-of "$RUNDATE" \
     && "$BONDS_PY" scripts/report_html.py --run-date "$RUNDATE") >"${slog}_bonds.log" 2>&1 &
  SIDE_PIDS+=("bonds:$!")
  # The screener always dates its run today, so a re-run of a past date
  # leaves it alone (the render then draws the newest report on or before).
  if [ "$RUNDATE" = "$(TZ=America/New_York date +%F)" ]; then
    (cd currencies && "$CCY_PY" scripts/analyze_currencies.py) >"${slog}_currencies.log" 2>&1 &
    SIDE_PIDS+=("currencies:$!")
    # Crypto prices are live when fetched, so likewise today only; the
    # stock interpreter, output/crypto/crypto_report_<date>.json.
    "$VPY" scripts/crypto_market.py --run-date "$RUNDATE" >"${slog}_crypto.log" 2>&1 &
    SIDE_PIDS+=("crypto:$!")
  fi
  echo "sidemodels: started ${SIDE_PIDS[*]}; logs ${slog}_*.log"
}
# sidemodel_wait NAME PID — wait at most SIDE_WAIT_SEC, then give up on it.
sidemodel_wait() {
  local name="$1" pid="$2" deadline=$(( $(date +%s) + SIDE_WAIT_SEC ))
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$deadline" ]; then
      kill "$pid" 2>/dev/null; echo "$name: still running after ${SIDE_WAIT_SEC}s, stopped"; return 124
    fi
    sleep 2
  done
  wait "$pid"
}
# The bond model's N-PORT freshness check (report-only). Its marks come from
# SEC's quarterly N-PORT data sets, and loading a new quarter is a manual job
# (bonds/CLAUDE.md, "New N-PORT quarter"); 2026q3 sat published but unloaded
# for weeks because this check only ran in the retired standalone task. Each
# ALERT line becomes a run note, so it lands in the run summary.
bond_checks() {
  local out rc line
  out=$(cd bonds || exit 1
        SSL_CERT_FILE=$("$BONDS_PY" -m certifi 2>/dev/null) && export SSL_CERT_FILE
        "$BONDS_PY" scripts/daily_checks.py nport 2>&1); rc=$?
  printf '%s\n' "$out"
  while IFS= read -r line; do
    case "$line" in ALERT*) note "bonds: ${line#ALERT }" ;; esac
  done <<<"$out"
  return "$rc"
}
sidemodels_join() {
  local e bonds=0
  for e in "${SIDE_PIDS[@]+"${SIDE_PIDS[@]}"}"; do
    [ "${e%%:*}" = bonds ] && bonds=1
    run "sidemodel_${e%%:*}" soft sidemodel_wait "${e%%:*}" "${e#*:}" \
      || note "${e%%:*} model failed — its tab draws the newest earlier report (see $LOGDIR/sidemodels_${RUNDATE}_${e%%:*}.log)"
  done
  SIDE_PIDS=()
  if [ "$bonds" = 1 ]; then run bond_checks soft bond_checks; fi
}

if wants sidemodels; then
  run sidemodels soft sidemodels_start \
    || note "sidemodels not started — Bonds, Currencies and Crypto draw the newest earlier reports"
fi

# ---------------------------------------------------------------- analyze
if wants analyze; then
  run analyze blocking bash -c "set -o pipefail; \"$VPY\" scripts/analyze_stock.py --run-date $RUNDATE --macro --prices-dir output/prices \
      --universe us --mcap-min 300e6 2>&1 | tee output/run_$RUNDATE.log"
  if [ "$BLOCKED" = 1 ]; then
    note "analyze_stock.py failed — nothing downstream was run"
    finish failed 1
  fi
  if [ "$DRY_RUN" = 0 ] && [ ! -f "$SNAPSHOT" ]; then
    note "analyze_stock.py exited 0 but $SNAPSHOT does not exist"
    finish failed 1
  fi
  # Off-site copy of the companyfacts cache (cloud step 04b): straight after
  # the analysis, the only step that fetches or evicts facts. Evictions are
  # deleted from the bucket too, and the store refuses a local set far
  # smaller than what it holds. Only with the Supabase secrets.
  if has_supabase; then
    run sec_cache_save soft "$VPY" scripts/sec_cache.py save
  fi
  # The line-item store (data/xbrl_store.py): re-read the filers whose
  # companyfacts the analysis just refetched, before the render reads it for
  # the Screener's Statements columns. Only once it has been built
  # (scripts/build_xbrl_store.py backfill); soft, so a failure leaves
  # yesterday's figures. Saturdays also copy its Parquet to Supabase Storage.
  if [ -f output/xbrl/build.json ]; then
    run xbrl_store soft "$VPY" scripts/build_xbrl_store.py update
    if [ "$(date +%u)" = 6 ] && has_supabase; then
      run xbrl_store_backup soft "$VPY" scripts/build_xbrl_store.py backup
    fi
  fi
fi

if [ "$DRY_RUN" = 0 ] && [ ! -f "$SNAPSHOT" ]; then
  note "snapshot $SNAPSHOT not found"
  finish failed 1
fi

# ---------------------------------------------------------------- enrich
prices_topup() {
  local tickers
  tickers=$("$VPY" - "$SNAPSHOT" <<'PYEOF'
import sys
sys.path.insert(0, '.')
from data.snapshot_store import read_snapshot, split_snapshot
_, rows = split_snapshot(read_snapshot(sys.argv[1]))
print(' '.join(sorted({r['ticker'] for r in rows if isinstance(r, dict) and r.get('ticker')})))
PYEOF
  ) || return 1
  [ -n "$tickers" ] || { echo "prices_topup: no tickers in $SNAPSHOT"; return 1; }
  # shellcheck disable=SC2086
  "$VPY" scripts/download_prices.py --output-dir output/prices --max-age-days 2 --tickers $tickers
}

if wants enrich; then
  run enrich_fdic     soft "$VPY" scripts/enrich_fdic.py     "$SNAPSHOT"
  run enrich_reit     soft "$VPY" scripts/enrich_reit.py     "$SNAPSHOT"
  run enrich_xbrl     soft "$VPY" scripts/enrich_xbrl.py     "$SNAPSHOT"
  run enrich_pipeline soft "$VPY" scripts/enrich_pipeline.py "$SNAPSHOT"
  # News sentiment read by Claude (sent_* fields, measured, never scored) and
  # output/sentiment_<date>.json for the summary email. Off unless
  # SENTIMENT_ENABLED=1 in .env. It stops itself at its dollar cap or after
  # 25 minutes and keeps what it has read.
  if [ "${SENTIMENT_ENABLED:-0}" = 1 ]; then
    run enrich_sentiment soft "$VPY" scripts/enrich_sentiment.py "$SNAPSHOT" \
      || note "news sentiment not updated tonight"
  fi
  # Tickers that entered Phase 2 tonight without a parquet got a Close-only
  # stub; --max-age-days upgrades stubs and skips everything already current.
  run prices_topup    soft prices_topup
  if has_supabase; then
    # Off-site copy of the price parquets (cloud step 05e2); only files
    # whose size changed are uploaded.
    run price_cache_save soft "$VPY" scripts/price_cache.py save --prices-dir output/prices
  fi
  # The SPDRs' daily holdings for the render's ETF look-through
  # (data/etf_holdings.py). Archived under output/etf_holdings/, the only
  # history issuer files have. A failure costs the night's ETF read only.
  run etf_holdings    soft "$VPY" scripts/fetch_etf_holdings.py
  # Must follow every enrichment so the banners pick the fields up.
  sidemodels_join
  # Each stock's composite over the last 26 weeks, re-scored with today's
  # model (scripts/score_history.py), for the report's and the app's score
  # trend and prior-run score. Seconds when the model is unchanged, a full
  # rebuild (~10 s) when it changed. A failure keeps last night's cache; the
  # render then reads prior scores from the stored snapshot.
  run score_history   soft "$VPY" scripts/score_history.py --results-dir output \
    --date "$RUNDATE" --archive-dir "$SNAP_WT"
  # No company is dropped: note tonight's rows, so one missing from a later
  # night keeps its last known figures and re-enters if it still trades.
  run kept_companies  soft "$VPY" scripts/kept_companies.py update "$SNAPSHOT" --archive-dir "$SNAP_WT" \
    || note "kept companies not updated; last night's file stays"
  run render          soft "$VPY" scripts/rescore_and_render.py "$SNAPSHOT" --prices-dir output/prices
  # Your portfolio groupings (portfolio/portfolios.json): stats + change
  # alerts. Before the archive, so portfolio_alerts.json rides into
  # data/snapshots, where .github/workflows/portfolio-alerts.yml reads it.
  run portfolio_alerts soft "$VPY" scripts/portfolios.py alerts --results-dir output --date "$RUNDATE" \
    --out "output/portfolio_alerts_$RUNDATE.txt" --json output/portfolio_alerts.json \
    --markdown "output/portfolio_alerts_$RUNDATE.md" --pages-url "$SITE_URL"
fi

# ---------------------------------------------------------------- archive
# Supabase publish (cloud step 06a). Skipped without the secrets. With
# DB_PRIMARY=1 (the P6 cutover) a failure fails the run, but never stops the
# git archive below, so the day is never lost.
db_publish() {
  if ! has_supabase; then
    if [ "$DB_PRIMARY" = 1 ]; then
      echo "DB_PRIMARY=1 but SUPABASE_URL/SUPABASE_SERVICE_ROLE_KEY are not set"; return 1
    fi
    echo "SUPABASE_URL/SUPABASE_SERVICE_ROLE_KEY not set; skipping"; return 0
  fi
  "$VPY" scripts/db_publish.py "$SNAPSHOT"
}

# The weekly backtest commits to data/snapshots too, from its own clone, so
# the worktree can be behind the remote. Fast-forward before writing into it.
archive_sync() {
  git -C "$SNAP_WT" pull -q --ff-only origin data/snapshots
}

# The state files that ride with the snapshot. The Mac keeps them locally, but
# the branch is their off-machine record: the weekly backtest, RECOVERY.md and
# a move back to the cloud all read them there, and the portfolio-alerts
# workflow reads portfolio_alerts.json from it.
archive_state_files() {
  local f
  cp output/rating_history.json "$SNAP_WT/" 2>/dev/null || true
  for f in portfolio_nav.json portfolio_alerts.json; do
    [ -s "output/$f" ] && cp "output/$f" "$SNAP_WT/$f"
  done
  # Guarded on size: a near-empty skip list must not replace the learned one.
  if [ "$(wc -c < data/cache/screen_skip.json 2>/dev/null || echo 0)" -gt 10000 ]; then
    cp data/cache/screen_skip.json "$SNAP_WT/screen_skip.json"
  fi
  git -C "$SNAP_WT" add "results_$RUNDATE.json.gz" blobs || return 1
  for f in rating_history.json portfolio_nav.json portfolio_alerts.json screen_skip.json; do
    [ -f "$SNAP_WT/$f" ] && { git -C "$SNAP_WT" add "$f" || return 1; }
  done
  return 0
}

# A rejected push is most likely the weekly backtest's commit landing first:
# rebase on the new tip (the two never touch the same files) and retry.
archive_push() {
  local i
  for i in 1 2 3; do
    git -C "$SNAP_WT" push -q origin data/snapshots && return 0
    [ "$i" = 3 ] && break
    echo "archive: push failed (attempt $i); rebasing on the remote tip"
    if ! git -C "$SNAP_WT" pull -q --rebase origin data/snapshots; then
      git -C "$SNAP_WT" rebase --abort 2>/dev/null
      return 1
    fi
    sleep $(( i * 10 ))
  done
  return 1
}

DB_RC=""
ARCHIVED=1
if wants archive; then
  run db_publish soft db_publish; DB_RC=$?
  [ "$DRY_RUN" = 1 ] && DB_RC=0
  if [ "$DB_RC" != 0 ]; then
    if [ "$DB_PRIMARY" = 1 ]; then note "db_publish failed with DB_PRIMARY=1 — the run is failed (the git archive still runs)"
    else note "db_publish failed (non-blocking until DB_PRIMARY=1)"; fi
  fi
  ARCHIVED=0
  run archive_sync soft archive_sync \
    || note "archive: could not fast-forward the data/snapshots worktree; the push will rebase"
  run archive_snapshot blocking "$VPY" scripts/archive_snapshot.py "$SNAPSHOT" --dest "$SNAP_WT"
  rc=$(tail -1 "$STEPLOG" | cut -f2)
  case "$rc" in
    0|dry-run)
      # blobs/: the snapshot's edgar_history is stored there by hash; only
      # the histories that changed since the last run are new files.
      run archive_add blocking archive_state_files
      if [ "$DRY_RUN" = 1 ] || ! git -C "$SNAP_WT" diff --cached --quiet; then
        run archive_commit blocking git -C "$SNAP_WT" commit -q -m "Snapshot: $RUNDATE"
      else
        note "archive: results_$RUNDATE.json.gz unchanged on data/snapshots — nothing to commit"
      fi
      run archive_push blocking archive_push
      [ "$BLOCKED" = 0 ] && ARCHIVED=1 ;;
    2) note "archive: snapshot breached the 80 MiB guard — NOT pushed (size fix needed)" ;;
    *) note "archive: archive_snapshot.py failed (rc=$rc) — NOT pushed" ;;
  esac
  # Reports and publish still run: the local snapshot is valid; only the
  # corpus copy is missing, and that is reported as the run's failure.
  BLOCKED=0
fi

# ---------------------------------------------------------------- reports
if wants reports; then
  run portfolio_report soft "$VPY" scripts/portfolio_report.py --results-dir output/ --prices-dir output/prices
  # portfolio_alerts moved to the enrich step, before the archive.
  run gate_na_report   soft "$VPY" scripts/gate_na_report.py "$SNAPSHOT"
  run validate_ratings soft "$VPY" scripts/validate_ratings.py --snapshot "$SNAPSHOT" --prices-dir output/prices
  # The store's syncs never fail a step; this is where a store that stopped
  # keeping up with the snapshot shows as a failure.
  run store_check      soft "$VPY" scripts/check_snapshot_store.py --results-dir output --date "$RUNDATE" \
    || note "snapshot store is out of step with results_$RUNDATE.json (see the store_check output)"
  # The night's database verdict (cloud step 07e): published, row count and
  # SHA, rating-history parity, recorded in core.night_checks for the
  # DB_CUTOVER_STREAK. Needs the archive step's publish rc, so only when this
  # invocation ran it.
  if has_supabase && [ -n "$DB_RC" ]; then
    run db_check soft "$VPY" scripts/db_night_check.py record --date "$RUNDATE" --publish-rc "$DB_RC" \
      --results-dir output --status-file "$LOGDIR/db_check_$RUNDATE.txt"
  fi
fi

# ---------------------------------------------------------------- publish
publish() {
  local docs="$PAGES_WT/docs" f
  [ -f "$HTML" ] || { echo "publish: $HTML missing"; return 1; }
  [ -d "$docs" ] || { echo "publish: $docs missing (git worktree add .claude/worktrees/pages-live pages-live)"; return 1; }
  # Written every time, as the cloud publish does: the shard families are
  # tracked by manifest and conflict copies (a space in the name) never are;
  # _worker.js carries the Access config and is deployed to Cloudflare only.
  printf 'docs/vol/* *.json\ndocs/px/* *.json\ndocs/hist/* *.json\ndocs/details/* *.json\ndocs/app/detail/* *.json\ndocs/app/bond_px/* *.json\ndocs/_worker.js\n' \
    > "$PAGES_WT/.gitignore" || return 1
  cp "$HTML" "$docs/index.html" || return 1
  cp "$PAGES_HEADERS" "$docs/_headers" || return 1   # Cloudflare headers (inert on GitHub Pages)
  # The deploy workflow must live on the branch itself for the push trigger.
  mkdir -p "$PAGES_WT/.github/workflows" \
    && cp .github/workflows/deploy-pages.yml "$PAGES_WT/.github/workflows/deploy-pages.yml" || return 1
  for f in prices_meta.json hist_index.json details_index.json; do
    cp "output/$f" "$docs/$f" || { echo "publish: required sidecar output/$f missing"; return 1; }
  done
  # macro.json is optional; never publish yesterday's under today's HTML.
  if [ -f output/macro.json ]; then cp output/macro.json "$docs/macro.json" || return 1
  else rm -f "$docs/macro.json"; fi
  # bonds.json (Investing › Bond Valuations) is optional the same way.
  if [ -f output/bonds.json ]; then cp output/bonds.json "$docs/bonds.json" || return 1
  else rm -f "$docs/bonds.json"; fi
  # currencies.json (Investing › Currencies) likewise.
  if [ -f output/currencies.json ]; then cp output/currencies.json "$docs/currencies.json" || return 1
  else rm -f "$docs/currencies.json"; fi
  # crypto.json (Investing › Crypto) likewise.
  if [ -f output/crypto.json ]; then cp output/crypto.json "$docs/crypto.json" || return 1
  else rm -f "$docs/crypto.json"; fi
  # paper.json (Portfolios › the paper portfolio's Paper account tab): only
  # this machine has the paper bot's records; public by choice.
  if [ -f output/paper.json ]; then cp output/paper.json "$docs/paper.json" || return 1
  else rm -f "$docs/paper.json"; fi
  # rating_history.json (the app's Changes screen) and portfolio_alerts.json
  # (its Alerts), both already written by the run but never published before.
  for f in rating_history.json portfolio_alerts.json; do
    if [ -f "output/$f" ]; then cp "output/$f" "$docs/$f" || return 1
    else rm -f "$docs/$f"; fi
  done
  # The iOS app's feed: latest.json + manifest.json here, app/detail/ by
  # manifest in publish_vol_shards.py below. Optional the way macro.json is,
  # and for a stronger reason — the app treats a manifest it cannot match as
  # "no new night", so a half-copied app/ is worse than none.
  if [ -f output/app/manifest.json ] && [ -f output/app/latest.json ]; then
    mkdir -p "$docs/app" || return 1
    cp output/app/latest.json "$docs/app/latest.json" || return 1
    # Sector Analysis, the screener, the gates, ETFs and portfolios; dated,
    # and best-effort like their writer, so a night without one publishes
    # the rest and drops last night's copy.
    for f in sectors.json screener.json gates.json etfs.json portfolios.json; do
      if [ -f "output/app/$f" ]; then cp "output/app/$f" "$docs/app/$f" || return 1
      else rm -f "$docs/app/$f"; fi
    done
    rm -f "$docs/app/kept.json"   # retired 2027-01-01
    cp output/app/manifest.json "$docs/app/manifest.json" || return 1
    # Bond price history for the app's Charts › Bonds (app/bond_px/, one file
    # per first two CUSIP characters): the bond repo's output/history/
    # tables, for the bonds in bonds.json. Best-effort: a failure costs the
    # history, never the night (scripts/publish_bond_history.py).
    if [ -f output/bonds.json ]; then
      "$VPY" scripts/publish_bond_history.py output/bonds.json "$docs/app/bond_px" \
        || { echo "publish: bond history skipped"; rm -rf "$docs/app/bond_px"; }
    else
      rm -rf "$docs/app/bond_px"
    fi
  else
    rm -rf "$docs/app"
  fi
  rm -f "$docs/prices.json"   # retired 2026-08-11
  rm -f "$docs/hist.json" "$docs/details.json"   # split into hist/ and details/ (P4c)
  "$VPY" scripts/publish_vol_shards.py || { echo "publish: shard sync failed"; return 1; }
  git -C "$PAGES_WT" add -A || return 1
  if git -C "$PAGES_WT" rev-parse -q --verify HEAD >/dev/null; then
    git -C "$PAGES_WT" commit -q --amend -m "Pages: $RUNDATE" || return 1
  else
    git -C "$PAGES_WT" commit -q -m "Pages: $RUNDATE" || return 1
  fi
  # The live check is publish_cloudflare's: GitHub Pages is being retired
  # (cloudflare/README.md), so its address is not a sign of a good night.
  git -C "$PAGES_WT" push -q --force origin pages-live || return 1
  echo "publish: pushed pages-live"
}

# The same docs/ to Cloudflare Pages (cloud step 08b), behind the Access
# login (cloudflare/README.md). Refuses to deploy without the Access config,
# and fails if an anonymous request gets the report.
publish_cloudflare() {
  local docs="$PAGES_WT/docs" url code i live
  [ -s "$docs/index.html" ] || { echo "no $docs/index.html — the publish step did not build the site"; return 1; }
  "$VPY" scripts/stage_pages_worker.py "$docs" \
    || { echo "refusing to deploy: set CF_ACCESS_TEAM_DOMAIN and CF_ACCESS_AUD (cloudflare/README.md)"; return 1; }
  "$VPY" scripts/check_pages_limits.py "$docs" || { rm -f "$docs/_worker.js"; return 1; }
  command -v npx >/dev/null || { rm -f "$docs/_worker.js"; echo "npx not found — install Node.js for wrangler"; return 1; }
  npx -y "wrangler@$WRANGLER_VERSION" pages deploy "$docs" --project-name "$CF_PAGES_PROJECT" \
    --branch main --commit-dirty=true --commit-message "Pages: $RUNDATE"
  code=$?; rm -f "$docs/_worker.js"
  [ "$code" = 0 ] || return 1
  url="$SITE_URL"
  code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 30 "$url" 2>/dev/null || true)"
  case "$code" in
    200) echo "ERROR: $url serves the report WITHOUT a login — check the Access application (cloudflare/README.md)"; return 1 ;;
    302|303|401|403) echo "anonymous request refused as expected ($code)" ;;
    *) echo "WARNING: anonymous request to $url returned $code" ;;
  esac
  if [ -z "${CF_ACCESS_CLIENT_ID:-}" ] || [ -z "${CF_ACCESS_CLIENT_SECRET:-}" ]; then
    echo "WARNING: deployed, but CF_ACCESS_CLIENT_ID/CF_ACCESS_CLIENT_SECRET are unset, so the live check cannot sign in"
    return 1
  fi
  live="$(mktemp -t run_daily_cf)"
  for i in $(seq 1 10); do
    # The service token goes in a curl config on stdin, never argv.
    printf 'header = "CF-Access-Client-Id: %s"\nheader = "CF-Access-Client-Secret: %s"\n' \
        "$CF_ACCESS_CLIENT_ID" "$CF_ACCESS_CLIENT_SECRET" \
      | curl -sS --max-time 30 -K - -o "$live" "$url" 2>/dev/null || true
    if grep -q "$RUNDATE" "$live" 2>/dev/null; then
      rm -f "$live"; echo "live: $url serves the $RUNDATE report"; return 0
    fi
    sleep 30
  done
  rm -f "$live"
  echo "WARNING: $url did not show $RUNDATE within 5 minutes of the deploy"
  return 1
}

# Coverage floor (cloud step 05h, data/coverage.py). The analysis stamps how
# many rows it kept against the prior snapshot; under 70% the night is a data
# failure, not a market event (2026-09-30: 739 of 2,514 after Yahoo
# rate-limited the host). Such a run is still archived above, and a re-run of
# the same date supersedes it, but neither site is published, so the live
# report stays at the last good run. db_publish applies the same floor on its
# own. Checked here rather than before the archive so a --from publish resume
# is gated too; --force publishes anyway. Exit 4 = degraded, which also makes
# the run's status "degraded".
COVERAGE_LINE=""
coverage_check() {
  local out rc
  out="$("$VPY" scripts/check_coverage.py "$SNAPSHOT" 2>&1)"; rc=$?
  printf '%s\n' "$out"
  COVERAGE_LINE="$(printf '%s\n' "$out" | grep '^COVERAGE ' | tail -1)"
  return "$rc"
}

if wants publish; then
  DEGRADED=0
  run coverage soft coverage_check
  case "$(tail -1 "$STEPLOG" | cut -f2)" in
    0|dry-run) ;;
    4)
      if [ "$FORCE" = 1 ]; then
        note "${COVERAGE_LINE:-coverage under the floor} — --force, publishing anyway"
      else
        DEGRADED=1
        note "${COVERAGE_LINE:-coverage under the floor} — archived, but not published; the sites keep the last good report (override: scripts/run_daily.sh --from publish --date $RUNDATE --force)"
      fi ;;
    *) note "coverage check failed (${COVERAGE_LINE:-no COVERAGE line}) — treated as not degraded" ;;
  esac
  if [ "$DEGRADED" = 0 ]; then
    run publish soft publish || note "publish failed — retry with: scripts/run_daily.sh --from publish --date $RUNDATE"
    if [ -n "${CLOUDFLARE_API_TOKEN:-}" ] && [ -n "${CLOUDFLARE_ACCOUNT_ID:-}" ] && [ -n "${CF_PAGES_PROJECT:-}" ]; then
      run publish_cloudflare soft publish_cloudflare \
        || note "Cloudflare publish failed — the site and the app may still show the last report; retry with: scripts/run_daily.sh --from publish --date $RUNDATE"
    else
      # Without it nobody has checked that the report is live anywhere.
      note "Cloudflare publish is not configured (CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID, CF_PAGES_PROJECT) — the live site was not updated"
      [ "$DRY_RUN" = 1 ] || SOFT_FAIL=1
    fi
  fi
fi

# ---------------------------------------------------------------- compact
# Last, so nothing later in the run reads a file this gzips. Every snapshot
# reader accepts the .gz form; see scripts/compact_output.py.
if wants compact; then
  run compact_output soft "$VPY" scripts/compact_output.py --results-dir output \
      --keep-plain "$KEEP_PLAIN" --apply
fi

# ---------------------------------------------------------------- done
if [ "$ARCHIVED" = 0 ]; then
  finish failed 1
elif [ "$DB_PRIMARY" = 1 ] && [ -n "$DB_RC" ] && [ "$DB_RC" != 0 ]; then
  finish failed 1
elif [ "$SOFT_FAIL" = 1 ]; then
  finish degraded 3
else
  finish ok 0
fi
