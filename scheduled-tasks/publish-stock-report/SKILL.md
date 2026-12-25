---
name: publish-stock-report
description: Publish today's stock analysis HTML to GitHub Pages via the single-commit pages-live branch
---

You are running the publish step for the daily stock analysis. This task copies the report artifacts into the `pages-live` worktree, amends that branch's single commit, and force-pushes so GitHub Pages serves the fresh report — **without growing git history** (the branch always holds exactly one commit).

**Preferred path:** the same publish is implemented in `scripts/run_daily.sh`, and the nightly run does it automatically. To (re)publish a run by hand, run this as one background Bash call, with RUNDATE substituted:
```
cd "/Volumes/LaCie/Projects/Workspace Folder"; scripts/run_daily.sh --from publish --date RUNDATE
```
It performs Steps 1-4 below and verifies the live URL. Use the manual steps only if the script itself is broken.

This routine assumes `output/stock_analysis_results_YYYY-MM-DD.html` already exists for the run date — produced by the `daily-stock-analysis` routine. If the HTML is missing, stop and report; there is nothing to publish.

## Run date (IMPORTANT)
Use the **run-START date** of the analysis, not `$(date)` — if the 3–6 h analysis crossed midnight, `$(date)` is wrong. Determine RUNDATE from the newest `output/stock_analysis_results_*.html` and substitute it literally in the commands below.

## Paths
- **Main repo:** `/Volumes/LaCie/Projects/Workspace Folder`
- **Pages worktree:** `/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live` (branch `pages-live`)
- **Live site:** https://stock-analysis-model.pages.dev/ (Cloudflare Pages, behind a login)

If the worktree is missing, recreate it: `git worktree add .claude/worktrees/pages-live pages-live`

## IMPORTANT: Command format
Each command is a **separate** Bash call (single line each). This is required for permission matching to work.

## Steps

### 1. Verify the run's HTML exists
```
ls -la "/Volumes/LaCie/Projects/Workspace Folder/output/stock_analysis_results_RUNDATE.html"
```
If the file is missing, stop and report — there's nothing to publish. Do not proceed.

### 2. Copy the seven artifacts into the Pages worktree
The HTML lazy-loads `prices_meta.json`, `hist_index.json`, `details_index.json`, `macro.json`, the per-ticker shards in `vol/`, `px/` and `hist/`, and the numbered `details/` parts from its own directory at runtime, so **all of them must be published together**. (`hist.json` and `details.json` were split into `hist/` and `details/` on 2026-09-27 to fit Cloudflare Pages' 25 MiB per-file limit; delete any stale `docs/hist.json` or `docs/details.json`.) (The dense `prices.json` is retired — per-ticker `px/` shards + the small `prices_meta.json` replaced it on 2026-08-11; if a `docs/prices.json` is still present, delete it as part of the publish.) Run each as a **separate** Bash call:
```
cp "output/stock_analysis_results_RUNDATE.html" "/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live/docs/index.html"
```
```
cp "/Volumes/LaCie/Projects/Workspace Folder/output/prices_meta.json" "/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live/docs/prices_meta.json"
```
```
cp "/Volumes/LaCie/Projects/Workspace Folder/output/hist_index.json" "/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live/docs/hist_index.json"
```
```
cp "/Volumes/LaCie/Projects/Workspace Folder/output/details_index.json" "/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live/docs/details_index.json"
```
```
cp "/Volumes/LaCie/Projects/Workspace Folder/output/macro.json" "/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live/docs/macro.json"
```
`macro.json` backs the Macro Outlook tab. Unlike the other sidecars it is **optional**: the run omits it when FRED is unreachable, and the HTML then renders with no Macro Outlook tab at all (`_MACRO_AVAILABLE=false`), so a missing file is a valid state rather than a failure. Within it, the `narrative` key (the Economic Narrative card) additionally requires `ANTHROPIC_API_KEY` in the main repo's `.env` at render time — a macro.json without a narrative means the key was missing or the Claude API call failed, which the analysis run's log reports but does not fail on. If `output/macro.json` does not exist, skip this copy AND delete any stale `docs/macro.json` — publishing yesterday's macro data under today's HTML is the one outcome to avoid. When the file does exist the copy must not be skipped: the HTML advertises the tab, and without the sidecar the tab opens to "Macro history failed to load".
```
PYTHON="$HOME/.venvs/stock-model/bin/python"; cd "/Volumes/LaCie/Projects/Workspace Folder"; "$PYTHON" scripts/publish_vol_shards.py
```
(The HTML cp source is relative — run from the main repo root. The sidecar paths are absolute so they work from any cwd. `publish_vol_shards.py` syncs **all four** shard directories — `vol/` from the `vol` manifest and `px/` from the `manifest` key of `prices_meta.json`, `hist/` from `hist_index.json`, and `details/` from `details_index.json`.)

**The shard sync is not optional, and must NOT be a `cp -R` or a bare `rsync`.** `docs/vol/` holds ~2,300 per-ticker volume shards (~59 MB) that feed the popup price chart's volume strip, and `docs/px/` holds ~2,300 per-ticker close-price shards (~53 MB) that feed every price chart.

Two independent hazards make a wholesale directory copy wrong:
1. **Staleness.** The shard set changes run to run (2,284 on 2026-08-05 → 2,288 on 2026-08-07), so "the directory is already there" is never evidence it is current. Skipping the sync publishes today's `index.html` against yesterday's volume data — no error, the popups just silently show stale or missing volume bars. Missed on the 2026-08-07 run, caught only by diffing shard counts.
2. **iCloud conflict copies.** The repo is under `~/Desktop`, which iCloud Drive syncs, so `output/vol/` continuously re-accumulates space-suffixed duplicates (`AAPL 2.json`, mode 600 vs 644 for real shards). They regenerate *after* any sweep — 2,137 of 4,425 files on 2026-08-08 — so no copy that walks the directory can be trusted.

`scripts/publish_vol_shards.py` therefore copies **by manifest**: it reads the `vol` and `manifest` keys of `output/prices_meta.json` (the only lists the client ever requests), copies exactly those `<ticker>.json` files into `docs/vol/` and `docs/px/` respectively, deletes anything in either destination not on its manifest, and asserts each destination set equals its manifest before returning non-zero on any mismatch. If it exits non-zero, stop and report — do not publish.

If any sidecar is missing, the `cp` will fail; if a manifested shard is missing, the shard script exits non-zero. Either way, stop and report rather than publishing partial state — the page silently fails to load charts/details instead of erroring.

### 3. Amend the single commit and force-push
```
git -C "/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live" add -A
```
```
git -C "/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live" commit --amend -m "Pages: RUNDATE"
```
```
git -C "/Volumes/LaCie/Projects/Workspace Folder/.claude/worktrees/pages-live" push --force origin pages-live
```
`git add -A` is safe against iCloud junk because the `pages-live` worktree carries a `.gitignore` with `docs/vol/* *.json` — no real ticker symbol contains a space, so this ignores every conflict copy while leaving genuine shards tracked. This is deliberate belt-and-braces: the shards regenerate continuously, including in the window between the manifest copy and the `add`. If that `.gitignore` ever goes missing, recreate it before staging, and sanity-check with `git status --porcelain | wc -l` — a publish should stage roughly the shard delta plus four files, never ~2,000 extra.

The push triggers `.github/workflows/deploy-pages.yml` (which lives on the `pages-live` branch itself). `--force` is expected and required — the branch history is intentionally always exactly one commit, so old artifact blobs become unreachable instead of accumulating.

### 4. Verify the deploy
Wait for the workflow run on branch `pages-live` to complete:
```
gh run list --repo danmcooper-ops/stock-analysis-model --branch pages-live --limit 1
```
That workflow only serves GitHub Pages, which is being retired (`cloudflare/README.md`); skip this check once it is disabled.

The site readers use is Cloudflare's, and these manual steps do not deploy it: only `run_daily.sh --from publish` does, and it signs in to check that the live page shows RUNDATE. Without the script, confirm only that the login still guards the site:
```
curl -sS -o /dev/null -w "%{http_code}" "https://stock-analysis-model.pages.dev/"
```
Expect `302`. A `200` means the report is readable without a login: report it.

## Success criteria
- All seven artifacts copied and committed to `pages-live` (single amended commit) — `index.html`, the three required sidecars (`prices_meta.json`, `hist_index.json`, `details_index.json`), `macro.json` when the run produced one (see Step 2), **and all four shard directories (`vol/`, `px/`, `hist/`, `details/`)**
- `scripts/publish_vol_shards.py` exited 0 (`docs/vol` and `docs/px` each match their `prices_meta.json` manifest exactly). Do **not** substitute a raw `ls output/vol | wc -l` comparison — those directories contain iCloud conflict copies and will not match by design
- Force-push succeeded and the deploy workflow completed green
- The Cloudflare deploy succeeded (the script's `publish_cloudflare` step exited 0)

## Notes
- **main is not touched by this routine.** `docs/` is gitignored on main; the report is served exclusively from `pages-live`. The old sweet-gauss copy→merge→fast-forward flow is retired (as is its merge-order snag).
- If `git commit --amend` fails because the branch has no commit yet (fresh worktree after a re-clone), use a plain `git commit -m "Pages: RUNDATE"` for that first publish.
- The `github-pages` environment allows deploys from `pages-live` (branch policy added 2026-07-18). If a deploy fails with "not allowed to deploy due to environment protection rules", re-add it: `gh api -X POST repos/danmcooper-ops/stock-analysis-model/environments/github-pages/deployment-branch-policies -f name=pages-live`
- This task can be invoked manually to retry publishing without re-running the 3–6 hour analysis.
- **Template-only changes (CSS/JS in `templates/report.html`) need no manual republish.** The daily routine's Step 0.5 fast-forwards `main` before rendering, so a template PR merged on GitHub is picked up by the next nightly render and published here in Step 8. Republish by hand between runs only when the live page has to change today. The proper route is `rescore_and_render.py` on the newest `output/results_*.json` followed by this routine — that needs the local `output/prices` cache and the prior snapshots next to the output, or the render silently drops the price charts and Yesterday's Rating. Without those artifacts (e.g. from a remote session), the fallback is to patch the served `docs/index.html` directly: diff its `<style>` block against the template's, confirm the only differences are the intended change, swap the block in, and push. Done 2026-09-01 for the menu restyle; because that session could not amend/force-push, it left a second commit on `pages-live`, which the next nightly force-push replaces.
- All required allow rules are in `.claude/settings.json` so the routine runs unassisted.
