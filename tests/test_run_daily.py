# tests/test_run_daily.py
"""scripts/run_daily.sh, the Mac nightly pipeline (scheduled-tasks/MAC-MINI-SETUP.md).

The steps it gained from the cloud run.sh: the plan they appear in, the
.env loader, and the data/snapshots archive, which now shares its branch with
the weekly backtest's own clone and so has to survive a moved tip."""

import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DAILY = os.path.join(REPO, 'scripts', 'run_daily.sh')

pytestmark = pytest.mark.skipif(shutil.which('bash') is None or shutil.which('git') is None,
                                reason='needs bash and git')


def _src():
    return open(RUN_DAILY, encoding='utf-8').read()


def _fn(name):
    m = re.search(rf'^{name}\(\) {{\n.*?^}}\n', _src(), re.S | re.M)
    assert m, f'{name}() not found in run_daily.sh'
    return m.group(0)


def _dry_run(tmp_path, env_file=None, extra_env=None):
    """The --dry-run plan, as the list of step names it would run."""
    # macOS `mktemp -t prefix`; GNU mktemp wants a template.
    shim = tmp_path / 'bin'
    shim.mkdir()
    real_mktemp = shutil.which('mktemp')
    (shim / 'mktemp').write_text(
        f'#!/bin/bash\n[ "$1" = -t ] && exec {real_mktemp} "${{TMPDIR:-/tmp}}/$2.XXXXXX"\n'
        f'exec {real_mktemp} "$@"\n', encoding='utf-8')
    (shim / 'mktemp').chmod(0o755)
    repo = tmp_path / 'repo'
    (repo / 'scripts').mkdir(parents=True)
    shutil.copy(RUN_DAILY, repo / 'scripts' / 'run_daily.sh')
    subprocess.run(['git', 'init', '-q', '-b', 'main', str(repo)], check=True)
    if env_file is not None:
        (repo / '.env').write_text(env_file, encoding='utf-8')
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(('SUPABASE_', 'CLOUDFLARE_', 'CF_', 'SEC_EMAIL', 'DB_'))}
    env = {**base, 'PATH': f'{shim}:{os.environ["PATH"]}', 'HOME': str(tmp_path),
           'PYTHON': shutil.which('python3') or 'python3', **(extra_env or {})}
    r = subprocess.run(['bash', str(repo / 'scripts' / 'run_daily.sh'), '--dry-run',
                        '--date', '2026-09-25'],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    return re.findall(r'^--- \[(\w+)\]', r.stdout, re.M)


def test_sentiment_step_is_off_until_switched_on(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    env = {'SENTIMENT_ENABLED': '0'}
    assert 'enrich_sentiment' not in _dry_run(tmp_path / 'a', extra_env=env)
    steps = _dry_run(tmp_path / 'b', extra_env={'SENTIMENT_ENABLED': '1'})
    assert steps.index('enrich_pipeline') + 1 == steps.index('enrich_sentiment') < steps.index('render')


def test_plan_without_secrets_matches_the_old_pipeline_plus_topup(tmp_path):
    steps = _dry_run(tmp_path)
    for absent in ('sec_cache_save', 'price_cache_save', 'db_check', 'publish_cloudflare'):
        assert absent not in steps
    # db_publish always runs (and skips itself), as step 06a does in the cloud.
    order = ['analyze', 'enrich_pipeline', 'prices_topup', 'etf_holdings', 'render', 'portfolio_alerts',
             'db_publish', 'archive_sync', 'archive_snapshot', 'archive_add',
             'archive_commit', 'archive_push', 'store_check', 'coverage', 'publish',
             'compact_output']
    assert [s for s in steps if s in order] == order


def test_plan_with_secrets_in_env_file_adds_the_cloud_steps(tmp_path):
    steps = _dry_run(tmp_path, env_file=(
        'SUPABASE_URL=https://x.supabase.co\nSUPABASE_SERVICE_ROLE_KEY=k\n'
        'CLOUDFLARE_API_TOKEN=t\nCLOUDFLARE_ACCOUNT_ID=a\nCF_PAGES_PROJECT=p\n'))
    for present in ('sec_cache_save', 'price_cache_save', 'db_check', 'publish_cloudflare'):
        assert present in steps
    assert steps.index('price_cache_save') < steps.index('render')
    assert steps.index('db_publish') < steps.index('archive_snapshot')


def test_env_loader_keeps_the_environment_and_quotes_values(tmp_path):
    src = _src()
    m = re.search(r'^if \[ -f \.env \]; then\n.*?^fi\n', src, re.S | re.M)
    assert m
    (tmp_path / '.env').write_text(
        '# comment\nSEC_EMAIL = a@b.c \nTIINGO_API_KEY=from-file\n'
        'ODD=has spaces; $(echo injected)\nnot a line\n', encoding='utf-8')
    script = (f'VPY={shutil.which("python3") or "python3"}\n' + m.group(0)
              + 'printf "%s|%s|%s" "$SEC_EMAIL" "$TIINGO_API_KEY" "$ODD"\n')
    env = {k: v for k, v in os.environ.items() if k not in ('SEC_EMAIL', 'ODD')}
    env['TIINGO_API_KEY'] = 'from-env'
    r = subprocess.run(['bash', '-c', script], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=30)
    assert r.stdout == 'a@b.c|from-env|has spaces; $(echo injected)', r.stderr


def _git(*args, cwd):
    subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True)


def _snapshots_remote(tmp_path):
    """A bare remote holding data/snapshots, and the Mac's worktree of it."""
    remote = tmp_path / 'remote.git'
    _git('init', '-q', '--bare', str(remote), cwd=tmp_path)
    seed = tmp_path / 'seed'
    _git('init', '-q', '-b', 'data/snapshots', str(seed), cwd=tmp_path)
    for k, v in (('user.name', 't'), ('user.email', 't@example.com')):
        _git('config', k, v, cwd=seed)
    (seed / 'results_2026-09-24.json.gz').write_text('old', encoding='utf-8')
    _git('add', '-A', cwd=seed)
    _git('commit', '-q', '-m', 'Snapshot: 2026-09-24', cwd=seed)
    _git('push', '-q', str(remote), 'data/snapshots', cwd=seed)
    wt = tmp_path / 'snapshots-data'
    _git('clone', '-q', '-b', 'data/snapshots', str(remote), str(wt), cwd=tmp_path)
    for k, v in (('user.name', 't'), ('user.email', 't@example.com')):
        _git('config', k, v, cwd=wt)
    return remote, seed, wt


def _archive(tmp_path, wt, rundate='2026-09-25', sync=True):
    """Run the archive's add/commit/push with run_daily.sh's own functions."""
    work = tmp_path / 'work'
    (work / 'output').mkdir(parents=True)
    (work / 'data' / 'cache').mkdir(parents=True)
    (work / 'output' / 'rating_history.json').write_text('{"h": 1}', encoding='utf-8')
    (work / 'output' / 'portfolio_alerts.json').write_text('{"a": 1}', encoding='utf-8')
    (work / 'data' / 'cache' / 'screen_skip.json').write_text('{}', encoding='utf-8')  # too small
    (wt / f'results_{rundate}.json.gz').write_text('new', encoding='utf-8')
    (wt / 'blobs').mkdir(exist_ok=True)
    (wt / 'blobs' / 'x.json.gz').write_text('b', encoding='utf-8')
    script = ('set -uo pipefail\n'
              f'SNAP_WT="{wt}"; RUNDATE={rundate}\n'
              + _fn('archive_sync') + _fn('archive_state_files') + _fn('archive_push')
              + 'archive_sync || echo "sync failed"\n'
              + 'archive_state_files || exit 11\n'
              + f'git -C "$SNAP_WT" commit -q -m "Snapshot: {rundate}" || exit 12\n'
              + 'archive_push || exit 13\n')
    # archive_push sleeps between attempts; keep the test fast.
    script = script.replace('sleep $(( i * 10 ))', 'sleep 0')
    if not sync:
        # A commit that lands between the sync and the push.
        script = script.replace('git -C "$SNAP_WT" pull -q --ff-only origin data/snapshots', 'true')
    return subprocess.run(['bash', '-c', script], cwd=work, capture_output=True,
                          text=True, timeout=60)


def _remote_tree(seed, remote):
    _git('fetch', '-q', str(remote), 'data/snapshots', cwd=seed)
    out = subprocess.run(['git', 'ls-tree', '-r', '--name-only', 'FETCH_HEAD'], cwd=seed,
                         check=True, capture_output=True, text=True).stdout.split()
    log = subprocess.run(['git', 'log', '--format=%s', 'FETCH_HEAD'], cwd=seed,
                         check=True, capture_output=True, text=True).stdout.splitlines()
    return out, log


def test_archive_commits_the_state_files_with_the_snapshot(tmp_path):
    remote, seed, wt = _snapshots_remote(tmp_path)
    r = _archive(tmp_path, wt)
    assert r.returncode == 0, r.stdout + r.stderr
    files, log = _remote_tree(seed, remote)
    assert {'results_2026-09-25.json.gz', 'blobs/x.json.gz', 'rating_history.json',
            'portfolio_alerts.json'} <= set(files)
    assert 'screen_skip.json' not in files          # under the 10 KB guard
    assert log[0] == 'Snapshot: 2026-09-25'


def test_archive_survives_a_weekly_commit_landing_between_sync_and_push(tmp_path):
    remote, seed, wt = _snapshots_remote(tmp_path)
    # The weekly backtest pushes from its own clone after the worktree synced:
    # the sync is skipped, so the push meets the moved tip.
    (seed / 'backtest_summary_2026-09-27.json').write_text('{}', encoding='utf-8')
    _git('add', '-A', cwd=seed)
    _git('commit', '-q', '-m', 'Weekly backtest: 2026-09-27', cwd=seed)
    _git('push', '-q', str(remote), 'data/snapshots', cwd=seed)
    r = _archive(tmp_path, wt, sync=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'rebasing on the remote tip' in r.stdout
    files, log = _remote_tree(seed, remote)
    assert 'backtest_summary_2026-09-27.json' in files and 'results_2026-09-25.json.gz' in files
    assert log[:2] == ['Snapshot: 2026-09-25', 'Weekly backtest: 2026-09-27']


def test_archive_sync_fast_forwards_a_behind_worktree(tmp_path):
    remote, seed, wt = _snapshots_remote(tmp_path)
    (seed / 'backtest_summary_2026-09-27.json').write_text('{}', encoding='utf-8')
    _git('add', '-A', cwd=seed)
    _git('commit', '-q', '-m', 'Weekly backtest: 2026-09-27', cwd=seed)
    _git('push', '-q', str(remote), 'data/snapshots', cwd=seed)
    r = _archive(tmp_path, wt)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'rebasing' not in r.stdout             # the sync already caught up
    _, log = _remote_tree(seed, remote)
    assert log[:2] == ['Snapshot: 2026-09-25', 'Weekly backtest: 2026-09-27']


def _publish_gate(tmp_path, coverage_rc, force=0, project='p'):
    """Run the publish section with check_coverage.py exiting coverage_rc;
    publish/publish_cloudflare only record that they were called."""
    m = re.search(r'^if wants publish; then\n.*?^fi\n', _src(), re.S | re.M)
    assert m
    fake = tmp_path / 'fake_python'
    fake.write_text(f'#!/bin/bash\necho "COVERAGE 739/2514 rows (29%) DEGRADED"\nexit {coverage_rc}\n',
                    encoding='utf-8')
    fake.chmod(0o755)
    script = ('set -uo pipefail\n'
              f'VPY={fake}; SNAPSHOT=x.json; RUNDATE=2026-09-30; FORCE={force}\n'
              f'DRY_RUN=0; BLOCKED=0; SOFT_FAIL=0; STEPLOG={tmp_path}/steps; NOTES={tmp_path}/notes\n'
              ': > "$STEPLOG"; : > "$NOTES"\n'
              f'CLOUDFLARE_API_TOKEN=t; CLOUDFLARE_ACCOUNT_ID=a; CF_PAGES_PROJECT={project}\n'
              'wants() { true; }\n'
              'note() { printf \'%s\\n\' "$*" >>"$NOTES"; }\n'
              'publish() { echo CALLED publish; }\n'
              'publish_cloudflare() { echo CALLED cloudflare; }\n'
              + _fn('run')
              + re.search(r'^coverage_check\(\) \{\n.*?^\}\n', _src(), re.S | re.M).group(0)
              + m.group(0)
              + 'echo "SOFT_FAIL=$SOFT_FAIL"\n')
    r = subprocess.run(['bash', '-c', script], cwd=tmp_path, capture_output=True,
                       text=True, timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout, (tmp_path / 'notes').read_text(encoding='utf-8')


def test_coverage_under_the_floor_archives_but_does_not_publish(tmp_path):
    out, notes = _publish_gate(tmp_path, 4)
    assert 'CALLED' not in out
    assert 'SOFT_FAIL=1' in out                      # the run ends "degraded"
    assert 'COVERAGE 739/2514' in notes and 'not published' in notes
    assert '--from publish --date 2026-09-30 --force' in notes


def test_force_publishes_a_run_under_the_floor(tmp_path):
    out, notes = _publish_gate(tmp_path, 4, force=1)
    assert 'CALLED publish' in out and 'CALLED cloudflare' in out
    assert 'publishing anyway' in notes


def test_coverage_ok_publishes_both_sites(tmp_path):
    out, notes = _publish_gate(tmp_path, 0)
    assert 'CALLED publish' in out and 'CALLED cloudflare' in out
    assert 'SOFT_FAIL=0' in out and notes == ''


def test_publish_without_cloudflare_is_degraded(tmp_path):
    """Nothing else checks that the report is live, so it must not pass as ok."""
    out, notes = _publish_gate(tmp_path, 0, project='')
    assert 'CALLED publish' in out and 'CALLED cloudflare' not in out
    assert 'SOFT_FAIL=1' in out
    assert 'Cloudflare publish is not configured' in notes


def test_nothing_in_the_run_depends_on_github_pages():
    assert 'github.io' not in _src()
    assert 'PAGES_URL="https' not in _src()


@pytest.mark.parametrize('env, want', [
    ('', 'https://stock-analysis-model.pages.dev/'),
    ('CF_PAGES_PROJECT=p; CF_PAGES_URL=', 'https://p.pages.dev/'),
    ('CF_PAGES_PROJECT=p; CF_PAGES_URL=https://x.example/', 'https://x.example/'),
])
def test_site_url(env, want):
    line = re.search(r'^SITE_URL=.*$', _src(), re.M).group(0)
    base = {k: v for k, v in os.environ.items() if not k.startswith('CF_')}
    r = subprocess.run(['bash', '-c', f'set -u\n{env}\n{line}\nprintf %s "$SITE_URL"'], env=base,
                       capture_output=True, text=True, timeout=30)
    assert r.stdout == want, r.stderr


def test_a_broken_coverage_check_does_not_block_the_publish(tmp_path):
    out, notes = _publish_gate(tmp_path, 1)
    assert 'CALLED publish' in out
    assert 'treated as not degraded' in notes


def _main_remote(tmp_path):
    """A bare remote with main one commit ahead of a clone that has a
    feature branch already merged into it (the 2026-10-27 shape)."""
    remote = tmp_path / 'origin.git'
    _git('init', '-q', '--bare', '-b', 'main', str(remote), cwd=tmp_path)
    up = tmp_path / 'up'
    _git('init', '-q', '-b', 'main', str(up), cwd=tmp_path)
    for k, v in (('user.name', 't'), ('user.email', 't@example.com')):
        _git('config', k, v, cwd=up)
    (up / 'f.txt').write_text('1', encoding='utf-8')
    _git('add', '-A', cwd=up)
    _git('commit', '-q', '-m', 'one', cwd=up)
    _git('push', '-q', str(remote), 'main', cwd=up)
    co = tmp_path / 'checkout'
    _git('clone', '-q', str(remote), str(co), cwd=tmp_path)
    for k, v in (('user.name', 't'), ('user.email', 't@example.com')):
        _git('config', k, v, cwd=co)
    _git('switch', '-q', '-c', 'claude/feature', cwd=co)
    (up / 'f.txt').write_text('2', encoding='utf-8')
    _git('commit', '-q', '-am', 'two', cwd=up)
    _git('push', '-q', str(remote), 'main', cwd=up)
    return co


def _pull_main(co):
    script = 'set -uo pipefail\n' + _fn('pull_main') + 'pull_main; echo "rc=$?"\n'
    r = subprocess.run(['bash', '-c', script], cwd=co, capture_output=True, text=True,
                       timeout=60)
    branch = subprocess.run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=co,
                            capture_output=True, text=True).stdout.strip()
    return r.stdout + r.stderr, branch, (co / 'f.txt').read_text(encoding='utf-8')


def test_pull_returns_a_merged_clean_branch_to_main(tmp_path):
    co = _main_remote(tmp_path)
    out, branch, f = _pull_main(co)
    assert 'rc=0' in out and 'switched to main' in out, out
    assert branch == 'main' and f == '2', 'switched and fast-forwarded'


def test_pull_leaves_a_branch_with_unmerged_commits(tmp_path):
    co = _main_remote(tmp_path)
    (co / 'g.txt').write_text('wip', encoding='utf-8')
    _git('add', '-A', cwd=co)
    _git('commit', '-q', '-m', 'wip', cwd=co)
    out, branch, _ = _pull_main(co)
    assert 'rc=0' in out and 'commits not on main' in out, out
    assert branch == 'claude/feature'


def test_pull_leaves_a_branch_with_uncommitted_edits(tmp_path):
    co = _main_remote(tmp_path)
    (co / 'f.txt').write_text('edited', encoding='utf-8')
    out, branch, f = _pull_main(co)
    assert 'rc=0' in out and 'uncommitted changes' in out, out
    assert branch == 'claude/feature' and f == 'edited'


def test_pull_fast_forwards_main(tmp_path):
    co = _main_remote(tmp_path)
    _git('switch', '-q', 'main', cwd=co)
    out, branch, f = _pull_main(co)
    assert 'rc=0' in out and 'switched' not in out, out
    assert branch == 'main' and f == '2'


def test_plan_starts_the_side_models_before_the_analysis(tmp_path):
    steps = _dry_run(tmp_path)
    assert steps.index('pull') < steps.index('sidemodels') < steps.index('analyze')


def _sidemodels(tmp_path, bonds_body, ccy_body, wait_sec=60, rundate=None, crypto_body='exit 0'):
    """Run sidemodels_start then sidemodels_join with fake interpreters."""
    repo = tmp_path / 'repo'
    for d in ('bonds', 'currencies'):
        (repo / d).mkdir(parents=True)
    fakes = {}
    for name, body in (('bonds', bonds_body), ('ccy', ccy_body), ('vpy', crypto_body)):
        f = tmp_path / f'{name}_py'
        f.write_text(f'#!/bin/bash\n[ "$1" = -m ] && exit 1\necho "$PWD $*" >> {tmp_path}/calls\n{body}\n',
                     encoding='utf-8')
        f.chmod(0o755)
        fakes[name] = f
    src = _src()
    block = re.search(r'^SIDE_PIDS=\(\)\n.*?^sidemodels_join\(\) \{\n.*?^\}\n', src, re.S | re.M).group(0)
    script = ('set -uo pipefail\n'
              f'BONDS_PY={fakes["bonds"]}; CCY_PY={fakes["ccy"]}; VPY={fakes["vpy"]}; SIDE_WAIT_SEC={wait_sec}\n'
              f'RUNDATE={rundate or "$(TZ=America/New_York date +%F)"}; LOGDIR={tmp_path}\n'
              f'DRY_RUN=0; BLOCKED=0; SOFT_FAIL=0; STEPLOG={tmp_path}/steps; NOTES={tmp_path}/notes\n'
              ': > "$STEPLOG"; : > "$NOTES"\n'
              'note() { printf \'%s\\n\' "$*" >>"$NOTES"; }\n'
              + _fn('run') + block
              + 'sidemodels_start\nsidemodels_join\necho "SOFT_FAIL=$SOFT_FAIL"\n')
    r = subprocess.run(['bash', '-c', script], cwd=repo, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    steps = dict(line.split('\t')[:2] for line in
                 (tmp_path / 'steps').read_text(encoding='utf-8').splitlines())
    calls = (tmp_path / 'calls').read_text(encoding='utf-8') if (tmp_path / 'calls').exists() else ''
    return r.stdout, steps, calls, (tmp_path / 'notes').read_text(encoding='utf-8')


def test_side_models_run_in_their_own_folders_and_fail_soft(tmp_path):
    out, steps, calls, notes = _sidemodels(tmp_path, 'exit 0', 'exit 1')
    assert steps == {'sidemodel_bonds': '0', 'sidemodel_currencies': '1', 'sidemodel_crypto': '0',
                     'bond_checks': '0'}
    assert 'SOFT_FAIL=1' in out
    assert '/bonds scripts/analyze_bonds.py --as-of' in calls
    assert '/bonds scripts/report_html.py --run-date' in calls
    assert '/currencies scripts/analyze_currencies.py' in calls
    assert '/repo scripts/crypto_market.py --run-date' in calls     # the repo root, stock venv
    assert 'currencies model failed' in notes


def test_a_failed_crypto_build_costs_only_its_tab(tmp_path):
    out, steps, _, notes = _sidemodels(tmp_path, 'exit 0', 'exit 0', crypto_body='exit 1')
    assert steps['sidemodel_crypto'] == '1' and steps['sidemodel_currencies'] == '0'
    assert 'crypto model failed' in notes


def test_a_side_model_that_overruns_is_stopped(tmp_path):
    out, steps, _, notes = _sidemodels(tmp_path, 'sleep 30', 'exit 0', wait_sec=1)
    assert steps['sidemodel_bonds'] == '124'
    assert 'bonds: still running after 1s, stopped' in out
    assert 'bonds model failed' in notes


def test_a_past_date_leaves_the_currency_screener_alone(tmp_path):
    _, steps, calls, _ = _sidemodels(tmp_path, 'exit 0', 'exit 0', rundate='2026-09-25')
    assert steps == {'sidemodel_bonds': '0', 'bond_checks': '0'}
    assert 'analyze_currencies' not in calls and 'crypto_market' not in calls


def test_bond_n_port_alerts_reach_the_run_notes(tmp_path):
    body = ('[ "$1" = scripts/daily_checks.py ] && { echo "N-PORT ingested: 2026q2; newest published: 2026q3"; '
            'echo "ALERT N-PORT 2026q3 is published but not ingested"; echo "ALERT newest N-PORT mark is 182 days old"; }\n'
            'exit 0')
    out, steps, calls, notes = _sidemodels(tmp_path, body, 'exit 0')
    assert steps['bond_checks'] == '0'
    assert '/bonds scripts/daily_checks.py nport' in calls
    assert 'newest published: 2026q3' in out
    assert notes.splitlines() == ['bonds: N-PORT 2026q3 is published but not ingested',
                                  'bonds: newest N-PORT mark is 182 days old']
