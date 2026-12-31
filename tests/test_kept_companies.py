"""No company is ever dropped (data/kept_companies.py): the last known figures
stay, one that still trades is analysed again, and a kept one counts in nothing."""
import io
import json
import re
import shutil
import subprocess
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from data import kept_companies as kc
from scripts import analyze_stock as A
from scripts import kept_companies as cli
from scripts import report_html

ROOT = Path(__file__).resolve().parents[1]
RUN = date(2026, 12, 29)
DAY = RUN.isoformat()


def _row(tk, name=None, **kw):
    return {'ticker': tk, 'company_name': name or f'{tk} Industries', 'sector': 'Energy',
            'price': 10.0, 'mcap': 1e9, '_composite_score': 40.0, **kw}


def _reg(*nights, issuers=None):
    reg = kc.empty()
    for day, rows in nights:
        kc.record(reg, rows, day, issuers)
    return reg


def _px(folder, tk, bars_ago=0):
    folder.mkdir(exist_ok=True)
    days = pd.bdate_range(end=RUN, periods=120)
    days = days[:len(days) - bars_ago]
    pd.DataFrame({'Close': 10.0, 'Volume': 1e6}, index=days.rename('Date')).to_parquet(folder / f'{tk}.parquet')


# --- the registry ----------------------------------------------------------

def test_a_lost_company_keeps_its_last_figures():
    reg = _reg(('2026-12-01', [_row('AES', price=11.0), _row('KO')]),
               ('2026-12-02', [_row('AES', price=12.0), _row('KO')]), (DAY, [_row('KO')]))
    gone = kc.missing(reg, [_row('KO')], DAY)
    assert list(gone) == ['AES'] and gone['AES']['price'] == 12.0
    assert gone['AES']['seen'] == '2026-12-02'


def test_recording_order_does_not_matter_and_a_blank_name_is_not_kept():
    a = _reg(('2026-12-02', [_row('AES', price=12.0)]), ('2026-12-01', [_row('AES', price=11.0)]))
    assert a['companies']['AES']['price'] == 12.0
    kc.record(a, [{'ticker': 'AES', 'price': float('nan')}], '2026-12-03')
    e = a['companies']['AES']
    assert e['company_name'] == 'AES Industries' and 'price' not in e


def test_another_line_or_a_new_ticker_is_not_a_lost_company():
    issuers = {'BCHMF': {'cik': '7', 'exchange': 'OTC'}, 'BCHMY': {'cik': '7', 'exchange': 'OTC'},
               'WELPP': {'cik': '9', 'exchange': 'OTC'}}
    reg = _reg(('2026-12-01', [_row('BCHMF', 'Bachem Holding AG'), _row('GOOG', 'Alphabet Inc.'),
                               _row('BK', 'The Bank of New York Mellon Corporation'),
                               _row('WELPP', 'Wisconsin Electric Power Co.'), _row('EA', 'Electronic Arts Inc.')]),
               (DAY, [_row('BCHMY', 'BACHEM HLDG ADR')]), issuers=issuers)
    live = [_row('BCHMY', 'BACHEM HLDG ADR'), _row('GOOGL', 'Alphabet Class A', listing_aliases=['GOOG']),
            _row('BNY', 'Bank of New York Mellon Corp')]
    assert list(kc.missing(reg, live, DAY)) == ['EA']


def test_the_cik_outlives_secs_ticker_list():
    reg = _reg(('2026-12-01', [_row('OLD', 'Old Name')]), issuers={'OLD': {'cik': '5'}})
    kc.record(reg, [_row('NEWCO', 'Something Else')], DAY, {'NEWCO': {'cik': '5'}})
    assert kc.missing(reg, [_row('NEWCO', 'Something Else')], DAY) == {}


def test_two_lost_lines_of_one_company_are_listed_once():
    reg = _reg(('2026-12-01', [_row('CRRFY', 'Carrefour S.A.', mcap=2e9), _row('CRERF', 'Carrefour SA')]))
    assert list(kc.missing(reg, [], DAY)) == ['CRRFY']


def test_an_older_report_does_not_list_later_companies():
    reg = _reg(('2026-12-20', [_row('LATER')]))
    assert kc.missing(reg, [], '2026-12-01') == {}


def test_load_refuses_a_file_it_cannot_use(tmp_path):
    p = tmp_path / kc.FILENAME
    assert kc.load(p) is None
    p.write_text('{"version": 99, "companies": {}}', encoding='utf-8')
    assert kc.load(p) is None
    kc.save(_reg((DAY, [_row('KO')])), p)
    assert list(kc.load(p)['companies']) == ['KO']


# --- back into the run -----------------------------------------------------

def _prior(tmp_path):
    kc.save(_reg(('2026-12-01', [_row('TMO'), _row('AES'), _row('NOFILE'), _row('KO')])),
            tmp_path / kc.FILENAME)
    return str(tmp_path / 'results_2026-12-28.json'), [_row('KO')]


def test_only_a_company_that_still_trades_re_enters(tmp_path):
    path, rows = _prior(tmp_path)
    px = tmp_path / 'prices'
    for tk, lag in (('SPY', 0), ('TMO', 0), ('AES', 40)):
        _px(px, tk, lag)
    with redirect_stdout(io.StringIO()):
        assert A._reentry_carry_forwards(path, rows, str(px), RUN) == {'TMO'}


def test_nobody_re_enters_when_trading_cannot_be_judged(tmp_path):
    path, rows = _prior(tmp_path)
    px = tmp_path / 'prices'
    px.mkdir()
    for tk in ('TMO', 'AES'):
        (px / f'{tk}.parquet').write_bytes(b'not a price file')
    assert A._reentry_carry_forwards(path, rows, str(px), RUN) == set()
    assert A._reentry_carry_forwards(path, rows, None, RUN) == set()
    assert A._reentry_carry_forwards(str(tmp_path / 'none' / 'x.json'), rows, str(px), RUN) == set()


def test_thermo_fisher_is_no_longer_skipped():
    text = (ROOT / 'data' / 'skip_tickers.txt').read_text(encoding='utf-8')
    assert not [ln for ln in text.splitlines() if ln.split('#')[0].strip()]


# --- the marked list -------------------------------------------------------

def test_status_and_date_come_from_the_evidence():
    reg = _reg(('2026-12-01', [_row('AES'), _row('EA')]))
    out = kc.kept_rows(reg, [], DAY, {'AES': ('2026-11-20', 25)}, [_row('YKCLY')])
    got = {r['ticker']: (r['status'], r['since']) for r in out}
    assert got == {'AES': ('stopped', '2026-11-20'), 'EA': ('no_data', '2026-12-01'),
                   'YKCLY': ('no_data', DAY)}
    assert [r['since'] for r in out] == sorted((r['since'] for r in out), reverse=True)


def _render(tmp_path):
    px = tmp_path / 'prices'
    for tk, lag in (('SPY', 0), ('KO', 0), ('AES', 30), ('DEAD', 30)):
        _px(px, tk, lag)
    kc.save(_reg(('2026-12-01', [_row('AES', price=14.98), _row('EA'), _row('KO')])), tmp_path / kc.FILENAME)
    out = tmp_path / 'r.html'
    with redirect_stdout(io.StringIO()):
        report_html.build_html([_row('KO', wacc=0.08), _row('DEAD', wacc=0.08)], str(out), prices_dir=str(px),
                               run_date=RUN)
    return out.read_text(encoding='utf-8')


def test_the_report_and_app_list_them_apart_from_the_live_rows(tmp_path):
    html = _render(tmp_path)
    kept = json.loads(re.search(r'^var KEPT=(.*);$', html, re.M).group(1))
    assert {(r['ticker'], r['status']) for r in kept} == {
        ('AES', 'stopped'), ('DEAD', 'stopped'), ('EA', 'no_data')}
    packed = re.search(r'^var DATA=_unpackRows\((.*)\);$', html, re.M).group(1)
    live = [r['ticker'] for r in report_html.unpack_rows(json.loads(packed))]
    assert live == ['KO']
    app = json.loads((tmp_path / 'app' / 'kept.json').read_text(encoding='utf-8'))
    assert app['date'] == DAY and {c['ticker'] for c in app['companies']} == {'AES', 'DEAD', 'EA'}
    assert 'AES' not in (tmp_path / 'app' / 'latest.json').read_text(encoding='utf-8')
    assert json.loads((tmp_path / 'app' / 'manifest.json').read_text(encoding='utf-8'))['tickers'] == ['KO']


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_the_section_draws_every_company_and_no_rating(tmp_path):
    src = (ROOT / 'templates' / 'report.html').read_text(encoding='utf-8')
    fn = re.search(r'^function _keptHtml\(.*?^\}', src, re.S | re.M).group(0)
    lines = [re.search(rf'^function {n}\(.*$', src, re.M).group(0) for n in ('_num', 'fn', 'fds')]
    kept = kc.kept_rows(_reg(('2026-12-01', [_row('AES', rating='BUY'), _row('EA', 'A <b> Co', price=None)])),
                        [], DAY, {'AES': ('2026-11-20', 25)})
    js = ('var _keptOpen=false,_keptHit="EA",KEPT=' + json.dumps(kept) + ';\n'
          'function esc(s){return String(s).replace(/</g,"&lt;");}\n' + '\n'.join(lines) + '\n' + fn
          + '\nvar a=_keptHtml();KEPT=[];console.log(JSON.stringify([a,_keptHtml()]));')
    p = tmp_path / 't.js'
    p.write_text(js, encoding='utf-8')
    r = subprocess.run(['node', str(p)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    html, none = json.loads(r.stdout)
    assert none == ''
    assert '2 companies' in html and '1 stopped trading, 1 without current data' in html
    assert 'A &lt;b> Co' in html and 'N/A' in html and 'BUY' not in html
    assert html.count('data-kept=') == 2 and html.count('outline:2px') == 1


# --- the script and the nightly run ----------------------------------------

def _snap(folder, day, rows):
    folder.mkdir(exist_ok=True)
    p = folder / f'results_{day}.json'
    p.write_text(json.dumps({'date': day, 'results': rows}), encoding='utf-8')
    return p


def test_update_builds_the_file_then_notes_each_night(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, '_issuer_map', lambda: {})
    out, arch = tmp_path / 'output', tmp_path / 'archive'
    _snap(arch, '2026-05-01', [_row('AVB'), _row('KO')])
    first = _snap(out, '2026-12-28', [_row('KO'), _row('OGN')])
    with redirect_stdout(io.StringIO()):
        cli.main(['update', str(first), '--archive-dir', str(arch)])
        second = _snap(out, DAY, [_row('KO')])
        cli.main(['update', str(second), '--archive-dir', str(arch)])
        cli.main(['update', str(second), '--archive-dir', str(arch)])      # a re-run changes nothing
    reg = kc.load(kc.registry_path(str(out)))
    assert {t: e['seen'] for t, e in kc.missing(reg, [_row('KO')], DAY).items()} == {
        'AVB': '2026-05-01', 'OGN': '2026-12-28'}
    px = tmp_path / 'prices'
    _px(px, 'OGN')
    assert cli.without_prices(str(out), str(px)) == ['AVB']
    assert cli.without_prices(str(tmp_path / 'nothing'), str(px)) == []


def test_the_nightly_run_updates_the_file_before_the_render():
    sh = (ROOT / 'scripts' / 'run_daily.sh').read_text(encoding='utf-8')
    assert sh.index('run kept_companies ') < sh.index('run render ')
    assert sh.index('run prices_kept ') < sh.index('run analyze ')
