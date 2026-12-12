"""The term-structure fit ignores marks ingested only for the price history."""

import argparse

import pytest

from scripts.fit_term_structure import (FIRST_QUARTER, _quarter,
                                        collect_spreads, quarters_to_fit)


def _cache(tmp_path, *quarters):
    for q in quarters:
        (tmp_path / f'{q}_marks.parquet').write_bytes(b'')
    (tmp_path / '2026q3_nport.zip').write_bytes(b'')
    return str(tmp_path)


def test_older_quarters_are_left_out_and_newer_ones_join(tmp_path):
    cache = _cache(tmp_path, '2026q4', '2019q4', '2025q2', '2025q3', '2026q3')
    assert FIRST_QUARTER == '2025q3'
    assert quarters_to_fit(cache) == ['2025q3', '2026q3', '2026q4']
    assert quarters_to_fit(cache, since='2025q2')[0] == '2025q2'


def test_missing_cache_is_empty(tmp_path):
    assert quarters_to_fit(str(tmp_path / 'absent')) == []


def test_fit_reads_only_the_window(tmp_path, monkeypatch):
    """Only older quarters cached: refuse, rather than fit on them."""
    import scripts.fit_term_structure as fts
    cache = _cache(tmp_path, '2019q4', '2025q2')

    class Client:
        cache_dir = cache
    monkeypatch.setattr(fts, 'NPORTClient', Client)
    with pytest.raises(SystemExit, match='no marks from 2025q3'):
        collect_spreads()


def test_since_must_look_like_a_quarter():
    assert _quarter('2020q1') == '2020q1'
    for bad in ('2025', '2025-07', '2025q5', 'q3'):
        with pytest.raises(argparse.ArgumentTypeError):
            _quarter(bad)
