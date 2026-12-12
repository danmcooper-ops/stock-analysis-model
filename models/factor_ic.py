"""How much of the composite's rank IC is common-factor exposure.

The scoring favours steady, low-volatility companies, and in some markets
those beat the rest whatever the valuation says. The headline IC cannot tell
that tilt from stock selection, so per snapshot this module measures, all on
the SAME rows (finite score, return and every factor):

- ``raw``: the headline Spearman IC on those rows;
- ``ex_volatility``: the partial rank correlation of score and excess return
  given realized volatility alone, the largest single overlap;
- ``factor_neutral``: the same given every factor in ``FACTORS`` (beta, size,
  volatility, 12-1 month momentum);
- ``factor_sector_neutral``: the same given the factors and the sector;
- ``neutral_minus_raw``: the paired change, ``factor_neutral - raw``.

A partial rank correlation regresses the ranks of the score and of the return
on the ranks of the controls and correlates the two residuals. ``factors``
also reports each factor's own IC and its rank correlation with the score
(the tilt itself), so a large drop can be traced to a factor.

Controls are the snapshot's own fields, so nothing looks ahead. The controls
are linear in ranks: a nonlinear exposure stays in the "neutral" number.
Fundamental factors (value, quality) are deliberately not controls, since the
composite is built from them.

Series are bootstrapped and averaged per independent period exactly as the
sector split is (``models.ic_decomposition.decompose``). Display only: nothing
here feeds a rating.
"""
import numpy as np
from scipy.stats import rankdata

from models.ic_decomposition import decompose

# (row field, label). Ranks are used, so market cap needs no log.
FACTORS = (
    ('beta_adjusted', 'Beta'),
    ('mcap', 'Size'),
    ('realized_vol', 'Volatility'),
    ('momentum_12_1', 'Momentum 12-1'),
)
FACTOR_FIELDS = tuple(k for k, _ in FACTORS)
COMPONENTS = ('raw', 'ex_volatility', 'factor_neutral', 'factor_sector_neutral',
              'neutral_minus_raw')
# A regression on a handful of rows fits noise; a real cross-section has
# hundreds even after dropping rows without a price history.
MIN_ROWS = 50


def _ranks(x):
    return rankdata(x, method='average') / len(x)


def _corr(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _partial(a, b, controls):
    """Correlation of *a* and *b* after regressing both on *controls*."""
    X = np.column_stack([np.ones(len(a)), controls])
    Y = np.column_stack([a, b])
    res = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    return _corr(res[:, 0], res[:, 1])


def snapshot_factor_ic(sectors, scores, rets, factors):
    """Every component for one snapshot, from aligned per-row lists.

    ``factors`` maps each of ``FACTOR_FIELDS`` to its values; None or a
    non-finite value drops the row from every component alike. Returns None
    under ``MIN_ROWS`` complete rows or when the score or return is constant.
    """
    s = np.asarray(scores, dtype=float)
    r = np.asarray(rets, dtype=float)
    F = np.column_stack([np.asarray(factors[k], dtype=float) for k in FACTOR_FIELDS])
    ok = np.isfinite(s) & np.isfinite(r) & np.isfinite(F).all(axis=1)
    if ok.sum() < MIN_ROWS:
        return None
    sr, rr = _ranks(s[ok]), _ranks(r[ok])
    raw = _corr(sr, rr)
    if raw is None:
        return None
    K = np.column_stack([_ranks(F[ok, j]) for j in range(F.shape[1])])
    sec = np.array([x or '' for x in sectors], dtype=object)[ok]
    dummies = [(sec == g).astype(float) for g in sorted(set(sec.tolist()))[1:]]
    vol = FACTOR_FIELDS.index('realized_vol')
    out = {
        'raw': raw,
        'ex_volatility': _partial(sr, rr, K[:, [vol]]),
        'factor_neutral': _partial(sr, rr, K),
        'factor_sector_neutral': _partial(sr, rr, np.column_stack([K, *dummies])),
        'n_rows': int(ok.sum()),
        'n_scored': int((np.isfinite(s) & np.isfinite(r)).sum()),
        'factors': {k: {'ic': _corr(K[:, j], rr), 'score_corr': _corr(K[:, j], sr)}
                    for j, k in enumerate(FACTOR_FIELDS)},
    }
    out['neutral_minus_raw'] = (None if out['factor_neutral'] is None
                                else out['factor_neutral'] - raw)
    return out


def summarize(snapshots, horizon_days):
    """Bootstrap and per-period summary for one horizon.

    ``snapshots`` is ``[(run_date, snapshot_factor_ic result or None), ...]``.
    Returns ``{'components', 'by_period', 'factors': {field: mean ic and
    score_corr}, 'row_share'}`` (``row_share``: complete rows over scored
    rows), or None when no snapshot qualifies.
    """
    kept = [(d, c) for d, c in snapshots if c]
    res = decompose(kept, horizon_days, components=COMPONENTS)
    if not res:
        return None

    def mean(field, key):
        vals = [c['factors'][field][key] for _, c in kept
                if c['factors'][field][key] is not None]
        return float(np.mean(vals)) if vals else None

    return {
        'components': res['components'],
        'by_period': res['by_period'],
        'factors': {k: {'ic': mean(k, 'ic'), 'score_corr': mean(k, 'score_corr')}
                    for k in FACTOR_FIELDS},
        'row_share': (sum(c['n_rows'] for _, c in kept)
                      / sum(c['n_scored'] for _, c in kept)),
    }
