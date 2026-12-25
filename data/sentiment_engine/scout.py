"""Agent 2, the Scout: picks which stocks get web research. Code, no model."""
from models.sentiment_score import is_scored

# Share of the night's places each reason may take before the leftovers fill up.
SHARES = (('portfolio', 0.4), ('conflict', 0.3), ('swing', 0.3))


def pick_stocks(rows, labels_by_ticker, run_date, limit, portfolio=(), last_researched=None):
    """``[(ticker, reason)]``, at most *limit*.

    A stock qualifies only with scoreable news first seen since it was last
    researched (or, never researched, on this run date): old news already
    read is not worth paying for twice.

    - portfolio: held stocks, most material new news first
    - conflict: meaningful good and bad news at once
    - swing: largest weekly change, else the strongest reading
    """
    last = last_researched or {}
    held = set(portfolio)
    lists = {'portfolio': [], 'conflict': [], 'swing': []}
    for r in rows:
        t = r['ticker']
        events = [x for x in labels_by_ticker.get(t, ()) if is_scored(x)]
        since = last.get(t)
        new = [x for x in events
               if (x['first_seen'] > since if since else x['first_seen'] == run_date)]
        if r.get('sent_score') is None or not new:
            continue
        weight = max(x['materiality'] for x in new)
        if t in held:
            lists['portfolio'].append(((-weight, -abs(r['sent_score']), t), t))
        good = max((x['materiality'] for x in events if x['direction'] > 0), default=0)
        bad = max((x['materiality'] for x in events if x['direction'] < 0), default=0)
        if min(good, bad) >= 2:
            lists['conflict'].append(((-min(good, bad), -max(good, bad), t), t))
        change = r.get('sent_change_7d')
        size = abs(change if change is not None else r['sent_score'])
        lists['swing'].append(((-size, t), t))

    picked = {}
    ranked = {k: [t for _, t in sorted(v)] for k, v in lists.items()}
    for reason, share in SHARES:
        places = round(limit * share)
        for t in ranked[reason]:
            if places <= 0 or len(picked) >= limit:
                break
            if t not in picked:
                picked[t] = reason
                places -= 1
    for reason, _ in SHARES:
        for t in ranked[reason]:
            if len(picked) >= limit:
                break
            picked.setdefault(t, reason)
    return list(picked.items())
