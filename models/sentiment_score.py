"""Turn labelled news events into one number per stock. Pure, no I/O.

    score = sum(w * direction / 2) / (sum(w) + SHRINK)

over distinct events, where ``w`` is materiality weight times recency decay.
SHRINK pulls a thin record toward 0, so one minor item cannot read as strongly
as a run of meaningful ones. The range is the open interval (-1, 1).

The weights are judgement, fixed before any return was looked at. They are not
fitted, and must not be tuned on the months used to test the signal.
"""
from datetime import date

from data.sentiment_engine.schemas import EVENT_KINDS

WINDOW_DAYS = 30
HALF_LIFE_DAYS = 7.0
MATERIALITY_WEIGHT = {0: 0.0, 1: 1.0, 2: 2.0, 3: 4.0}
SHRINK = 2.0
# Same kind and same sign within this many days of the group's first story is
# taken as one event reported again.
SAME_EVENT_DAYS = 3


def is_scored(label):
    return (label['about'] == 'company' and label['kind'] in EVENT_KINDS
            and MATERIALITY_WEIGHT[label['materiality']] > 0)


def _sign(x):
    return (x > 0) - (x < 0)


def distinct_events(labels):
    """Merge repeat coverage; each group keeps its most material story."""
    groups = []
    open_group = {}
    for lab in sorted((x for x in labels if is_scored(x)), key=lambda x: x['date']):
        k = (lab['kind'], _sign(lab['direction']))
        d = date.fromisoformat(lab['date'])
        g = open_group.get(k)
        if g is None or (d - g['start']).days > SAME_EVENT_DAYS:
            g = {'start': d, 'best': lab, 'stories': 0}
            open_group[k] = g
            groups.append(g)
        g['stories'] += 1
        best = g['best']
        if ((lab['materiality'], abs(lab['direction']))
                > (best['materiality'], abs(best['direction']))):
            g['best'] = lab
    return [{**g['best'], 'stories': g['stories']} for g in groups]


def score_labels(labels, as_of, merge=True):
    """``{'score', 'events', 'lead'}`` as of an ISO date.

    ``lead`` is the event that moves the score most in the direction it ends
    up (None when every event is neutral): the story to show beside it.
    ``merge=False`` takes the labels as already distinct events.

    ``score`` is None when nothing scoreable happened: no news is an absent
    reading, not a neutral one.
    """
    end = date.fromisoformat(as_of)
    distinct = distinct_events(labels) if merge else [x for x in labels if is_scored(x)]
    events = [e for e in distinct
              if 0 <= (end - date.fromisoformat(e['date'])).days < WINDOW_DAYS]
    if not events:
        return {'score': None, 'events': 0, 'lead': None}
    num = den = 0.0
    pushes = []
    for e in events:
        age = (end - date.fromisoformat(e['date'])).days
        w = MATERIALITY_WEIGHT[e['materiality']] * 0.5 ** (age / HALF_LIFE_DAYS)
        push = w * e['direction'] / 2
        pushes.append((push, e))
        num += push
        den += w
    toward = [(abs(p), e['date'], e) for p, e in pushes if p * num > 0]
    lead = max(toward, key=lambda t: t[:2])[2] if toward else None
    return {'score': round(num / (den + SHRINK), 4), 'events': len(events), 'lead': lead}
