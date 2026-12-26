"""Checks on what a reader claims a page says. Pure text, no I/O."""
import re
from datetime import date
from urllib.parse import urlsplit

from data.sentiment_engine.schemas import NOISE_KINDS, valid_event

MIN_QUOTE_CHARS = 20
MAX_SUMMARY_CHARS = 240
# Wider than the scoring window on purpose: the Judge needs last quarter's
# results to see that this week's article only repeats them.
MAX_CANDIDATE_AGE_DAYS = 100

# The model's text goes into the report and email, which carry no
# recommendation wording and relay no analyst ratings.
_ADVICE = re.compile(
    r"\b(buy|sell|hold)\s+(rating|recommendation|the (stock|shares))\b|\bprice target|"
    r"\b(under|over)valued\b|\binvestors should\b|\b(strong|good) (buy|sell)\b", re.I)


def normalize(text):
    """Case, spacing, quote marks and markdown removed, so that only a change
    of words makes a quote differ from its page."""
    text = re.sub(r'\]\([^)\s]*\)', ' ', text)          # markdown link targets
    text = text.replace('\u2019', "'").replace('\u2018', "'")
    text = re.sub(r'[\u201c\u201d"*_`#>\[\]|]', ' ', text)
    text = re.sub(r'[\u2010-\u2015]', '-', text)
    return re.sub(r'\s+', ' ', text).strip().lower()


def source_of(quote, pages):
    """URL of the page that contains *quote* word for word, else None."""
    q = normalize(quote).strip(" .,;:'")
    if len(q) < MIN_QUOTE_CHARS:
        return None
    return next((url for url, text in pages.items() if q in normalize(text)), None)


def domain(url):
    host = (urlsplit(url).hostname or '').lower()
    return host.removeprefix('www.')


def clean_text(text):
    """Trimmed display text, or '' when it reads as advice."""
    text = ' '.join(str(text or '').split())
    return '' if _ADVICE.search(text) else text[:MAX_SUMMARY_CHARS]


def event_date(value, fallback, run_date):
    """The claimed date when it is a real one not after the run, else *fallback*."""
    try:
        d = date.fromisoformat(str(value)[:10])
    except ValueError:
        return fallback
    return fallback if d > date.fromisoformat(run_date) else d.isoformat()


def verified_events(reply, pages, run_date, dates=None):
    """``(events, rejected count)``: a reader's events that survive the checks.

    Kept: in vocabulary, about the business, recent, and quoting a page this
    very request returned. The URL is where the quote was found, never one the
    model wrote. *dates* gives each URL's known publication date, used when
    the reader gives none; with neither, the event is left out.
    """
    out, rejected = [], 0
    events = reply.get('events') if isinstance(reply, dict) else None
    for e in events if isinstance(events, list) else []:
        if not valid_event(e):
            rejected += 1
            continue
        if e['kind'] in NOISE_KINDS or not e['materiality']:
            continue
        url = source_of(str(e.get('quote') or ''), pages)
        summary = clean_text(e.get('summary'))
        if url is None or not summary:
            rejected += 1
            continue
        day = event_date(e.get('date'), (dates or {}).get(url), run_date)
        if day is None:            # undated is not the same as today
            rejected += 1
            continue
        if (date.fromisoformat(run_date) - date.fromisoformat(day)).days > MAX_CANDIDATE_AGE_DAYS:
            continue
        out.append({'about': 'company', 'kind': e['kind'], 'direction': e['direction'],
                    'materiality': e['materiality'], 'date': day, 'summary': summary,
                    'quote': ' '.join(e['quote'].split())[:300], 'url': url})
    return out, rejected
