"""SQLite store of headline labels, nightly scores and spend.

A headline is read by the model once per ticker. ``first_seen`` is the run
date that brought it in, so a score can be rebuilt as of any past night from
only what was known then. ``version`` is the prompt version: bumping it makes
every old label a miss without deleting it.
"""
import hashlib
import json
import os
import sqlite3
from datetime import date, timedelta

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'cache', 'sentiment', 'sentiment.sqlite')

_DDL = """
CREATE TABLE IF NOT EXISTS labels (
    ticker TEXT NOT NULL, key TEXT NOT NULL, version TEXT NOT NULL,
    date TEXT NOT NULL, first_seen TEXT NOT NULL, about TEXT NOT NULL,
    kind TEXT NOT NULL, direction INTEGER NOT NULL, materiality INTEGER NOT NULL,
    title TEXT, link TEXT,
    PRIMARY KEY (ticker, key, version));
CREATE TABLE IF NOT EXISTS scores (
    run_date TEXT NOT NULL, ticker TEXT NOT NULL, version TEXT NOT NULL,
    score REAL NOT NULL, PRIMARY KEY (run_date, ticker, version));
CREATE TABLE IF NOT EXISTS spend (
    run_date TEXT PRIMARY KEY, usd REAL NOT NULL, calls INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS research (
    run_date TEXT NOT NULL, ticker TEXT NOT NULL, result TEXT NOT NULL,
    PRIMARY KEY (run_date, ticker));
"""


def headline_key(headline):
    """Stable id for a headline: its link, else its title and date."""
    ident = headline.get('link') or f"{headline.get('title')}|{headline.get('date')}"
    return hashlib.sha256(ident.encode('utf-8')).hexdigest()[:24]


def _shift(iso, days):
    return (date.fromisoformat(iso) + timedelta(days=days)).isoformat()


class SentimentStore:
    def __init__(self, path=DEFAULT_PATH):
        if path != ':memory:':
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_DDL)

    def close(self):
        self._db.close()

    def known_keys(self, ticker, version):
        return {r['key'] for r in self._db.execute(
            'SELECT key FROM labels WHERE ticker = ? AND version = ?', (ticker, version))}

    def add_labels(self, ticker, version, run_date, rows):
        """``rows``: dicts with key, date, about, kind, direction, materiality,
        and the title and link shown beside a reading."""
        with self._db:
            self._db.executemany(
                'INSERT OR IGNORE INTO labels VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                [(ticker, r['key'], version, r['date'], run_date, r['about'],
                  r['kind'], r['direction'], r['materiality'], r.get('title'), r.get('link'))
                 for r in rows])

    def labels_as_of(self, ticker, version, run_date, window_days):
        """Labels known by *run_date*, for headlines dated in the window."""
        return [dict(r) for r in self._db.execute(
            'SELECT * FROM labels WHERE ticker = ? AND version = ? '
            'AND first_seen <= ? AND date <= ? AND date > ? ORDER BY date, key',
            (ticker, version, run_date, run_date, _shift(run_date, -window_days)))]

    def read_on(self, run_date, version):
        """Headlines first labelled on this run date, over all its attempts."""
        return self._db.execute('SELECT COUNT(*) FROM labels WHERE first_seen = ? AND version = ?',
                                (run_date, version)).fetchone()[0]

    def save_scores(self, run_date, version, scores):
        with self._db:
            self._db.execute('DELETE FROM scores WHERE run_date = ? AND version = ?',
                             (run_date, version))
            self._db.executemany('INSERT INTO scores VALUES (?,?,?,?)',
                                 [(run_date, t, version, s) for t, s in scores.items()])

    def week_ago_scores(self, run_date, version):
        """``(date, {ticker: score})`` for the night nearest 7 days back.

        Only nights 5 to 10 days back count, so a gap in the runs leaves the
        change empty instead of measuring it over some other span.
        """
        nights = [r['run_date'] for r in self._db.execute(
            'SELECT DISTINCT run_date FROM scores WHERE version = ? '
            'AND run_date BETWEEN ? AND ?',
            (version, _shift(run_date, -10), _shift(run_date, -5)))]
        if not nights:
            return None, {}
        target = date.fromisoformat(_shift(run_date, -7))
        night = min(nights, key=lambda d: (abs((date.fromisoformat(d) - target).days), d))
        return night, {r['ticker']: r['score'] for r in self._db.execute(
            'SELECT ticker, score FROM scores WHERE run_date = ? AND version = ?',
            (night, version))}

    def save_research(self, run_date, ticker, result):
        with self._db:
            self._db.execute('INSERT OR REPLACE INTO research VALUES (?,?,?)',
                             (run_date, ticker, json.dumps(result)))

    def research_on(self, run_date):
        """``{ticker: result}`` already bought for this run date."""
        return {r['ticker']: json.loads(r['result']) for r in self._db.execute(
            'SELECT ticker, result FROM research WHERE run_date = ?', (run_date,))}

    def recent_research(self, run_date, days):
        """``{ticker: result}``: each stock's latest research from the *days*
        before this run date (the run date itself left out)."""
        return {r['ticker']: json.loads(r['result']) for r in self._db.execute(
            'SELECT ticker, result FROM research WHERE run_date >= ? AND run_date < ? '
            'ORDER BY run_date', (_shift(run_date, -days), run_date))}

    def last_researched(self, run_date):
        """``{ticker: latest earlier run date it was researched}``."""
        return {r['ticker']: r['d'] for r in self._db.execute(
            'SELECT ticker, MAX(run_date) AS d FROM research WHERE run_date < ? GROUP BY ticker',
            (run_date,))}

    def spent(self, run_date):
        r = self._db.execute('SELECT usd FROM spend WHERE run_date = ?', (run_date,)).fetchone()
        return r['usd'] if r else 0.0

    def add_spend(self, run_date, usd):
        with self._db:
            self._db.execute(
                'INSERT INTO spend VALUES (?,?,1) ON CONFLICT(run_date) DO UPDATE '
                'SET usd = usd + excluded.usd, calls = calls + 1', (run_date, usd))
