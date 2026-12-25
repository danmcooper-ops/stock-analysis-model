"""Recent 8-K / 6-K text from SEC EDGAR for the Filings Reader (no model)."""
import json
import logging
import re
import threading
import urllib.request
from datetime import date

from data.sec_legal_client import _SSL_CTX, SECLegalClient
from data.throttle import SEC_MIN_INTERVAL, Throttle

logger = logging.getLogger(__name__)

FORMS = ('8-K', '6-K')
MAX_AGE_DAYS = 30
MAX_FILINGS = 2
MAX_FILING_CHARS = 16_000
_ARCHIVE = 'https://www.sec.gov/Archives/edgar/data'
# Press releases are exhibit 99.x; companies name the file many ways.
_EXHIBIT_99 = re.compile(r'(ex|exhibit|dex)[-_.]?(no)?[-_.]?99', re.I)


def html_text(markup):
    """Visible text of an HTML filing, one space between blocks."""
    from lxml import html
    try:
        root = html.fromstring(markup)
    except (ValueError, html.etree.ParserError):
        return ''
    for el in root.xpath('//script|//style|//*[contains(translate(@style," ",""),"display:none")]'):
        el.drop_tree()
    return ' '.join(' '.join(root.itertext()).split())


class FilingsClient:
    def __init__(self, email=None):
        self._throttle = Throttle(SEC_MIN_INTERVAL)
        self._legal = SECLegalClient(**({'email': email} if email else {}), throttle=self._throttle)
        self._lock = threading.Lock()

    def _get(self, url):
        self._throttle()
        req = urllib.request.Request(url, headers={'User-Agent': self._legal._ua})
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=20) as resp:
            return resp.read()

    def recent(self, ticker, run_date):
        """Up to MAX_FILINGS filings as {url, date, form, text}. Never raises."""
        try:
            with self._lock:           # the ticker map is loaded once
                cik = self._legal.get_cik(ticker)
            if not cik:
                return []
            subs = json.loads(self._get(f'https://data.sec.gov/submissions/CIK{cik}.json'))
            picked = self.pick(subs, run_date)
        except Exception as e:
            logger.warning('sentiment: SEC filings failed for %s: %s', ticker, e)
            return []
        out = []
        for f in picked:
            try:
                out.append(self._load(cik, f))
            except Exception as e:
                logger.warning('sentiment: %s filing of %s failed: %s', ticker, f['date'], e)
        return [f for f in out if f]

    @staticmethod
    def pick(subs, run_date):
        r = subs['filings']['recent']
        end = date.fromisoformat(run_date)
        out = []
        for form, day, acc, doc in zip(r['form'], r['filingDate'], r['accessionNumber'],
                                       r['primaryDocument'], strict=True):
            if form in FORMS and doc and 0 <= (end - date.fromisoformat(day)).days <= MAX_AGE_DAYS:
                out.append({'form': form, 'date': day, 'acc': acc.replace('-', ''), 'doc': doc})
        return out[:MAX_FILINGS]

    def _load(self, cik, f):
        """The press-release exhibit when there is one, else the filing itself."""
        base = f"{_ARCHIVE}/{int(cik)}/{f['acc']}"
        items = json.loads(self._get(f'{base}/index.json'))['directory']['item']
        exhibit = next((x['name'] for x in items if _EXHIBIT_99.search(x['name'])
                        and x['name'].lower().endswith(('.htm', '.html'))), None)
        url = f"{base}/{exhibit or f['doc']}"
        text = html_text(self._get(url))[:MAX_FILING_CHARS]
        return {'url': url, 'date': f['date'], 'form': f['form'], 'text': text} if text else None
