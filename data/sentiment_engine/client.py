"""Claude calls for the sentiment agents: structured output, spend cap, stop.

One :class:`AgentClient` is shared by every agent in a run, so the dollar cap
and the give-up rule cover the whole run rather than each agent.
"""
import json
import logging
import os

logger = logging.getLogger(__name__)

# $ per million tokens (input, output), checked 2026-12-25. Haiku 5.5 charges
# five times as much for a prompt over 100K tokens.
PRICES = {
    'claude-haiku-5-5': (0.10, 0.50),
    'claude-sonnet-5-6': (2.00, 10.00),
}
HAIKU_LONG_PROMPT_TOKENS = 100_000
HAIKU_LONG_PROMPT_MULT = 5.0
CACHE_READ_MULT = {'claude-haiku-5-5': 0.10, 'claude-sonnet-5-6': 0.05}
CACHE_WRITE_MULT = 1.25
WEB_SEARCH_USD = 0.01

# Failed calls in a row before the run stops trying (after the SDK's retries).
MAX_CONSECUTIVE_FAILURES = 8
# A long server-tool turn can pause; resume it at most this often.
MAX_RESUMES = 2


def fetched_pages(content):
    """``{url: text}`` for each text page web fetch returned in *content*."""
    pages = {}
    for block in content:
        if getattr(block, 'type', None) != 'web_fetch_tool_result':
            continue
        res = block.content
        source = getattr(getattr(res, 'content', None), 'source', None)
        if getattr(res, 'type', None) == 'web_fetch_result' and getattr(source, 'type', None) == 'text':
            pages[res.url] = source.data or ''
    return pages


class RunStopped(Exception):
    """The run may make no more calls. ``str(e)`` is the reason."""


def usage_cost(model, usage):
    """Dollar cost of one response's ``usage``."""
    price_in, price_out = PRICES[model]

    def n(name):
        return getattr(usage, name, None) or 0

    fresh, read, write = (n('input_tokens'), n('cache_read_input_tokens'),
                          n('cache_creation_input_tokens'))
    mult = 1.0
    if model.startswith('claude-haiku') and fresh + read + write > HAIKU_LONG_PROMPT_TOKENS:
        mult = HAIKU_LONG_PROMPT_MULT
    tokens_in = fresh + read * CACHE_READ_MULT[model] + write * CACHE_WRITE_MULT
    cost = mult * (tokens_in * price_in + n('output_tokens') * price_out) / 1e6
    searches = getattr(getattr(usage, 'server_tool_use', None), 'web_search_requests', None) or 0
    return cost + searches * WEB_SEARCH_USD


def api_key_from_env():
    # Same order as data/claude_narrative.py.
    return (os.environ.get('MACRO_ANTHROPIC_API_KEY')
            or os.environ.get('ANTHROPIC_API_KEY') or None)


class AgentClient:
    """Async structured-output calls under one spend cap.

    ``spent_before`` is what earlier attempts at the same run date cost, so a
    resumed night shares one cap. The cap is checked before each call: calls
    already in flight finish, so a run can pass it by their (small) cost.
    """

    def __init__(self, cap_usd, api_key=None, spent_before=0.0, on_cost=None,
                 sdk_client=None):
        self.cap_usd = cap_usd
        self.spent = float(spent_before)
        self.calls = 0
        self.failures = 0
        self._streak = 0
        self._on_cost = on_cost
        self.stop_reason = None
        self._sdk = sdk_client
        self._api_key = api_key or api_key_from_env()

    @property
    def available(self):
        return self._sdk is not None or bool(self._api_key)

    def _client(self):
        if self._sdk is None:
            import anthropic
            self._sdk = anthropic.AsyncAnthropic(api_key=self._api_key, timeout=90.0)
        return self._sdk

    async def aclose(self):
        close = getattr(self._sdk, 'close', None)
        if close is not None:
            await close()

    def stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason = reason
            logger.warning('sentiment: stopping, %s', reason)

    def _fail(self, what):
        self.failures += 1
        self._streak += 1
        logger.warning('sentiment: %s', what)
        if self._streak >= MAX_CONSECUTIVE_FAILURES:
            self.stop(f'{self._streak} calls failed in a row')

    async def structured(self, *, model, system, user, schema, max_tokens,
                         effort='low', label=''):
        """Parsed JSON for one request, or None when this call failed.

        Raises :class:`RunStopped` once the run may make no more calls.
        """
        reply = await self.with_pages(model=model, system=system, user=user, schema=schema,
                                      max_tokens=max_tokens, effort=effort, label=label)
        return reply and reply[0]

    async def with_pages(self, *, model, system, user, schema, max_tokens,
                         effort='low', label='', tools=()):
        """``(parsed JSON, {url: page text})`` for a request that may use web
        tools, or None when it failed. Stops as :meth:`structured` does."""
        messages, content = [{'role': 'user', 'content': user}], []
        for _ in range(MAX_RESUMES + 1):
            response = await self._create(
                label, model=model, max_tokens=max_tokens,
                system=[{'type': 'text', 'text': system,
                         'cache_control': {'type': 'ephemeral'}}],
                output_config={'effort': effort,
                               'format': {'type': 'json_schema', 'schema': schema}},
                messages=messages, **({'tools': list(tools)} if tools else {}))
            if response is None:
                return None
            content += response.content
            if response.stop_reason != 'pause_turn':
                break
            messages = [messages[0], {'role': 'assistant', 'content': list(content)}]

        if response.stop_reason != 'end_turn':
            self._fail(f'{label}: no usable output ({response.stop_reason})')
            return None
        text = next((b.text for b in reversed(response.content)
                     if getattr(b, 'type', None) == 'text'), None)
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError) as e:
            self._fail(f'{label}: unparseable output ({e})')
            return None
        self._streak = 0
        return parsed, fetched_pages(content)

    async def _create(self, label, **request):
        """One API call with the cap, cost and give-up rules. None on failure."""
        if self.stop_reason is None and self.spent >= self.cap_usd:
            self.stop(f'spend cap of ${self.cap_usd:.2f} reached')
        if self.stop_reason is not None:
            raise RunStopped(self.stop_reason)

        import anthropic
        try:
            response = await self._client().messages.create(**request)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            self.failures += 1
            self.stop(f'API key refused ({type(e).__name__})')
            return None
        except anthropic.RateLimitError as e:
            self._fail(f'{label}: rate limited ({e})')
            return None
        except anthropic.APIStatusError as e:
            # Out of credit is a 400 that every later call would repeat.
            if 'credit balance' in str(e).lower():
                self.failures += 1
                self.stop('the API account is out of credit')
            else:
                self._fail(f'{label}: API error {getattr(e, "status_code", "?")} ({e})')
            return None
        except anthropic.APIError as e:      # connection, timeout, unreadable reply
            self._fail(f'{label}: {type(e).__name__} ({e})')
            return None

        # Billed whatever the stop reason, so count the cost first.
        cost = usage_cost(request['model'], response.usage)
        self.calls += 1
        self.spent += cost
        if self._on_cost:
            self._on_cost(cost)
        return response
