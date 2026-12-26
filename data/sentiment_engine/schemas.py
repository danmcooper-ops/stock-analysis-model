"""Label vocabulary and output schema shared by the sentiment agents."""

# Kinds that describe something that happened to the business.
EVENT_KINDS = (
    'earnings', 'guidance', 'm_and_a', 'capital_return', 'financing',
    'product_or_contract', 'regulatory', 'legal', 'leadership',
    'operations', 'labor', 'macro_or_industry', 'other_event',
)
# Kinds that are talk about the stock, not about the business. They are
# labelled so they can be counted, and never scored. analyst_action is here
# because the model relays no analyst ratings (score-only displays).
NOISE_KINDS = (
    'law_firm_ad', 'price_move', 'valuation_opinion', 'analyst_action',
    'holdings_change', 'noise',
)
KINDS = EVENT_KINDS + NOISE_KINDS
ABOUT = ('company', 'industry', 'unrelated')

DIRECTIONS = (-2, -1, 0, 1, 2)
MATERIALITIES = (0, 1, 2, 3)

HEADLINE_SCHEMA = {
    'type': 'object',
    'properties': {
        'labels': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'id': {'type': 'integer'},
                    'about': {'type': 'string', 'enum': list(ABOUT)},
                    'kind': {'type': 'string', 'enum': list(KINDS)},
                    'direction': {'type': 'integer', 'enum': list(DIRECTIONS)},
                    'materiality': {'type': 'integer', 'enum': list(MATERIALITIES)},
                },
                'required': ['id', 'about', 'kind', 'direction', 'materiality'],
                'additionalProperties': False,
            },
        },
    },
    'required': ['labels'],
    'additionalProperties': False,
}


def valid_label(label):
    """True when *label* has every field, each inside its vocabulary."""
    if not isinstance(label, dict):
        return False

    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)

    return (is_int(label.get('id'))
            and label.get('about') in ABOUT
            and label.get('kind') in KINDS
            and is_int(label.get('direction')) and label['direction'] in DIRECTIONS
            and is_int(label.get('materiality')) and label['materiality'] in MATERIALITIES)


def _object(**props):
    return {'type': 'object', 'properties': props, 'required': list(props),
            'additionalProperties': False}


_EVENT = {
    'kind': {'type': 'string', 'enum': list(KINDS)},
    'direction': {'type': 'integer', 'enum': list(DIRECTIONS)},
    'materiality': {'type': 'integer', 'enum': list(MATERIALITIES)},
}
# What a reader returns: events, each resting on words copied from the page.
READER_SCHEMA = _object(events={'type': 'array', 'items': _object(
    **_EVENT, date={'type': 'string'}, summary={'type': 'string'}, quote={'type': 'string'})})
JUDGE_SCHEMA = _object(
    events={'type': 'array', 'items': _object(
        from_ids={'type': 'array', 'items': {'type': 'integer'}}, **_EVENT,
        title={'type': 'string'}, summary={'type': 'string'})},
    overview={'type': 'string'},
    conflicts={'type': 'array', 'items': {'type': 'string'}})


def valid_event(event):
    """True when the fields shared with a headline label are in vocabulary."""
    return isinstance(event, dict) and valid_label({**event, 'id': 0, 'about': 'company'})
