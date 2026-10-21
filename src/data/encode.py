"""Atomic vocabulary: entities 0..23, relations 24..29, QUERY=30, READOUT=31."""
from src.data.solver import unique_path


def encode(visible):
    unique_path(visible)
    tokens = []
    for source, relation, target in visible['edges']:
        tokens.extend([source, 24+relation, target])
    return tokens + [30, visible['query']['source'], visible['query']['target'], 31]


def decode(tokens):
    tokens = list(tokens)
    if len(tokens) != 100 or any(type(x) is not int for x in tokens) or tokens[96] != 30 or tokens[99] != 31:
        raise ValueError('Malformed atomic encoding')
    visible = {'edges': [[tokens[i], tokens[i+1]-24, tokens[i+2]] for i in range(0, 96, 3)],
               'query': {'source': tokens[97], 'target': tokens[98]}}
    unique_path(visible)
    return visible
