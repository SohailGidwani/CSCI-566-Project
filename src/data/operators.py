"""Frozen v3 tables. Cell [left][right]; labels are opaque six-state IDs."""
import hashlib
import itertools
import json

TABLES = {
    'parallel': ((0,1,2,3,4,5), (1,0,4,5,2,3), (2,3,0,1,5,4),
                 (3,2,5,4,0,1), (4,5,1,0,3,2), (5,4,3,2,1,0)),
    'sequential': ((0,4,3,1,5,2), (2,0,4,5,1,3), (4,5,2,0,3,1),
                   (5,3,1,4,2,0), (3,1,0,2,4,5), (1,2,5,3,0,4)),
    'add': tuple(tuple((a+b) % 6 for b in range(6)) for a in range(6)),
    'sub': tuple(tuple((a-b) % 6 for b in range(6)) for a in range(6)),
}


def fold(labels, table):
    labels = list(labels)
    if not labels or any(type(x) is not int or not 0 <= x < 6 for x in labels):
        raise ValueError('Need a nonempty chain of relation IDs 0..5')
    value = labels[0]
    for label in labels[1:]:
        value = table[value][label]
    return value


def properties(table):
    valid = len(table) == 6 and all(len(row) == 6 and all(type(x) is int and 0 <= x < 6 for x in row) for row in table)
    if not valid:
        raise ValueError('Expected a closed 6x6 operator table')
    return dict(latin=all(sorted(row) == list(range(6)) for row in [*table, *zip(*table)]),
                associativity_failures=sum(table[table[a][b]][c] != table[a][table[b][c]]
                                           for a,b,c in itertools.product(range(6), repeat=3)),
                reversal_failures=sum(table[a][b] != table[b][a] for a,b in itertools.product(range(6), repeat=2)))


def table_hash(table):
    return hashlib.sha256(json.dumps(table, separators=(',', ':')).encode()).hexdigest()
