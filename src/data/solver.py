"""Independent Kahn path counting and DFS path recovery; no generator trace use."""
from collections import deque


def validate_graph(visible):
    if not isinstance(visible, dict) or set(visible) != {'edges', 'query'}:
        raise ValueError('Visible input accepts edges and query only; metadata is forbidden')
    query, edges = visible['query'], visible['edges']
    if not isinstance(query, dict) or set(query) != {'source', 'target'}:
        raise ValueError('Query needs source and target only')
    if any(type(x) is not int or not 0 <= x < 24 for x in query.values()) or query['source'] == query['target']:
        raise ValueError('Distinct query IDs must be in 0..23')
    if not isinstance(edges, (list, tuple)) or len(edges) != 32:
        raise ValueError('Exactly 32 edges required')
    seen, outgoing, indegree = set(), [[] for _ in range(24)], [0]*24
    for i, edge in enumerate(edges):
        if not isinstance(edge, (list, tuple)) or len(edge) != 3 or any(type(x) is not int for x in edge):
            raise ValueError('Each edge must have three integer IDs')
        a, r, b = edge
        if not (0 <= a < 24 and 0 <= b < 24 and 0 <= r < 6) or a == b or (a,b) in seen:
            raise ValueError('Self-loop, duplicate edge, or out-of-range ID')
        seen.add((a,b)); outgoing[a].append((b,r,i)); indegree[b] += 1
    todo = deque(i for i in range(24) if indegree[i] == 0)
    order = []
    while todo:
        node = todo.popleft(); order.append(node)
        for nxt, _, _ in outgoing[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                todo.append(nxt)
    if len(order) != 24:
        raise ValueError('Graph must be acyclic')
    return outgoing, order


def unique_path(visible):
    outgoing, order = validate_graph(visible)
    source, target = visible['query']['source'], visible['query']['target']
    counts = [0]*24; counts[source] = 1
    for a in order:
        for b, _, _ in outgoing[a]:
            counts[b] = min(2, counts[b]+counts[a])
    if counts[target] != 1:
        raise ValueError('Query must have exactly one unique source-to-target path')
    def find(a):
        if a == target:
            return []
        for b, _, index in outgoing[a]:
            rest = find(b)
            if rest is not None:
                return [index] + rest
        return None
    return find(source)


def solve(visible, table):
    path = unique_path(visible)
    # Deliberately separate from operators.fold and generator dynamic programming.
    labels = [visible['edges'][index][1] for index in path]
    answer = labels.pop(0)
    while labels:
        answer = table[answer][labels.pop(0)]
    return answer, path
