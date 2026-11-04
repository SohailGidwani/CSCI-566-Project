"""Per-interpreter generator replay. Imports only the generator and NetworkX, so it runs on Python 3.9+.

Usage: <python> scripts/replay_worker.py <repo_root> <out.json> <examples_per_split> <seed> [--patched]
--patched replaces preflow-push's arbitrary set-element choice with min() before any build (causal test).
"""
import hashlib
import json
import random
import sys

repo, out_path, examples, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
patched = '--patched' in sys.argv[5:]
sys.path.insert(0, repo)
import networkx  # noqa: E402
import networkx.algorithms.flow.preflowpush as preflowpush  # noqa: E402
if patched:
    preflowpush.arbitrary_element = min
from src.data.generator import _degree_completion, make_dataset  # noqa: E402


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


builds = []
for depth in range(1, 7):
    rng = random.Random(1000 + depth)
    builds += [sha(_degree_completion(depth, rng)) for _ in range(100)]
result = dict(python=sys.version.split()[0], networkx=networkx.__version__, executable=sys.executable,
              patched=patched, builds=builds)
if not patched:
    rng = random.Random(seed)
    stream = [rng.random(), rng.sample(range(15), 5), rng.randrange(6)]
    order = list(range(40)); rng.shuffle(order)
    result['rng_sha256'] = sha([stream, order])
    # Same add/discard sequence on a set of small ints; record the first element seen after each step.
    probe, members, trace = random.Random(1), set(), []
    for _ in range(20000):
        x = probe.randrange(48)
        (members.discard if x in members and probe.random() < .5 else members.add)(x)
        trace.append(next(iter(members)) if members else -1)
    result['set_probe_trace'] = trace
    result['ids'] = {split: [p['parallel']['audit']['example_id'] for p in make_dataset(examples, range(1, 7), seed, split)]
                     for split in ('train', 'validation')}
with open(out_path, 'w') as f:
    json.dump(result, f)
