"""Execute one logged, gated serialization diagnostic phase."""
import argparse
import shlex
import sys

from src.runtime import Run, load_config
from src.serialization import run_serialization


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/smoke.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    with Run(config, 'fixed versus fresh serialization diagnostic', args.member,
             shlex.join([sys.executable, '-m', 'scripts.serialization', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_serialization(config, run, args.member)
    print(f'Completed {run.run_id}; phase={run.metrics["phase"]}', flush=True)
