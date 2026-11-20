"""Run one logged multi-query diagnostic phase."""
import argparse
import shlex
import sys

from src.runtime import Run, load_config
from src.multi_query import run_multi_query

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/smoke.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    with Run(config, 'matched single-query versus multi-query supervision', args.member,
             shlex.join([sys.executable, '-m', 'scripts.multi_query', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_multi_query(config, run, args.member)
    print(f'Completed {run.run_id}; phase={run.metrics["phase"]}', flush=True)
