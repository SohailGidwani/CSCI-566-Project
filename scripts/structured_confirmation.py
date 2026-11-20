"""Run one logged structured retrieval confirmation phase."""
import argparse
import shlex
import sys

from src.runtime import Run, load_config
from src.structured_confirmation import run_confirmation

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/smoke.yaml')
    parser.add_argument('--member',required=True)
    args=parser.parse_args()
    config=load_config(args.config)
    with Run(config,'structured retrieval confirmation',args.member,
             shlex.join([sys.executable,'-m','scripts.structured_confirmation',*sys.argv[1:]]),config_path=args.config,member=args.member) as run:
        run_confirmation(config,run,args.member)
    print(f'Completed {run.run_id}; phase={run.metrics["phase"]}',flush=True)
