"""Run one logged query-readout diagnostic phase."""
import argparse
import shlex
import sys

from src.runtime import Run, load_config
from src.readout import run_readout

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/smoke.yaml')
    parser.add_argument('--member',required=True)
    args=parser.parse_args()
    config=load_config(args.config)
    with Run(config,'matched constant versus query attention readout',args.member,
             shlex.join([sys.executable,'-m','scripts.readout',*sys.argv[1:]]),config_path=args.config,member=args.member) as run:
        run_readout(config,run,args.member)
    print(f'Completed {run.run_id}; phase={run.metrics["phase"]}',flush=True)
