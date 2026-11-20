"""Run a logged query-endpoint input preflight or bounded smoke."""
import argparse
import shlex
import sys
from src.runtime import Run, load_config
from src.query_swap import run_query_swap

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/smoke.yaml')
    parser.add_argument('--member',required=True)
    args=parser.parse_args()
    config=load_config(args.config)
    with Run(config,'query-endpoint swap diagnostic',args.member,
             shlex.join([sys.executable,'-m','scripts.query_swap',*sys.argv[1:]]),
             config_path=args.config,member=args.member) as run:
        run_query_swap(config,run,args.member)
    print(f'Completed {run.run_id}; phase={run.metrics["phase"]}',flush=True)
