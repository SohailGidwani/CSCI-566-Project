"""Run one logged masked-sequence pilot or bounded training-only CPU fixture."""
import argparse
import shlex
import sys
from src.runtime import Run, load_config
from src.sequence_pilot import run_pilot

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/smoke.yaml');p.add_argument('--member',required=True)
    args=p.parse_args();c=load_config(args.config)
    with Run(c,'Masked sequence paired solver pilot',args.member,
             shlex.join([sys.executable,'-m','scripts.sequence_pilot',*sys.argv[1:]]),
             config_path=args.config,member=args.member) as run:
        run_pilot(c,run,args.member)
    print(f'Completed {run.run_id}; candidate gate={run.metrics["candidate_gate_passed"]}; confirmation predictions=0')
