"""Run one logged mixed-depth composition preparation phase."""
import argparse
import shlex
import sys
from src.runtime import Run, load_config
from src.structured_composition import run_composition

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/smoke.yaml');p.add_argument('--member',required=True)
    args=p.parse_args();c=load_config(args.config)
    with Run(c,'matched structured composition preparation',args.member,shlex.join([sys.executable,'-m','scripts.structured_composition',*sys.argv[1:]]),config_path=args.config,member=args.member) as run:
        run_composition(c,run,args.member)
    print(f'Completed {run.run_id}; phase={run.metrics["phase"]}')
