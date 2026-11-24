"""Log one auxiliary sequence preflight, CPU smoke or MPS preparation."""
import argparse
import shlex
import sys
from src.runtime import Run, load_config
from src.sequence_diagnostic import run_sequence

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/smoke.yaml')
    parser.add_argument('--member',required=True)
    args=parser.parse_args();config=load_config(args.config)
    with Run(config,'composition-only sequence preparation',args.member,
             shlex.join([sys.executable,'-m','scripts.sequence_diagnostic',*sys.argv[1:]]),
             config_path=args.config,member=args.member) as run:
        run_sequence(config,run,args.member)
    print(f'Completed {run.run_id}; phase={run.metrics["phase"]}; no held-out predictions')
