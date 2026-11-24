"""Log one masked-sequence preflight, bounded CPU smoke or MPS preparation."""
import argparse
import shlex
import sys
from src.runtime import Run, load_config
from src.sequence_recovery import run_recovery

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/smoke.yaml')
    p.add_argument('--member', required=True)
    args = p.parse_args()
    config = load_config(args.config)
    with Run(config, 'Padding-only sequence recovery preparation', args.member,
             shlex.join([sys.executable, '-m', 'scripts.adaptive_sequence', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_recovery(config, run, args.member)
    print(f'Completed {run.run_id}; phase={run.metrics["phase"]}; no held-out predictions')
