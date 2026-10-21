"""Bounded CPU/MPS end-to-end smoke; no OOD or scientific accuracy gate."""
import argparse
import shlex
import sys

from src.runtime import Run, load_config
from src.train import run_training


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/smoke.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    with Run(config, 'end-to-end smoke', args.member, shlex.join([sys.executable, '-m', 'scripts.smoke', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_training(config, run, args.member, 'smoke')
