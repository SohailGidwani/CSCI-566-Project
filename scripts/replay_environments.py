"""Cross-environment generator replay with a set-order causal check. CPU only; no model, no OOD depths.

Each --env is LABEL=PYTHON:NETWORKX. Missing venvs are created under --env-dir with only that NetworkX version.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

from src.runtime import ROOT, Run, load_config

DEFAULT_ENVS = ['py39-nx321=/usr/bin/python3:3.2.1',
                'py311-nx321=/opt/homebrew/bin/python3.11:3.2.1',
                'py312-nx321=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3:3.2.1',
                'py312-nx35=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3:3.5',
                'py312-nx37=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3:3.7',
                'py313-nx321=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3:3.2.1',
                'py313-nx35=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3:3.5']


def ensure_env(label, python, networkx, env_dir, commands):
    env = Path(env_dir).expanduser()/label
    interpreter = env/'bin'/'python'
    if not interpreter.exists():
        for cmd in ([python, '-m', 'venv', str(env)],
                    [str(interpreter), '-m', 'pip', 'install', '-q', '--disable-pip-version-check', f'networkx=={networkx}']):
            commands.append(shlex.join(cmd))
            subprocess.run(cmd, check=True)
    return interpreter


def sha(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def run_replay(config, run, envs, env_dir, reference, examples):
    run.record.update(device='cpu', dtype='n/a (no model)', stage='data_replay')
    traces = run.path/'traces'
    traces.mkdir(exist_ok=True)
    setup, jobs = [], {}
    specs = {}
    for spec in envs:
        label, rest = spec.split('=', 1)
        python, networkx = rest.rsplit(':', 1)
        specs[label] = dict(requested_python=python, requested_networkx=networkx,
                            interpreter=str(ensure_env(label, python, networkx, env_dir, setup)))
    if reference not in specs:
        raise ValueError('Reference environment must be one of --env')
    worker = ROOT/'scripts'/'replay_worker.py'
    for label, spec in specs.items():
        for mode in ('unpatched', 'patched'):
            cmd = [spec['interpreter'], str(worker), str(ROOT), str(traces/f'{label}-{mode}.json'),
                   str(examples), str(config['seed'])] + (['--patched'] if mode == 'patched' else [])
            spec.setdefault('commands', {})[mode] = shlex.join(cmd)
            jobs[label, mode] = subprocess.Popen(cmd)
    failed = [key for key, job in jobs.items() if job.wait() != 0]
    if failed:
        raise RuntimeError(f'Replay worker failed: {failed}')
    raw = {key: json.loads((traces/f'{key[0]}-{key[1]}.json').read_text()) for key in jobs}
    ref, ref_patched = raw[reference, 'unpatched'], raw[reference, 'patched']
    environments, comparisons = {}, {}
    for label, spec in specs.items():
        r, p = raw[label, 'unpatched'], raw[label, 'patched']
        environments[label] = dict(spec, python=r['python'], networkx=r['networkx'],
                                   ids_sha256={s: sha(v) for s, v in r['ids'].items()},
                                   builds_sha256=sha(r['builds']), patched_builds_sha256=sha(p['builds']),
                                   rng_sha256=r['rng_sha256'])
        comparisons[label] = dict(
            ids_differing={s: sum(a != b for a, b in zip(r['ids'][s], ref['ids'][s])) for s in r['ids']},
            ids_per_split=examples,
            builds_differing=sum(a != b for a, b in zip(r['builds'], ref['builds'])),
            patched_builds_differing=sum(a != b for a, b in zip(p['builds'], ref_patched['builds'])),
            builds_total=len(r['builds']),
            rng_identical=r['rng_sha256'] == ref['rng_sha256'],
            set_probe_first_element_differences=sum(a != b for a, b in zip(r['set_probe_trace'], ref['set_probe_trace'])),
            set_probe_steps=len(r['set_probe_trace']))
    groups = {}
    for label, env in environments.items():
        groups.setdefault(sha(env['ids_sha256']), []).append(label)
    run.metrics.update(stage='data_replay', split='ID', seed=config['seed'], examples_per_split=examples,
                       reference=reference, environment_setup_commands=setup, environments=environments,
                       comparisons_vs_reference=comparisons, identical_output_groups=sorted(groups.values()),
                       patched_choice='networkx.algorithms.flow.preflowpush.arbitrary_element = min')
    run.record['interpretation'] = ('Generator replay across interpreters/NetworkX versions plus a set-order patch; '
                                    'descriptive reproducibility evidence only, no policy or generator change.')
    run.record['follow_ups'] = 'Team decides on any Python-version policy or golden-fingerprint test.'
    run.save()
    return run.metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/audit.yaml')
    parser.add_argument('--member', required=True)
    parser.add_argument('--env', action='append', help='LABEL=PYTHON:NETWORKX (repeatable)')
    parser.add_argument('--env-dir', default='~/.cache/csci566-replay-envs')
    parser.add_argument('--reference', default='py313-nx35')
    parser.add_argument('--examples', type=int, help='per split; default audit.examples_per_split')
    args = parser.parse_args()
    cfg = load_config(args.config)
    with Run(cfg, 'cross-environment generator replay', args.member,
             shlex.join([sys.executable, '-m', 'scripts.replay_environments', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_replay(cfg, run, args.env or DEFAULT_ENVS, args.env_dir, args.reference,
                   args.examples or cfg['audit']['examples_per_split'])
