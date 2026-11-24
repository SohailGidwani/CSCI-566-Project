"""Claim and execute YAML requests; no arbitrary shell commands."""
import argparse
import os
from pathlib import Path
import shlex

import yaml

from src.runtime import LEAD, ROOT, Run, load_config


def execute_task(task, config, run, member):
    if task == 'sequence_pilot':
        from src.sequence_pilot import run_pilot
        return run_pilot(config, run, member)
    if task == 'sequence_recovery':
        from src.sequence_recovery import run_recovery
        return run_recovery(config, run, member)
    if task == 'sequence_diagnostic':
        from src.sequence_diagnostic import run_sequence
        return run_sequence(config, run, member)
    if task == 'composition_pilot':
        from src.composition_pilot import run_pilot
        return run_pilot(config, run, member)
    if task == 'structured_composition':
        from src.structured_composition import run_composition
        return run_composition(config, run, member)
    if task == 'structured_confirmation':
        from src.structured_confirmation import run_confirmation
        return run_confirmation(config, run, member)
    if task == 'structured_pilot':
        from src.structured_pilot import run_pilot
        return run_pilot(config, run, member)
    if task == 'structured':
        from src.structured import run_structured
        return run_structured(config, run, member)
    if task == 'readout':
        from src.readout import run_readout
        return run_readout(config, run, member)
    if task == 'multi_query':
        from src.multi_query import run_multi_query
        return run_multi_query(config, run, member)
    if task == 'query_swap':
        from src.query_swap import run_query_swap
        return run_query_swap(config, run, member)
    if task == 'serialization':
        from src.serialization import run_serialization
        return run_serialization(config, run, member)
    if task == 'latency':
        from scripts.latency import run_latency
        return run_latency(config, run, member)
    if task == 'binding_ablation':
        from src.binding_ablation import run_binding_ablation
        return run_binding_ablation(config, run, member)
    if task == 'audit':
        from src.audit import run_audit
        return run_audit(config, run)
    if task == 'calibrate':
        from scripts.calibrate import calibrate
        return calibrate(config, run, member)
    if task == 'diagnose_solver':
        from src.evaluate import diagnose_solver
        return diagnose_solver(config, run, member)
    if task == 'binding':
        from src.binding import diagnose_binding
        return diagnose_binding(config, run, member)
    from src.train import run_training
    return run_training(config, run, member, task)


def run_pending(root=ROOT, member=LEAD, limit=None, execute=None):
    root = Path(root)
    queue = root/'queue'
    queue.mkdir(parents=True, exist_ok=True)
    for folder in ['running', 'done', 'failed']:
        (queue/folder).mkdir(exist_ok=True)
    lock = queue/'.runner.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    totals = {'done': 0, 'failed': 0}
    try:
        pending = sorted(queue.glob('*.yaml'))
        for request in pending[:limit] if limit is not None else pending:
            claimed = queue/'running'/request.name
            if claimed.exists() or (queue/'done'/request.name).exists() or (queue/'failed'/request.name).exists():
                raise FileExistsError(f'Request name already used: {request.name}')
            request.rename(claimed)
            cfg = {'request_path': f'queue/{request.name}'}
            try:
                command = ['python3', '-m', 'scripts.run_queue', '--member', member]
                if limit is not None:
                    command += ['--limit', str(limit)]
                with Run(cfg, 'queue request (validation pending)', member, shlex.join(command),
                         root=root, member=member) as run:
                    run.record['request_path'] = f'queue/{request.name}'
                    raw_bytes = claimed.read_bytes()
                    (run.path/'request.yaml').write_bytes(raw_bytes)
                    raw = raw_bytes.decode('utf-8')
                    req = yaml.safe_load(raw)
                    if not isinstance(req, dict) or set(req) != {'config', 'purpose', 'owner', 'expected_wall_time', 'task'}:
                        raise ValueError('Request needs exactly config, purpose, owner, expected_wall_time, task')
                    if any(not isinstance(v, str) or not v.strip() for v in req.values()):
                        raise ValueError('All request fields must be nonempty strings')
                    run.record.update(purpose=req['purpose'], owner=req['owner'],
                                      ran_by=f'ran by Sohail for {req["owner"]}' if member == LEAD else f'ran by {member} for {req["owner"]}')
                    if req['task'] not in ['smoke', 'audit', 'overfit', 'calibrate', 'latency', 'pilot', 'diagnose_solver', 'retrieval', 'binding', 'arithmetic', 'binding_ablation', 'serialization', 'query_swap', 'multi_query', 'readout', 'structured', 'structured_pilot', 'structured_confirmation', 'structured_composition', 'composition_pilot', 'sequence_diagnostic', 'sequence_recovery', 'sequence_pilot']:
                        raise ValueError('Unknown task; arbitrary commands are forbidden')
                    path = (ROOT/req['config']).resolve()
                    if not path.is_relative_to(ROOT/'configs'):
                        raise ValueError('Config must be inside configs/')
                    config = load_config(path)
                    run.config = config
                    run.record.update(config_path=str(path.relative_to(ROOT)), seed=config['seed'], stage=config['stage'])
                    (run.path/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
                    from src.runtime import digest
                    run.record['config_hash'] = digest(config)
                    (execute or execute_task)(req['task'], config, run, member)
            except BaseException as exc:
                claimed.rename(queue/'failed'/request.name)
                totals['failed'] += 1
                print(f'FAILED {request.name}: {type(exc).__name__}: {exc}', flush=True)
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
            else:
                claimed.rename(queue/'done'/request.name)
                totals['done'] += 1
                print(f'DONE {request.name}', flush=True)
    finally:
        lock.unlink()
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--member', required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    result = run_pending(member=args.member, limit=args.limit)
    print(result)
    raise SystemExit(bool(result['failed']))
