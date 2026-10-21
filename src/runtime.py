"""Run records, deterministic seeds, config validation and device ownership."""
from __future__ import annotations

from datetime import datetime
import hashlib
from functools import lru_cache
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import resource
import shutil
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
LEAD = 'Sohail Haresh Gidwani'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_config(path):
    with Path(path).open() as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError('Config must be a mapping')
    for key, expected in [('nodes', 24), ('edges', 32), ('classes', 6), ('sequence_length', 100)]:
        if cfg['data'][key] != expected:
            raise ValueError(f'Frozen data contract: {key}={expected}')
    for key in ['train_depths', 'validation_depths']:
        depths = cfg['data'][key]
        if not depths or any(type(k) is not int or not 1 <= k <= 6 for k in depths):
            raise ValueError('Depths 7–12 are sealed; use ID depths 1–6')
    model = cfg['model']
    if (model['shared_layers_per_loop'] != 1 or model['recurrence_index_embedding']
            or not model['input_injection']):
        raise ValueError('Frozen core: one shared layer, input injection, no loop embedding')
    if cfg['training']['dtype'] != 'float32':
        raise ValueError('First milestone requires FP32')
    if cfg['evaluation']['select_on'] != 'id_validation_only':
        raise ValueError('Selection must use ID validation only')
    return cfg


@lru_cache(maxsize=1)
def hardware_info():
    if platform.system() == 'Darwin':
        try:
            result = subprocess.check_output(['system_profiler', 'SPHardwareDataType', '-json'], text=True, timeout=10, stderr=subprocess.DEVNULL)
            data = json.loads(result)['SPHardwareDataType'][0]
            return {k: data.get(k) for k in ['machine_name', 'chip_type', 'physical_memory']}
        except (OSError, subprocess.SubprocessError, KeyError, ValueError):
            pass
    return {'machine_name': platform.machine(), 'chip_type': 'unverified'}


def require_training_machine(member, hardware=None):
    hardware = hardware_info() if hardware is None else hardware
    if member != LEAD or hardware.get('chip_type') != 'Apple M4 Pro':
        raise PermissionError('Real training/calibration/evaluation requires Sohail on the verified M4 Pro; use smoke or queue it')


def require_smoke_limits(config):
    bounds = {'model': {'width': 32, 'attention_heads': 4, 'ffn_width': 128},
              'training': {'steps': 32, 'batch_size': 32, 'max_steps': 8, 'fixed_horizon': 8,
                           'warmup_steps': 2, 'cpu_threads': 2},
              'data': {'train_examples': 256, 'validation_examples': 128},
              'audit': {'examples_per_split': 240, 'permutations': 19, 'bootstrap_samples': 200}}
    if config['stage'] != 'smoke':
        raise ValueError('Smoke requires stage=smoke')
    for section, fields in bounds.items():
        for key, upper in fields.items():
            if key in config.get(section, {}):
                value = config[section][key]
                lower = 0 if key == 'warmup_steps' else 1
                if type(value) is not int or not lower <= value <= upper:
                    raise ValueError(f'Smoke requires {section}.{key} in {lower}..{upper}; queue real work')


def seed_all(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    # MPS kernels may remain nondeterministic; log the backend instead of promising bitwise replay.
    torch.use_deterministic_algorithms(True, warn_only=True)


def select_device(request='auto'):
    if request in ('auto', 'auto_mps_else_cpu'):
        return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    if request not in ('cpu', 'mps'):
        raise ValueError('Supported devices: auto, cpu, mps')
    if request == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS requested but unavailable; request auto for CPU fallback')
    return torch.device(request)


def synchronize(device):
    if torch.device(device).type == 'mps':
        torch.mps.synchronize()


def source_provenance():
    files = sorted(p for folder in ['src', 'scripts', 'configs', 'tests']
                   for p in (ROOT/folder).rglob('*') if p.suffix in ('.py', '.yaml', '.json'))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    try:
        sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True))
    except subprocess.CalledProcessError:
        sha, dirty = 'uncommitted (git unavailable)', True
    return {'commit_sha': sha, 'dirty': dirty, 'source_hash': digest(hashes), 'source_files': hashes}


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


class Run:
    def __init__(self, config, purpose, owner, command, root=ROOT, run_id=None, config_path=None, member=LEAD):
        self.root, self.config = Path(root), config
        self.run_id = run_id or datetime.now().astimezone().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:8]
        if Path(self.run_id).name != self.run_id or self.run_id in ('.', '..'):
            raise ValueError('run_id must be a single safe directory name')
        self.path = self.root/'runs'/self.run_id
        self.metrics = {}
        self.record = dict(run_id=self.run_id, purpose=purpose, owner=owner, command=command,
                           config_path=str(config_path) if config_path else None, seed=config.get('seed'),
                           ran_by=f'ran by Sohail for {owner}' if member == LEAD else f'ran by {member} for {owner}',
                           stage=config.get('stage'), device='not started', dtype=config.get('training', {}).get('dtype'),
                           shared_drive_location='pending upload; see notes/artifacts.md for destination',
                           interpretation='See metrics and gate status; no scientific conclusion from smoke checks.',
                           follow_ups='Review gates before advancing; keep depths 7–12 sealed.')

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=False)
        self.started = time.perf_counter()
        self.record.update(source_provenance())
        for relative in self.record['source_files']:
            target = self.path/'source'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/relative, target)
        self.record['source_snapshot'] = f'runs/{self.run_id}/source/'
        self.record.update(status='running', started_at=datetime.now().astimezone().isoformat(), config_hash=digest(self.config))
        (self.path/'config.yaml').write_text(yaml.safe_dump(self.config, sort_keys=False))
        versions = {}
        for pkg in ['torch', 'numpy', 'scikit-learn', 'PyYAML', 'networkx', 'matplotlib']:
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = 'not installed'
        write_json(self.path/'environment.json', dict(python=sys.version, platform=platform.platform(),
                   hardware=hardware_info(), packages=versions, mps_available=torch.backends.mps.is_available(),
                   mps_cpu_fallback_requested=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', 'unset'),
                   cpu_threads=torch.get_num_threads(), deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))
        self.save()
        return self

    def save(self):
        write_json(self.path/'metrics.json', self.metrics)
        write_json(self.path/'run.json', self.record)
        notes = self.root/'notes/runs'
        notes.mkdir(parents=True, exist_ok=True)
        text = f'# {self.run_id}\n\n' + '\n'.join(f'- {k}: {v}' for k, v in self.record.items() if k != 'source_files')
        text += f'\n\nMetrics copied from `runs/{self.run_id}/metrics.json`:\n\n```json\n{json.dumps(self.metrics, indent=2, sort_keys=True, allow_nan=False)}\n```\n'
        (notes/f'{self.run_id}.md').write_text(text)

    def __exit__(self, typ, exc, tb):
        self.record['wall_seconds'] = time.perf_counter() - self.started
        self.record['peak_process_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == 'darwin' else 1024)
        self.record['memory_scope'] = 'process high-water RSS, including imports and earlier runs; not per-run accelerator peak'
        self.record['status'] = 'ok' if typ is None else ('killed' if issubclass(typ, (KeyboardInterrupt, SystemExit)) else 'failed')
        if exc is not None:
            self.record['error'] = f'{typ.__name__}: {exc}'
            (self.path/'error.txt').write_text(''.join(traceback.format_exception(typ, exc, tb)))
        self.save()
        return False
