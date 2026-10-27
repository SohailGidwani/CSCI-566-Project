"""Figures from logged measured metrics only; no checkpoints or invented curves."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.evaluate import summarize_learning_failure

CHANCE = 1 / 6
ROLE_COLORS = {
    'selected': '#4c78a8',
    'final': '#f58518',
    'constant': '#54a24b',
}


def _load_json(path):
    return json.loads(Path(path).read_text())


def _collect_curves(metrics):
    """Gather forced-loop accuracy series; prefer validation_id over duplicate validation."""
    series = []
    for name, info in (metrics.get('conditions') or {}).items():
        if not isinstance(info, dict):
            continue
        loops = info.get('training_accuracy_by_loop')
        if isinstance(loops, list) and loops:
            series.append((f'{name} selected train', loops))
        id_block = info.get('validation_id')
        val_block = info.get('validation')
        if isinstance(id_block, dict) and isinstance(id_block.get('accuracy_by_loop'), list) and id_block['accuracy_by_loop']:
            series.append((f'{name} selected ID', id_block['accuracy_by_loop']))
        elif isinstance(val_block, dict) and isinstance(val_block.get('accuracy_by_loop'), list) and val_block['accuracy_by_loop']:
            series.append((f'{name} selected ID', val_block['accuracy_by_loop']))
        for role in ('selected', 'final'):
            block = info.get(role)
            if not isinstance(block, dict):
                continue
            for split, tag in [('training', 'train'), ('validation_id', 'ID')]:
                loops = (block.get(split) or {}).get('accuracy_by_loop')
                if isinstance(loops, list) and loops:
                    series.append((f'{name} {role} {tag}', loops))
    return series


def _bar_rows(summary):
    """Flatten measured selected/final/baseline accuracies into labeled bars."""
    rows = []
    for condition, entry in summary.get('conditions', {}).items():
        selected, final = entry.get('selected') or {}, entry.get('final') or {}
        baseline = entry.get('constant_baseline') or {}
        for key, label in [('train_cap8', f'{condition} selected train cap8'),
                           ('id_cap8', f'{condition} selected ID cap8')]:
            if key in selected and selected[key] is not None:
                rows.append((label, float(selected[key]), 'selected'))
        if final.get('status') == 'evaluated':
            for key, label in [('train_cap8', f'{condition} final train cap8'),
                               ('id_cap8', f'{condition} final ID cap8')]:
                if key in final and final[key] is not None:
                    rows.append((label, float(final[key]), 'final'))
        if 'id_accuracy' in baseline and baseline['id_accuracy'] is not None:
            rows.append((f'{condition} constant baseline ID', float(baseline['id_accuracy']), 'constant'))
    return rows


def _write_bars(path, rows, title):
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colors = [ROLE_COLORS.get(r[2], '#4c78a8') for r in rows]
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(rows) + 2), 4.5))
    ax.bar(range(len(values)), values, color=colors)
    ax.axhline(CHANCE, color='#888888', linestyle='--', linewidth=1, label=f'chance {CHANCE:.4f}')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel('accuracy')
    ax.set_title(title)
    ax.legend(fontsize=7, loc='upper right')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _write_curves(path, series, title):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, values in series:
        ax.plot(range(1, len(values) + 1), values, marker='o', markersize=3, label=label)
    ax.axhline(CHANCE, color='#888888', linestyle='--', linewidth=1, label=f'chance {CHANCE:.4f}')
    ax.set_xlabel('forced loop')
    ax.set_ylabel('accuracy')
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(fontsize=7, loc='best')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_run(run_dir, output_dir, diagnostic_run_dir=None):
    """Write bar/curve figures and a CSV table from logged measured metrics only."""
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    metrics_path = run_dir/'metrics.json'
    if not metrics_path.is_file():
        raise FileNotFoundError(f'missing measured metrics.json under {run_dir}')
    metrics = _load_json(metrics_path)
    if not metrics.get('conditions'):
        raise ValueError('nothing plottable: metrics.json has no conditions')

    summary = summarize_learning_failure(run_dir, diagnostic_run_dir=diagnostic_run_dir)
    rows = _bar_rows(summary)
    series = _collect_curves(metrics)
    if diagnostic_run_dir is not None:
        diag_metrics = _load_json(Path(diagnostic_run_dir)/'metrics.json')
        # Only append final-role curves from the diagnostic; selected already comes from the pilot.
        series.extend([
            (label, values) for label, values in _collect_curves(diag_metrics)
            if len(label.rsplit(' ', 2)) >= 2 and label.rsplit(' ', 2)[-2] == 'final'
        ])
    if not rows and not series:
        raise ValueError('nothing plottable: required measured accuracy fields absent')

    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    stage = summary.get('stage') or metrics.get('stage') or run_dir.name
    title = f'{stage} · measured only'

    if rows:
        bars_path = output_dir/'selected_final_baseline_bars.png'
        _write_bars(bars_path, rows, title)
        written.append(bars_path)
    if series:
        curves_path = output_dir/'accuracy_by_loop.png'
        _write_curves(curves_path, series, title)
        written.append(curves_path)

    csv_path = output_dir/'summary.csv'
    with csv_path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['label', 'accuracy'])
        for label, value, _role in rows:
            writer.writerow([label, value])
        for label, values in series:
            for loop, value in enumerate(values, start=1):
                writer.writerow([f'{label} loop{loop}', value])
    written.append(csv_path)

    missing_lines = []
    for condition, entry in summary.get('conditions', {}).items():
        for field in entry.get('missing') or []:
            missing_lines.append(f'{condition}: missing {field}')
    if missing_lines:
        notes_path = output_dir/'missing_fields.txt'
        notes_path.write_text('\n'.join(missing_lines) + '\n')
        written.append(notes_path)

    return written
