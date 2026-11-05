"""Check the report's copied values, provenance, exports and rendered PDF."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def check():
    figures = ('architecture', 'audit', 'forced_loops', 'binding', 'learning', 'puzzle_example',
               'forced_s3', 'forced_latin', 'binding_accuracy', 'binding_agreement',
               'learning_loss', 'learning_accuracy')
    for stem in figures:
        for ext in ('pdf', 'svg', 'png'):
            path = HERE / 'figures' / f'{stem}.{ext}'
            assert path.is_file() and path.stat().st_size > 1000, path
    for path in [*HERE.glob('figures/*.svg'), *HERE.glob('equations/*.svg'), HERE / 'evidence.csv']:
        for number, line in enumerate(path.read_bytes().split(b'\n'), 1):
            assert not line.endswith((b' ', b'\t', b'\r')), f'{path.relative_to(ROOT)}:{number}: trailing whitespace'
    manifest = json.loads((HERE / 'source_manifest.json').read_text())
    for relative, expected in manifest['files'].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    for relative, expected in manifest['report_source_files'].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    records = json.loads((HERE / 'values.json').read_text())
    assert records and len({r['name'] for r in records}) == len(records)
    by_name = {r['name']: r for r in records}
    macros = (HERE / 'values.tex').read_text()
    for r in records:
        if r['kind'] == 'copied':
            value = json.loads((ROOT / r['file']).read_text())
            for part in r['pointer'].split('/')[1:]:
                value = value[int(part)] if isinstance(value, list) else value[part]
            assert value == r['raw'], r['name']
        else:
            assert r['name'] == 'BudgetEstimate'
            expected = 2000 * (by_name['PointwiseSeconds']['raw'] + by_name['EdgeSeconds']['raw'])
            assert r['raw'] == expected
        display = format(r['raw'] * r['scale'], r['format'])
        assert display == r['display'], r['name']
        if r['macro']:
            assert '\\newcommand{\\' + r['name'] + '}{' + display + '}' in macros, r['name']
    with (HERE / 'evidence.csv').open() as handle:
        assert len(list(csv.DictReader(handle))) == len(records)
    bib = (HERE / 'references.bib').read_text()
    tex = (HERE / 'midterm.tex').read_text()
    cited = {k.strip() for group in re.findall(r'\\cite\{([^}]+)\}', tex) for k in group.split(',')}
    assert cited <= set(re.findall(r'@\w+\{([^,]+),', bib)), 'Missing bibliography entry'
    pdf = HERE / 'midterm.pdf'
    text = subprocess.check_output(['pdftotext', str(pdf), '-'], text=True)
    compact = ' '.join(text.split())
    pages_text = [' '.join(page.split()) for page in text.split('\f')]
    heading_page = next(i for i, page in enumerate(pages_text) if '3.3 Forced-loop behavior' in page)
    figure_page = next(i for i, page in enumerate(pages_text) if 'Figure 4.' in page)
    assert heading_page == figure_page, 'Forced-loop heading stranded before Figure 4'
    for kind, count in (('Figure', 7), ('Table', 4)):
        for number in range(1, count + 1):
            assert f'{kind} {number}.' in compact, f'Missing rendered {kind} {number} caption'
    assert 'Figure S1.' in compact
    verification = json.loads((HERE / 'test_verification.json').read_text())
    assert verification['status'] == 'OK' and verification['mps_smoke_status'] == 'passed'
    assert verification['tests_passed'] == verification['tests_run']
    assert verification['tests_skipped'] == 0
    for phrase in (f"{verification['tests_passed']} tests", f"{verification['wall_seconds']:.3f} s",
                   f"{verification['tests_skipped']} skips"):
        assert phrase in compact, f'Missing rendered test-verification fact: {phrase}'
    for phrase in ('Progress so far', 'Literature review', 'Initial results', 'Updated plan',
                   'Sohail Haresh Gidwani', 'Manaswi Kalyan', 'Aditya Raj Vepamaninti', 'Tyler Davis'):
        assert phrase in compact, phrase
    assert not re.search(r'TODO|CITATION NEEDED|PLACEHOLDER|\?\?', text), 'Unresolved report content'
    rendered = (HERE / 'midterm.html').read_text()
    for stem in ('puzzle_example', 'forced_s3', 'forced_latin', 'binding_accuracy',
                 'binding_agreement', 'learning_loss', 'learning_accuracy'):
        assert f'figures/{stem}.svg' in rendered, stem
    assert 'column-figure' in rendered and 'figure-pair' in rendered
    example = json.loads((HERE / 'illustrative_example.json').read_text())
    assert example['kind'] == 'illustrative_schematic' and example['benchmark_sample'] is False
    from src.data.operators import TABLES
    a, b, c = example['path_labels']
    for condition in ('parallel', 'sequential'):
        table = TABLES[condition]
        assert example['left_fold'][condition] == table[table[a][b]][c]
        assert example['right_grouping'][condition] == table[a][table[b][c]]
    proposal = json.loads((HERE / 'solver_followup_proposal.json').read_text())
    assert proposal['status'] == 'proposed; not implemented, calibrated, queued or run'
    assert proposal['retrieval_acceptance_accuracy'] == 0.9
    assert proposal['allows_halting_or_ood'] is False
    assert 'proposed' in compact.lower() and '90%' in compact
    assert 'class="paper-body"' in rendered, 'Missing two-column manuscript body'
    assert 'REPORT-PAGE-BREAK' not in rendered and 'REPORT-REFERENCES' not in rendered
    assert '\\cite{' not in rendered and '<math' not in rendered, 'Unrendered citation/math'
    environment = json.loads((HERE / 'render_environment.json').read_text())
    assert environment['math_nodes'] > 0 and environment['network_assets'] is False
    for equation in environment['equations']:
        assert (HERE / equation['file']).is_file(), equation
    info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
    pages = int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1))
    previews = list((HERE / '.build' / 'preview').glob('page-*.png'))
    assert len(previews) == pages, (pages, len(previews))
    assert manifest['model_executions'] == 0 and manifest['optimizer_updates'] == 0
    print(f'PASS: {len(records)} source-bound values, {len(figures)} figures, citations, {pages} PDF pages and previews.')
    return {'copied_and_derived_values': len(records), 'figure_count': len(figures), 'pdf_pages': pages}


if __name__ == '__main__':
    check()
