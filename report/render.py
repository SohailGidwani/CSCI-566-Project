"""Render the editable TeX through Pandoc and local SVG math, without TeX downloads."""
import hashlib
import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.build/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(__file__).resolve().parent / '.build/cache'))
import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser, math_to_image

HERE = Path(__file__).resolve().parent


def render():
    # Use a compatible cached dependency in this renderer process only.
    cache = Path(sys.prefix) / 'pkgs'
    for candidate in sorted(cache.glob('tinycss2-*/site-packages'), reverse=True):
        if (candidate / 'tinycss2/color5.py').is_file():
            sys.path.insert(0, str(candidate))
            break
    import tinycss2
    import weasyprint
    from weasyprint import HTML, default_url_fetcher

    source = (HERE / 'midterm.tex').read_text()
    source = source.replace('\\clearpage', '\\section*{REPORT-PAGE-BREAK}')
    source = source.replace('\\bibliography{references}', '\\section*{REPORT-REFERENCES}')
    ast = json.loads(subprocess.check_output(
        ['pandoc', '--from=latex', '--to=json', '--citeproc', '--bibliography=references.bib'],
        input=source, text=True, cwd=HERE))
    refs = next(b for b in ast['blocks'] if b.get('t') == 'Div' and b['c'][0][0] == 'refs')
    ast['blocks'].remove(refs)
    abstract = ast['meta'].pop('abstract')['c']
    ast['blocks'].insert(1, {'t':'Div','c':[['', ['abstract'], []],
        [{'t':'Header','c':[2,['',['unnumbered'],[]],[{'t':'Str','c':'Abstract'}]]}] + abstract]})
    refs = {'t': 'Div', 'c': [['references', ['references'], []],
            [{'t':'Header','c':[1,['',['unnumbered'],[]],[{'t':'Str','c':'References'}]]},refs]]}
    equations = HERE / 'equations'; equations.mkdir(exist_ok=True)
    equation_records = []
    parser = MathTextParser('path')

    def contains(node, kind, text=None):
        if isinstance(node, dict):
            return (node.get('t') == kind and (text is None or node.get('c') == text)) or any(contains(v, kind, text) for v in node.values())
        return isinstance(node, list) and any(contains(v, kind, text) for v in node)

    def image_stems(node):
        if isinstance(node, dict):
            if node.get('t') == 'Image': return [Path(node['c'][2][0]).stem]
            return [stem for value in node.values() for stem in image_stems(value)]
        return [stem for value in node for stem in image_stems(value)] if isinstance(node, list) else []

    def walk(node):
        if isinstance(node, list): return [walk(v) for v in node]
        if not isinstance(node, dict): return node
        if node.get('t') == 'Header':
            label = ''.join(v.get('c', '') for v in node['c'][2] if v.get('t') == 'Str')
            if label == 'REPORT-PAGE-BREAK':
                return {'t':'RawBlock','c':['html','<div class="pagebreak"></div>']}
            if label == 'REPORT-REFERENCES': return refs
        if node.get('t') == 'Math':
            kind, expression = node['c']
            expression = ' '.join(expression.split())
            name = hashlib.sha256(expression.encode()).hexdigest()[:16] + '.svg'
            target = equations / name
            prop = FontProperties(size=10.4)
            with mpl.rc_context({'svg.fonttype':'path', 'mathtext.fontset':'dejavuserif'}):
                parsed = parser.parse('$' + expression + '$', dpi=72, prop=prop)
                math_to_image('$' + expression + '$', target, prop=prop, format='svg', dpi=72)
            display = kind['t'] == 'DisplayMath'
            cls = 'equation-display' if display else 'equation-inline'
            style = f'width:{parsed.width}pt;vertical-align:-{parsed.depth}pt'
            equation_records.append({'file':'equations/'+name,'tex':expression,'display':display})
            tag = f'<img class="{cls}" src="equations/{name}" style="{style}" alt="{html.escape(expression, quote=True)}">'
            return {'t':'RawInline','c':['html',tag]}
        if node.get('t') == 'Image':
            node['c'][0][2] = []
            node['c'][2][0] = node['c'][2][0].replace('.pdf', '.svg')
            descriptions = {
                'architecture':'Graph-family splitting, atomic encoding and shared recurrent layer; audit metadata excluded and future stopping separated.',
                'audit':'Held-out shallow depth classifiers near uniform chance, with bootstrap intervals and a perfect deliberate-leak positive control.',
                'forced_loops':'Per-depth ID accuracy through sixteen forced loops for S3 and Latin-square selected checkpoints.',
                'binding':'Correctness and prediction agreement after target-preserving presentation edits and target-changing queried-label edits.',
                'learning':'Local-binding validation loss rises as minibatch loss falls; training accuracy improves without held-out retrieval gains.'}
            descriptions.update({
                'puzzle_example':'Illustrative six-node graph, not a benchmark sample. The path labels 1,2,4 yield S3 class 3 and Latin class 4; highlighting is for the reader only.',
                'forced_s3':'Selected S3 checkpoint: ID accuracy by depth across sixteen forced loops; common axes with the adjacent Latin panel.',
                'forced_latin':'Selected Latin-square checkpoint: ID accuracy by depth across sixteen forced loops; common axes with the adjacent S3 panel.',
                'binding_accuracy':'Original versus edited-target accuracy on fixed 64-case train and ID subsets of the final depth-one checkpoint.',
                'binding_agreement':'Prediction agreement after edge-order, entity-name and queried-label edits. Query edits change targets, so unchanged predictions are undesirable.',
                'learning_loss':'Local-binding ID loss rises while training minibatch loss falls. Markers distinguish the two encoder arms.',
                'learning_accuracy':'Supplementary local-binding selected/final full-pool train and ID accuracies at cap 8, also reported in Table 2.'})
            node['c'][1] = [{'t':'Str','c':descriptions[Path(node['c'][2][0]).stem]}]
        if node.get('t') == 'Div' and contains(node, 'Image'):
            stems = image_stems(node)
            node['c'][0][1].append('figure-block')
            if len(stems) > 1:
                node['c'][0][1].extend(['wide', 'figure-pair'])
            else:
                node['c'][0][1].append('wide' if stems[0] in ('architecture','audit') else 'column-figure')
        if node.get('t') == 'Div' and contains(node, 'Table'):
            node['c'][0][1].append('column-table' if contains(node, 'Str', 'Arm') else 'wide')
        return {k:walk(v) for k,v in node.items()}

    ast = walk(ast)
    grouped = []
    for block in ast['blocks']:
        if (block.get('t') == 'Div' and 'figure-pair' in block['c'][0][1]
                and grouped and grouped[-1].get('t') == 'Header'):
            # Column-spanning figures otherwise strand their preceding heading.
            grouped.append({'t':'Div','c':[['', ['wide','figure-group'], []], [grouped.pop(), block]]})
        else:
            grouped.append(block)
    ast['blocks'] = grouped
    ast['blocks'][0]['c'][0][0] = 'report-title'
    appendix = next(i for i,b in enumerate(ast['blocks']) if b.get('t') == 'Header'
                    and b['c'][1][0] == 'evidence-register-and-reporting-scope')
    ast['blocks'][appendix]['c'][1][1].append('unnumbered')
    reference_index = next(i for i,b in enumerate(ast['blocks']) if b.get('t') == 'Div'
                           and b['c'][0][0] == 'references')
    references = ast['blocks'][reference_index]
    references['c'][0][1].append('paper-body')
    # Separate column containers keep page breaks and final-column balancing reliable.
    main = [b for b in ast['blocks'][1:reference_index]
            if not (b.get('t') == 'RawBlock' and b['c'][1] == '<div class="pagebreak"></div>')]
    ast['blocks'] = [ast['blocks'][0], {'t':'Div','c':[['', ['paper-body'], []], main]},
                     references, {'t':'Div','c':[['', ['paper-body','appendix'], []], ast['blocks'][appendix:]]}]
    ast['meta']['pagetitle'] = {'t':'MetaString','c':'Can a Neural Network Learn How Long to Think? - Midterm Progress Report'}
    ast['meta']['lang'] = {'t':'MetaString','c':'en-US'}
    document = subprocess.check_output(
        ['pandoc','--from=json','--to=html5','--standalone','--number-sections','--css=style.css'],
        input=json.dumps(ast), text=True, cwd=HERE)
    document = document.replace('</head>', '<meta name="author" content="Sohail Haresh Gidwani; Manaswi Kalyan; Aditya Raj Vepamaninti; Tyler Davis">\n</head>')
    (HERE / 'midterm.html').write_text(document)
    # Matplotlib leaves spaces in SVG paths; normalize generated text before publication.
    for path in [*HERE.glob('figures/*.svg'), *HERE.glob('equations/*.svg')]:
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
    def local_fetch(url, *args, **kwargs):
        if not url.startswith(('file:', 'data:')):
            raise ValueError('Report rendering only permits local assets')
        return default_url_fetcher(url, *args, **kwargs)
    HTML(filename=str(HERE/'midterm.html'), url_fetcher=local_fetch).write_pdf(HERE/'midterm.pdf', pdf_tags=True)
    (HERE/'render_environment.json').write_text(json.dumps({
        'renderer':'WeasyPrint','weasyprint':weasyprint.__version__,'tinycss2':tinycss2.__version__,
        'tinycss2_path':str(Path(tinycss2.__file__).parent),'math_nodes':len(equation_records),
        'equations':equation_records,'network_assets':False},indent=2)+'\n')
    print(f'Rendered PDF with WeasyPrint {weasyprint.__version__}; {len(equation_records)} local SVG equations.')


if __name__ == '__main__':
    render()
