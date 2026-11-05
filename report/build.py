"""Build the midterm from retained JSON metrics; never load or execute a model."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.build/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(__file__).resolve().parent / '.build/cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from src.runtime import LEAD, Run, write_json

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
IDS = {
    'audit': '20261024-223415-34ca3a84',
    'overfit': '20261024-225005-6b4b2551',
    'core': '20261021-000948-0b8e5e48',
    'diagnostic': '20261024-213605-a0d7347c',
    'data': '20261026-201158-5295f871',
    'retrieval': '20261026-211304-27430798',
    'binding': '20261103-131355-6ce73048',
    'local': '20261103-175655-7c556da4',
    'calibration': '20261020-234554-3b19a205',
    'localcal': '20261103-174204-aa5f191a',
    'localoverfit': '20261103-172328-e082426c',
    'bindingcheck': '20261103-131722-8d8e0889',
    'localcheck': '20261103-185900-b892bff9',
}
BLUE, ORANGE, TEAL, PURPLE = '#0072B2', '#D55E00', '#00846A', '#A6529C'
INK, GRAY = '#202D3C', '#627080'
FILES, RECORDS, DATA = {}, [], {}


def read(relative):
    path = ROOT / relative
    FILES[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def value(name, alias, parts, *, scale=1, fmt='.2f', macro=True):
    if alias == 'test_verification':
        relative = 'report/test_verification.json'
    elif alias == 'data_analysis':
        relative = f'runs/{IDS["data"]}/analysis.json'
    elif alias.endswith('_run'):
        relative = f'runs/{IDS[alias[:-4]]}/run.json'
    else:
        relative = f'runs/{IDS[alias]}/metrics.json'
    if relative not in DATA:
        DATA[relative] = read(relative)
    data = DATA[relative]
    for part in parts:
        data = data[part]
    assert isinstance(data, (int, float)) and np.isfinite(data), (name, parts)
    record = dict(name=name, kind='copied', file=relative,
                  pointer='/' + '/'.join(map(str, parts)), raw=data,
                  scale=scale, format=fmt, display=format(data * scale, fmt), macro=macro)
    RECORDS.append(record)
    return data


def series(alias, parts, name):
    relative = f'runs/{IDS[alias]}/metrics.json'
    if relative not in DATA:
        DATA[relative] = read(relative)
    data = DATA[relative]
    for part in parts:
        data = data[part]
    return np.array([value(f'{name}{i}', alias, parts + [i], macro=False)
                     for i in range(len(data))])


def save(fig, name):
    target = HERE / 'figures'
    target.mkdir(exist_ok=True)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(target / f'{name}.{ext}', dpi=240, facecolor='white')
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(6.8, 2.2))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    def box(x, y, w, h, text, *, future=False, muted=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0.008',
                     linewidth=.8, edgecolor=GRAY if future or muted else 'black',
                     facecolor='white',
                     linestyle='--' if future or muted else '-'))
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=8, color=INK)
    def arrow(a, b, *, future=False, curve=0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9,
                     linewidth=.95, color=GRAY if future else INK,
                     linestyle='--' if future else '-', connectionstyle=f'arc3,rad={curve}'))
    box(.02, .64, .19, .24, 'Paired graph + query\n24 nodes / 32 edges')
    box(.27, .64, .17, .24, 'Grouped split\nrename + shuffle')
    box(.50, .64, .18, .24, 'Encode once: e\n100 atomic tokens')
    box(.27, .18, .17, .22, 'Initial state\nh0 = 0')
    box(.50, .18, .18, .22, 'Shared Transformer\none layer / loop')
    box(.77, .18, .21, .22, 'READOUT → 6 logits\nfixed exit at T')
    box(.77, .64, .21, .24, 'Future stopping policy\nnot trained/evaluated', future=True)
    box(.02, .18, .19, .22, 'Audit metadata only\ndepth / path / count', muted=True)
    for a,b in [((.22,.76),(.26,.76)),((.45,.76),(.49,.76)),
                ((.59,.63),(.59,.41)),((.45,.29),(.49,.29)),((.69,.29),(.76,.29))]: arrow(a,b)
    arrow((.54,.17),(.66,.17),curve=.35)
    arrow((.87,.41),(.87,.63),future=True)
    ax.text(.61,.52,'original input\nevery loop',ha='left',va='center',fontsize=7.4,color='black')
    ax.text(.59,.02,'same parameters each loop; no loop-index embedding',ha='center',fontsize=7.2,color=GRAY)
    ax.text(.115,.50,'excluded from\nmodel inputs',ha='center',va='center',fontsize=7.2,color=GRAY)
    fig.subplots_adjust(left=.005,right=.995,bottom=.02,top=.98)
    save(fig,'architecture')


def figures():
    architecture()
    fig, ax = plt.subplots(figsize=(6.8, 1.55), layout='constrained')
    for i, model in enumerate(('logistic','forest')):
        a = value(f'AuditPlot{i}', 'audit', ['nuisance',model,'accuracy'], macro=False)*100
        lo = value(f'AuditPlotLo{i}', 'audit', ['nuisance',model,'bootstrap_95',0], macro=False)*100
        hi = value(f'AuditPlotHi{i}', 'audit', ['nuisance',model,'bootstrap_95',1], macro=False)*100
        ax.errorbar(a,2-i,xerr=[[a-lo],[hi-a]],fmt='o',color=BLUE,capsize=3)
        ax.text(24,2-i,f'{a:.2f}% (95% group-bootstrap interval)',va='center',fontsize=8)
    oracle = value('OraclePlot','audit',['oracle_distractor_count','accuracy'],macro=False)*100
    ax.scatter([oracle],[0],marker='D',color=ORANGE,s=24)
    ax.text(72,0,f'{oracle:.0f}% deliberate leak',va='center',fontsize=8)
    ax.axvline(100/6,color=GRAY,linestyle='--',linewidth=.9)
    ax.set(yticks=[2,1,0],yticklabels=['Logistic regression','Random forest','Oracle count'],
           xlim=(0,105),ylim=(-.5,2.5),xlabel='Held-out depth classification accuracy (%)')
    save(fig,'audit')
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.25),layout='constrained',sharey=True)
    for ax, condition, title in zip(axes,('parallel','sequential'),('S3 composition','Latin-square left fold')):
        for depth,color,marker in zip(range(1,5),(BLUE,ORANGE,TEAL,PURPLE),('o','s','^','D')):
            values=series('core',['conditions',condition,'validation_id','accuracy_by_depth',str(depth)],f'Loop{condition}{depth}')
            assert len(values)==16
            ax.plot(range(1,17),values*100,color=color,marker=marker,markersize=2.5,label=f'k = {depth}')
        ax.axhline(100/6,color=GRAY,linestyle='--',linewidth=.8,label='uniform chance')
        ax.axvline(8,color=GRAY,linestyle=':',linewidth=.8)
        ax.set(title=title,xlabel='Forced recurrent loop',xticks=[1,4,8,12,16],ylim=(0,35))
    axes[0].set_ylabel('ID accuracy (%)')
    axes[1].legend(fontsize=7,ncol=2,loc='upper right')
    save(fig,'forced_loops')
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.1),layout='constrained')
    x=np.arange(2); width=.25
    for j,(key,label,color) in enumerate((('original','Original',BLUE),('query_relation','Changed query label',ORANGE))):
        vals=[value(f'BindAcc{j}{i}','binding',['checkpoints','final',split,key,'accuracy'],macro=False)*100
              for i,split in enumerate(('training','validation_id'))]
        axes[0].bar(x+(j-.5)*width,vals,width,label=label,color=color)
    axes[0].set(ylabel='Target accuracy (%)',xticks=x,xticklabels=['Train subset','ID subset'],ylim=(0,105))
    axes[0].legend(fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    for j,(key,label,color) in enumerate((('edge_order','Order',BLUE),('entity_names','Names',TEAL),('query_relation','Query edit',ORANGE))):
        vals=[value(f'BindAgree{j}{i}','binding',['checkpoints','final',split,key,'prediction_agreement'],macro=False)*100
              for i,split in enumerate(('training','validation_id'))]
        axes[1].bar(x+(j-1)*width,vals,width,label=label,color=color)
    axes[1].set(ylabel='Prediction agreement (%)',xticks=x,xticklabels=['Train subset','ID subset'],ylim=(0,105))
    axes[1].legend(fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3)
    save(fig,'binding')
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.45),layout='constrained')
    for arm,color in [('pointwise',BLUE),('edge',ORANGE)]:
        progress=DATA[f'runs/{IDS["local"]}/metrics.json']['arms'][arm]['progress']
        for field,style,label in [('validation_loss','-',f'{arm}: ID CE'),('loss','--',f'{arm}: minibatch CE')]:
            vals=[value(f'Learning{arm}{field}{i}','local',['arms',arm,'progress',i,field],macro=False) for i in range(len(progress))]
            axes[0].plot([p['step'] for p in progress],vals,style,color=color,label=label)
    axes[0].set(xlabel='Optimizer update',ylabel='Cross-entropy (nats)',ylim=(0,None))
    axes[0].legend(fontsize=6.4,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    for j,(split,label,color) in enumerate([('training','Train pool',BLUE),('validation_id','ID validation',ORANGE)]):
        vals=[value(f'Fit{arm}{role}{split}','local',['arms',arm,role,split,'accuracy_by_loop',7],macro=False)*100
              for arm in ('pointwise','edge') for role in ('selected','final')]
        axes[1].bar(np.arange(4)+(j-.5)*.34,vals,.34,color=color,label=label)
    constant=value('LocalConstantPlot','local',['arms','pointwise','constant_baseline','id_accuracy'],macro=False)*100
    axes[1].axhline(constant,color=GRAY,linestyle=':',linewidth=.9,label='training-selected constant (ID)')
    axes[1].set(ylabel='Accuracy at cap 8 (%)',xticks=range(4),xticklabels=['Pointwise\nselected','Pointwise\nfinal','Edge\nselected','Edge\nfinal'],ylim=(0,110))
    axes[1].tick_params(axis='x',labelsize=6.6)
    axes[1].legend(fontsize=6.4,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
    save(fig,'learning')


def numbers():
    value('TestPassed','test_verification',['tests_passed'],fmt='.0f')
    value('TestSkipped','test_verification',['tests_skipped'],fmt='.0f')
    value('TestWall','test_verification',['wall_seconds'],fmt='.3f')
    for condition,title in [('parallel','S'),('sequential','L')]:
        value(f'Overfit{title}','overfit',['conditions',condition,'train_accuracy'],scale=100)
        value(f'Overfit{title}Updates','overfit',['conditions',condition,'steps'],fmt='.0f')
    for c,letter in [('parallel','S'),('sequential','L')]:
        for role,label in [('selected','Selected'),('final','Final')]:
            for split,tag,index in [('training','Train',7),('validation_id','ID',7),('validation_id','IDLong',15)]:
                value(f'Core{letter}{label}{tag}','diagnostic',['conditions',c,role,split,'accuracy_by_loop',index],scale=100)
        for split,tag in [('training_accuracy_by_loop','Train'),('validation_id','ID')]:
            parts=['conditions',c,split] + ([] if tag=='Train' else ['accuracy_by_loop']) + [7]
            value(f'Data{letter}{tag}','data',parts,scale=100)
        value(f'Data{letter}Long','data',['conditions',c,'validation_id','accuracy_by_loop',15],scale=100)
        value(f'Data{letter}Constant','data_analysis',['conditions',c,'training_selected_constant_id_accuracy'],scale=100)
    for role,label in [('selected','Selected'),('final','Final')]:
        for split,tag in [('training','Train'),('validation_id','ID')]:
            key='selected_checkpoint_train_accuracy' if role=='selected' and split=='training' else 'final_checkpoint_train_accuracy' if split=='training' else 'final_checkpoint_validation_accuracy'
            parts=['conditions','parallel',key] if role=='final' or split=='training' else ['conditions','parallel','validation_id','accuracy_by_loop',7]
            value(f'Retrieval{label}{tag}','retrieval',parts,scale=100)
    value('ConstantID','retrieval',['conditions','parallel','constant_baseline','id_accuracy'],scale=100)
    value('LocalConstantID','local',['arms','pointwise','constant_baseline','id_accuracy'],scale=100)
    for arm,title in [('pointwise','Pointwise'),('edge','Edge')]:
        for role,label in [('selected','Selected'),('final','Final')]:
            for split,tag,index in [('training','Train',7),('validation_id','ID',7),('validation_id','IDLong',15)]:
                value(f'{title}{label}{tag}','local',['arms',arm,role,split,'accuracy_by_loop',index],scale=100)
        value(f'{title}Seconds','localcal',['arms',arm,'seconds_per_step'],fmt='.5f')
        value(f'{title}Throughput','localcal',['arms',arm,'examples_per_second'],fmt='.1f')
    value('CoreSeconds','calibration',['seconds_per_step'],fmt='.5f')
    value('CoreThroughput','calibration',['examples_per_second'],fmt='.1f')
    value('LocalWall','local_run',['wall_seconds'])
    value('LocalRSS','local_run',['peak_process_rss_mb'])
    for model,title in [('logistic','Log'),('forest','Forest')]:
        for field,suffix,parts in [('accuracy','Acc',[]),('bootstrap_95','Lo',[0]),('bootstrap_95','Hi',[1])]:
            value(f'Audit{title}{suffix}','audit',['nuisance',model,field]+parts,scale=100)
        value(f'Audit{title}P','audit',['nuisance',model,'permutation_p'])
    for split,tag in [('training','Train'),('validation_id','ID')]:
        for key,title in [('original','Original'),('query_relation','Query')]:
            value(f'Probe{tag}{title}','binding',['checkpoints','final',split,key,'accuracy'],scale=100)
        value(f'Probe{tag}Unchanged','binding',['checkpoints','final',split,'query_relation','prediction_agreement'],scale=100)
    by_name={r['name']:r for r in RECORDS}
    estimate=2000*(by_name['PointwiseSeconds']['raw']+by_name['EdgeSeconds']['raw'])
    RECORDS.append(dict(name='BudgetEstimate',kind='derived',file='',pointer='',raw=estimate,
                   scale=1,format='.1f',display=f'{estimate:.1f}',macro=True,
                   expression='2000 * (PointwiseSeconds + EdgeSeconds); cap-8 training only, not observed wall time'))


def build():
    for tool in ('pandoc','pdftoppm','pdfinfo','pdftotext'):
        if not shutil.which(tool): raise RuntimeError(f'Report build requires {tool}')
    config={'stage':'report_artifacts','seed':566,'training':{'dtype':'not applicable; copied source metrics'},
            'source_runs':IDS,'model_executions':0,'optimizer_updates':0}
    with Run(config, 'Build source-bound midterm figures and review PDF; no model inference', LEAD,
             f'{sys.executable} -m report.build', config_path='report/build.py') as run:
        run.record.update(device='cpu',interpretation='Report artifacts copy logged pilot evidence; no new model result.',
                          follow_ups='Inspect rendered pages and obtain author review; depths 7–12 stay sealed.')
        for alias,rid in IDS.items():
            relative=f'runs/{rid}/metrics.json'; DATA[relative]=read(relative)
        for relative in ('src/models/recurrent.py','src/models/local_binding.py','src/models/halting.py',
                         'src/data/encode.py','src/data/operators.py','configs/project_spec_v3.json',
                         f'runs/{IDS["audit"]}/config.yaml',f'runs/{IDS["calibration"]}/environment.json'):
            FILES[relative]=hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
        with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
                             'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
                             'xtick.labelsize':7,'ytick.labelsize':7,'legend.frameon':False,
                             'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.2}):
            numbers();figures()
        write_json(HERE/'values.json',RECORDS)
        with (HERE/'evidence.csv').open('w',newline='') as handle:
            fields=['name','kind','file','pointer','raw','scale','format','display','macro']
            writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore',lineterminator='\n');writer.writeheader();writer.writerows(RECORDS)
        (HERE/'values.tex').write_text('% Generated from retained metrics by report/build.py\n' + ''.join(
            '\\newcommand{\\'+r['name']+'}{'+r['display']+'}\n' for r in RECORDS if r['macro']))
        sources={}
        for name in ('build.py','check.py','render.py','style.css','midterm.tex','references.bib','architecture.mmd','test_verification.json'):
            relative=f'report/{name}';sources[relative]=hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
            destination=run.path/'source'/relative;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/relative,destination)
        manifest={'files':FILES,'report_source_files':sources,'source_runs':IDS,'base_commit':run.record['commit_sha'],
                  'author_review':'pending; automated source/format checks are not human verification',
                  'model_executions':0,'optimizer_updates':0,'numeric_source':'retained JSON files, no model or data generation'}
        write_json(HERE/'source_manifest.json',manifest)
        run.record['report_source_files']=sources
        build_dir=HERE/'.build';build_dir.mkdir(exist_ok=True)
        with (build_dir/'render-output.txt').open('w') as log:
            subprocess.run([sys.executable,'-m','report.render'],cwd=ROOT,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        previews=build_dir/'preview';previews.mkdir(exist_ok=True)
        for old in previews.glob('page-*.png'):old.unlink()
        subprocess.run(['pdftoppm','-scale-to','1500','-png',str(HERE/'midterm.pdf'),str(previews/'page')],check=True)
        from report.check import check
        run.metrics.update(check(),model_executions=0,optimizer_updates=0,source_run_count=len(IDS),
                           source_files_sha256=FILES,report_pdf_sha256=hashlib.sha256((HERE/'midterm.pdf').read_bytes()).hexdigest())
        write_json(HERE/'build_record.json',{'run_id':run.run_id,'command':run.record['command'],
                   'report_pdf_sha256':run.metrics['report_pdf_sha256'],'model_executions':0,
                   'review_status':'automated checks complete; visual and author review tracked in notes'})
        print('Report build logged:',run.run_id)


if __name__ == '__main__':
    build()
