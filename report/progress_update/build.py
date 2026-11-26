"""Render the post-midterm progress update; every number is filled from logged run metrics. No model execution.

python3 -m report.progress_update.build      -> progress_update.pdf + values.json (exactly 2 Letter pages)
"""
import json
from pathlib import Path
import re
import sys

import yaml

from scripts.final_figures import BLUE,GRAY,INK,ORANGE,Evidence,sha
from src.runtime import ROOT,LEAD,Run,write_json

HERE=Path(__file__).resolve().parent
ASSETS=ROOT/'poster/overview'
RUNS=dict(midterm='20261024-213605-a0d7347c',serialization='20261116-234225-0c2c9075',query='20261117-000350-f55e8602',
    multi='20261117-110723-60d6b0a7',readout='20261118-104512-3c19de3c',structured='20261118-202943-68fbf2ce',
    retrieval='20261118-210158-b3642ee4',audit='20261119-121842-6ff8f7dd',graph='20261120-121102-80d334cb',
    unmasked='20261121-195422-885e9313',masked='20261124-121455-5cfff76c',sequence='20261124-122911-08e5cf20')

pct=lambda v:f'{v*100:.2f}%'  # two decimals: matches results.md and the poster plan
count=lambda v:f'{round(v):,}'
C=('conditions',)
# key -> (alias, pointer, formatter, transform)
VALUES={
    'mt_s3_train':('midterm',C+('parallel','final','training','accuracy_by_loop',7),pct),
    'mt_lat_train':('midterm',C+('sequential','final','training','accuracy_by_loop',7),pct),
    'mt_s3_id':('midterm',C+('parallel','final','validation_id','accuracy_by_loop',7),pct),
    'mt_lat_id':('midterm',C+('sequential','final','validation_id','accuracy_by_loop',7),pct),
    'q_fixed':('query',('arms','fixed','pools','selection','unchanged_predictions'),count),
    'q_fixed_n':('query',('arms','fixed','pools','selection','examples'),count),
    'q_aug':('query',('arms','augmented','pools','selection','unchanged_predictions'),count),
    'q_aug_n':('query',('arms','augmented','pools','selection','examples'),count),
    'r_orig':('retrieval',('views','original','both_correct'),count),
    'r_orig_n':('retrieval',('views','original','families'),count),
    'aud_log':('audit',('screens','all_depths','logistic','accuracy'),pct),
    'aud_multi_log':('audit',('screens','multi_edge','logistic','accuracy'),pct),
    'c_s3_final_train':('graph',C+('parallel','final','train','loops','8','accuracy'),pct),
    'c_lat_final_train':('graph',C+('sequential','final','train','loops','8','accuracy'),pct),
    'c_s3_final_id':('graph',C+('parallel','final','validation_id','loops','8','accuracy'),pct),
    'c_lat_final_id':('graph',C+('sequential','final','validation_id','loops','8','accuracy'),pct),
    'c_s3_const':('graph',C+('parallel','final','validation_id','constant_accuracy'),pct),
    'c_lat_const':('graph',C+('sequential','final','validation_id','constant_accuracy'),pct),
    'c_s3_k1':('graph',C+('parallel','final','validation_id','by_depth','1','loops','8','correct'),count),
    'c_k1_n':('graph',C+('parallel','final','validation_id','by_depth','1','examples'),count),
    'u_correct':('unmasked',C+('parallel','overfit','train_accuracy'),count,('times',C+('parallel','overfit','examples'))),
    'u_n':('unmasked',C+('parallel','overfit','examples'),count),
    'm_s3':('masked',C+('parallel','overfit','train_accuracy'),count,('times',C+('parallel','overfit','examples'))),
    'm_n':('masked',C+('parallel','overfit','examples'),count),
    'm_steps':('masked',C+('parallel','overfit','steps'),count),
    's_s3_id':('sequence',C+('parallel','selected','selection','accuracy_by_loop',7),pct),
    's_s3_const':('sequence',C+('parallel','selected','selection','constant_accuracy'),pct),
    's_lat_id':('sequence',C+('sequential','selected','selection','accuracy_by_loop',7),pct),
    's_lat_const':('sequence',C+('sequential','selected','selection','constant_accuracy'),pct),
}
# Every pass/fail word in the text is checked against the recorded gate.
GATES=[('serialization',('retrieval_gate_passed',),False),('multi',('retrieval_gate_passed',),False),
    ('readout',('candidate_gate_passed',),False),('structured',('candidate_gate_passed',),True),
    ('retrieval',('confirmation_gate_passed',),True),('audit',('gate','all_depths_passed'),False),
    ('audit',('gate','multi_edge_passed'),True),('graph',('candidate_gate_passed',),False),
    ('unmasked',('preparation_gate_passed',),False),('masked',('preparation_gate_passed',),True),
    ('sequence',('learning_gate_by_condition','parallel'),False),('sequence',('learning_gate_by_condition','sequential'),False)]


def fill(e,template):
    values={}
    for key,spec in VALUES.items():
        alias,path,fmt=spec[:3];v=e.number('progress_update',key,alias,path)
        if len(spec)==4:
            v=v*e.number('progress_update',key+' denominator',alias,spec[3][1])
            if abs(v-round(v))>1e-6:raise ValueError(f'{key}: derived count is not an integer')
        values[key]=dict(text=fmt(v),value=v,run=RUNS[alias],pointer='/'+'/'.join(map(str,path)))
    for alias,path,expected in GATES:
        x=e.read(alias)
        for part in path:x=x[part]
        if x is not expected:raise ValueError(f'Gate claim mismatch: {alias} {path} is {x}')
    config=yaml.safe_load((e.root/f'runs/{RUNS["structured"]}/config.yaml').read_text())
    depths={k:config['data'][k] for k in ('train_depths','validation_depths')}
    if depths!={'train_depths':[1],'validation_depths':[1]}:raise ValueError(f'033 is described as depth-one only, config says {depths}')
    used=set(re.findall(r'\{\{(\w+)\}\}',template))
    if used!=set(values):raise ValueError(f'Template/value mismatch: {sorted(used^set(values))}')
    return re.sub(r'\{\{(\w+)\}\}',lambda m:values[m.group(1)]['text'],template),values


def graph_chart(e,out):
    """Run 037 chart sized for the page (7.1 in text width), same source pointers as gallery Figure 01."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    train=[];valid=[];base=[]
    for condition in ('parallel','sequential'):
        for role in ('selected','final'):
            a=C+(condition,role,'train');b=C+(condition,role,'validation_id')
            train.append(e.accuracy('graph_037',f'{condition} {role} train','graph',a+('loops','8','accuracy'),a+('loops','8','correct'),a+('examples',)))
            valid.append(e.accuracy('graph_037',f'{condition} {role} validation','graph',b+('loops','8','accuracy'),b+('loops','8','correct'),b+('examples',)))
            base.append(e.number('graph_037',f'{condition} {role} constant','graph',b+('constant_accuracy',)))
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8.5,'axes.edgecolor':GRAY,'text.color':INK,'axes.labelcolor':INK}):
        fig,ax=plt.subplots(figsize=(7.1,2.25),layout='constrained')
        x=np.arange(4);w=.34
        for xs,vals,color,hatch,label in ((x-w/2,train,'#C9CDD1','//','Training'),(x+w/2,valid,BLUE,'','Held-out ID validation')):
            bars=ax.bar(xs,np.array(vals)*100,w,color=color,edgecolor=INK,linewidth=.6,hatch=hatch,label=label)
            for bar,v in zip(bars,vals):ax.text(bar.get_x()+w/2,v*100+2,f'{v*100:.0f}',ha='center',va='bottom',fontsize=8,fontweight='bold' if color==BLUE else 'normal')
        for i,v in enumerate(base):ax.hlines(v*100,i-.4,i+.4,color=ORANGE,linestyle=':',linewidth=1.8,label='Constant-class baseline' if i==0 else None)
        ax.set_xticks(x,['S3 selected','S3 final','Latin selected','Latin final']);ax.tick_params(length=0,labelsize=8.5)
        ax.set_ylim(0,108);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel('Accuracy (%)')
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E3E5E7',linewidth=.6);ax.set_axisbelow(True)
        h,l=ax.get_legend_handles_labels();order=[l.index(k) for k in ('Training','Held-out ID validation','Constant-class baseline')]
        fig.legend([h[i] for i in order],[l[i] for i in order],ncol=3,frameon=False,loc='outside upper left',fontsize=8,handlelength=1.6,columnspacing=1.4)
        fig.savefig(out,dpi=300,facecolor='white');plt.close(fig)
    from PIL import Image
    Image.open(out).convert('RGB').save(out,dpi=(300,300))  # no alpha channel: avoids viewer-dependent tinting


def render(html,out):
    cache=Path(sys.prefix)/'pkgs'
    for candidate in sorted(cache.glob('tinycss2-*/site-packages'),reverse=True):
        if (candidate/'tinycss2/color5.py').is_file():sys.path.insert(0,str(candidate));break
    from weasyprint import HTML
    document=HTML(string=html,base_url=str(HERE)+'/').render()
    if len(document.pages)!=2:raise ValueError(f'Update must be exactly 2 pages, got {len(document.pages)}')
    document.write_pdf(out);return len(document.pages)


def main():
    config=dict(stage='progress_update_build',seed=None,source_runs=RUNS,output='report/progress_update/progress_update.pdf')
    with Run(config,'Build post-midterm progress update for TA feedback',LEAD,sys.executable+' -m report.progress_update.build',member=LEAD) as run:
        e=Evidence(ids=RUNS);html,values=fill(e,(HERE/'update.html').read_text());graph_chart(e,HERE/'graph_037.png')
        pages=render(html,HERE/'progress_update.pdf')
        write_json(HERE/'values.json',dict(values=values,gates=[dict(run=RUNS[a],pointer='/'+'/'.join(p),expected=x) for a,p,x in GATES],
            images={'poster/overview/operator_example.png':sha(ASSETS/'operator_example.png'),'report/progress_update/graph_037.png':sha(HERE/'graph_037.png')},source_files=e.sources,
            template_sha256=sha(HERE/'update.html'),builder_sha256=sha(__file__),pdf_sha256=sha(HERE/'progress_update.pdf'),pages=pages,model_executions=0))
        run.metrics.update(pages=pages,filled_values=len(values),gate_claims=len(GATES),pdf_sha256=sha(HERE/'progress_update.pdf'),model_executions=0,new_model_predictions=0)
        run.record.update(device='cpu',dtype='JSON/WeasyPrint',interpretation='Summary of existing logged results for TA feedback; no new scientific result.',
            follow_ups='Sohail reviews wording and sends with the midterm PDF; team review of claims.')
    print(f'PASS: {pages} pages, {len(values)} values filled from logged runs, {len(GATES)} gate claims checked. Build run: {run.run_id}')


if __name__=='__main__':main()
