"""Poster-overview assets sized for a 16 x 10 inch canvas; logged JSON and frozen tables only, never a model.

Outputs go to poster/overview/, separate from poster/figures/, so `scripts.final_figures` cannot overwrite them.
Place each PDF/SVG at 100% on a 16 x 10 inch (PowerPoint) or 1152 x 720 point (Keynote) canvas: point sizes then
match canvas points. On a 14-inch MacBook Pro the canvas shows about 11.9 inches wide, so canvas points shrink ~0.74x.
"""
import csv
import json
import math
from pathlib import Path
import sys

from scripts.final_figures import BLUE,ORANGE,INK,GRAY,IDS,Evidence,sha
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,FancyArrowPatch,FancyBboxPatch
import numpy as np

from src.data.operators import TABLES,table_hash
from src.runtime import ROOT,LEAD,Run,write_json

CHART_MIN_PT=20
DIAGRAM_MIN_PT=18
# Text must stay this far from the page edge: Linux CI (matplotlib 3.11) renders text slightly larger than macOS.
EDGE_MARGIN_IN=.12
CHART_NAME='overview_graph_result'
STYLE={'font.family':'DejaVu Sans','font.size':20,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':GRAY}


def require_min_font(fig,name,minimum):
    """Reject visible text below the overview minimum, or closer than EDGE_MARGIN_IN to the page edge."""
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox;margin=EDGE_MARGIN_IN*fig.dpi
    for text in fig.findobj(match=matplotlib.text.Text):
        if not (text.get_visible() and text.get_text()):continue
        if text.get_fontsize()<minimum:raise ValueError(f'Text in {name} is smaller than {minimum} pt: {text.get_text()!r}')
        box=text.get_window_extent(renderer)
        if box.x0<margin or box.y0<margin or box.x1>bounds.width-margin or box.y1>bounds.height-margin:
            raise ValueError(f'Text in {name} is within {EDGE_MARGIN_IN} in from the page edge: {text.get_text()!r}')


def export(fig,name,out,minimum):
    require_min_font(fig,name,minimum)
    for ext in ('png','pdf','svg'):
        path=out/f'{name}.{ext}';fig.savefig(path,dpi=250,facecolor='white',transparent=False)
        if ext=='svg':path.write_text('\n'.join(x.rstrip() for x in path.read_text().splitlines())+'\n')
    size=[float(x) for x in fig.get_size_inches()];plt.close(fig)
    return dict(name=name,inches=size,min_font_pt=minimum)


def overview_chart(e,out):
    """Figure 01 data, without built-in title/footnote; the poster text carries run, n and caveats."""
    train=[];valid=[];base=[]
    for condition in ('parallel','sequential'):
        for role in ('selected','final'):
            a=('conditions',condition,role,'train');b=('conditions',condition,role,'validation_id')
            train.append(e.accuracy(CHART_NAME,f'{condition} {role} train','graph',a+('loops','8','accuracy'),a+('loops','8','correct'),a+('examples',)))
            valid.append(e.accuracy(CHART_NAME,f'{condition} {role} validation','graph',b+('loops','8','accuracy'),b+('loops','8','correct'),b+('examples',)))
            base.append(e.number(CHART_NAME,f'{condition} {role} training-majority accuracy','graph',b+('constant_accuracy',)))
    fig,ax=plt.subplots(figsize=(9.4,4.6),layout='constrained')
    fig.get_layout_engine().set(w_pad=.18,h_pad=.18)
    ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_color(GRAY)
    ax.grid(axis='y',color='#DDDFE1',linewidth=.8);ax.set_axisbelow(True)
    x=np.arange(4);width=.36
    for xs,values,color,hatch,label in ((x-width/2,train,'#C9CDD1','//','Training'),(x+width/2,valid,BLUE,'','Held-out ID validation')):
        bars=ax.bar(xs,np.array(values)*100,width,color=color,edgecolor=INK,linewidth=1,hatch=hatch,label=label)
        for bar,v in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,v*100+2.5,f'{v*100:.0f}',ha='center',fontsize=CHART_MIN_PT,
                color=INK,fontweight='bold' if color==BLUE else 'normal',bbox=dict(facecolor='white',edgecolor='none',pad=.3))
    for i,v in enumerate(base):
        ax.hlines(v*100,i-.40,i+.40,color=ORANGE,linestyle=':',linewidth=3,label='Constant-class baseline' if i==0 else None)
    ax.set_xticks(x,['S3\nselected','S3\nfinal','Latin\nselected','Latin\nfinal'])
    ax.tick_params(labelsize=22,color=GRAY,length=0,pad=8)
    ax.set_ylim(0,112);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel('Accuracy (%)',fontsize=22)
    handles,labels=ax.get_legend_handles_labels();order=[labels.index(x) for x in ('Training','Held-out ID validation','Constant-class baseline')]
    fig.legend([handles[i] for i in order],[labels[i] for i in order],loc='outside upper left',ncol=2,frameon=False,fontsize=CHART_MIN_PT,
        handlelength=1.6,columnspacing=1.2)
    return export(fig,CHART_NAME,out,CHART_MIN_PT)


def operator_example_values():
    """Worked example from the frozen v3 tables: left fold (the gold rule) versus right grouping."""
    a,b,c=1,2,4;values={}
    for name in ('parallel','sequential'):
        T=TABLES[name]
        values[name]=dict(first=T[a][b],left=T[T[a][b]][c],inner=T[b][c],right=T[a][T[b][c]])
    if values['parallel']['left']!=values['parallel']['right'] or values['sequential']['left']==values['sequential']['right']:
        raise ValueError('Worked example no longer contrasts associative and non-associative grouping')
    return values


def operator_example(out):
    v=operator_example_values()
    fig,ax=plt.subplots(figsize=(5.5,4.2));fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,5.5),ylim=(0,4.2));ax.axis('off')
    pos={'s':(.45,3.25),'a':(1.98,3.25),'b':(3.51,3.25),'t':(5.04,3.25),'u':(1.98,2.42),'v':(3.51,2.42)}
    for start,end,label,main in (('s','a',1,True),('a','b',2,True),('b','t',4,True),('s','u',5,False),('u','v',0,False)):
        p,q=pos[start],pos[end]
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=20,shrinkA=20,shrinkB=20,
            linewidth=3 if main else 1.6,color=INK if main else GRAY,linestyle='-' if main else '--'))
        mx,my=(p[0]+q[0])/2,(p[1]+q[1])/2
        dx,dy=(0,.27) if main else ((-.36,-.12) if start=='s' else (0,.22))
        ax.text(mx+dx,my+dy,str(label),ha='center',va='center',fontsize=22,color=INK if main else GRAY,fontweight='bold' if main else 'normal')
    for node,(x,y) in pos.items():
        ax.add_patch(Circle((x,y),.27,facecolor='white',edgecolor=INK,linewidth=1.6))
        ax.text(x,y,node,ha='center',va='center',fontsize=22)
    ax.text(2.75,3.93,'Query: relation from s to t?',ha='center',va='center',fontsize=DIAGRAM_MIN_PT)
    rows=(('S3',BLUE,v['parallel'],'same'),('Latin',ORANGE,v['sequential'],'differs'))
    for x,label in ((.16,'Rule'),(1.0,'(1·2)·4 gold'),(2.85,'1·(2·4)')):ax.text(x,1.82,label,fontsize=DIAGRAM_MIN_PT,color=GRAY,va='center')
    for y,(name,color,r,verdict) in zip((1.42,1.04),rows):
        ax.text(.16,y,name,fontsize=20,fontweight='bold',color=color,va='center')
        ax.text(1.0,y,f'= {r["left"]}',fontsize=20,va='center')
        ax.text(2.85,y,f'= {r["right"]}',fontsize=20,va='center')
        ax.text(4.1,y,verdict,fontsize=20,color=color,va='center',fontweight='bold')
    ax.text(.16,.16,'Illustrative only. Gold path highlighted\nfor explanation; never a model input.',fontsize=DIAGRAM_MIN_PT,color=GRAY,va='bottom',linespacing=1.15)
    result=export(fig,'operator_example',out,DIAGRAM_MIN_PT);result['values']=v
    result['table_sha256']={name:table_hash(TABLES[name]) for name in ('parallel','sequential')};return result


def model_sketch(out):
    fig,ax=plt.subplots(figsize=(8.0,2.6));fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,8.0),ylim=(0,2.6));ax.axis('off')
    def box(x,y,w,h,lines):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.08',linewidth=1.8,edgecolor=INK,facecolor='white'))
        ax.text(x+w/2,y+h/2,lines,ha='center',va='center',fontsize=20,color=INK,linespacing=1.2)
    def arrow(p,q,**kw):ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=20,linewidth=2.2,color=INK,**kw))
    def note(x,lines,**kw):ax.text(x,.64,lines,ha='center',va='center',fontsize=DIAGRAM_MIN_PT,color=GRAY,linespacing=1.15,**kw)
    box(.14,1.48,2.6,1.0,'32 edge records\n+ 1 query record')
    box(3.08,1.48,2.6,1.0,'Shared\nTransformer layer')
    box(6.02,1.48,1.8,1.0,'Query state\n→ 6 classes')
    arrow((2.76,1.98),(3.06,1.98));arrow((5.70,1.98),(6.0,1.98))
    arrow((3.78,1.46),(4.98,1.46),connectionstyle='arc3,rad=.6')
    note(1.44,'endpoint-match\nflags supplied\n(binding given)')
    note(4.38,'same weights;\ninput re-injected\nevery loop')
    note(6.92,'learned\nstopping:\nnot trained',style='italic')
    return export(fig,'model_sketch',out,DIAGRAM_MIN_PT)


def build_assets(out,e=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);e=e or Evidence()
    with plt.rc_context(STYLE):assets=[overview_chart(e,out),operator_example(out),model_sketch(out)]
    with (out/'evidence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['figure','series','file','pointer','kind','value','formula'],lineterminator='\n')
        w.writeheader();w.writerows(e.records)
    (out/'README.md').write_text(README)
    outputs={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='source_manifest.json'}
    manifest=dict(builder_sha256=sha(__file__),figure_source_ids={'graph':IDS['graph']},source_files=e.sources,
        assets=assets,outputs=outputs,record_count=len(e.records),model_executions=0,
        placement='100% scale on a 16 x 10 inch / 1152 x 720 pt canvas',
        limitations=['one neural seed','validation is tuning data','no halting evaluation','no OOD 7-12','human review pending'])
    for relative,value in e.sources.items():
        if sha(e.root/relative)!=value:raise RuntimeError('Source changed during build')
    write_json(out/'source_manifest.json',manifest);return manifest


def check(root=ROOT,out=None):
    root=Path(root);out=Path(out or root/'poster/overview');m=json.loads((out/'source_manifest.json').read_text())
    if sha(Path(__file__))!=m['builder_sha256']:raise ValueError('Builder changed since export')
    if b'\r' in (out/'evidence.csv').read_bytes():raise ValueError('Evidence CSV must use LF line endings')
    for relative,value in m['source_files'].items():
        if sha(root/relative)!=value:raise ValueError('Figure source changed')
    for name,value in m['outputs'].items():
        if sha(out/name)!=value:raise ValueError(f'Generated output changed: {name}')
    count=0
    with (out/'evidence.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            value=json.loads((root/row['file']).read_text())
            for part in row['pointer'].strip('/').split('/'):value=value[int(part)] if isinstance(value,list) else value[part]
            if not math.isclose(float(row['value']),value,abs_tol=1e-12):raise ValueError('Source pointer/value mismatch')
            count+=1
    if count!=m['record_count']:raise ValueError('Evidence count mismatch')
    example=next(a for a in m['assets'] if a['name']=='operator_example')
    if example['values']!=operator_example_values():raise ValueError('Worked example differs from frozen tables')
    print(f'PASS: {len(m["assets"])} overview assets, {count} source-bound values; hashes and worked example verified. No model execution.')


README='''# Poster overview assets

Sized for the single-page overview, separate from the full-screen gallery in `../figures/`. Rebuild with
`python3 -m scripts.poster_assets`; verify with `python3 -m scripts.poster_assets --check`. Zero model executions.

**Placement.** Insert each PDF (or SVG) at 100% on a 16 x 10 inch canvas (PowerPoint) or a 1152 x 720 pt slide
(Keynote). Do not shrink them: the chart's smallest text is 20 pt and the diagrams' is 18 pt in canvas points. On the
14-inch MacBook Pro the canvas displays about 11.9 inches wide, so 20 canvas pt appear as roughly 15 pt.

## overview_graph_result (9.4 x 4.6 in)
Run 037 data, identical source pointers to gallery Figure 01, without its built-in title and footnote. The poster text
must carry: run 037, one seed, cap 8, train n=1,200 and ID validation n=400 at depths 1-4, supplied endpoint binding,
selected (step 250) versus final (step 2,000) roles, and the failed full-depth input audit. Bar labels are rounded to
whole percentages; exact values are in `evidence.csv`. Dotted lines: constant-class baseline chosen from training labels.

## operator_example (5.5 x 4.2 in)
Hand-specified schematic, not a generated puzzle or a measured result. Values come from the frozen v3 tables in
`src/data/operators.py` and match `report/illustrative_example.json`. The gold answer is the left fold (1·2)·4. S3 gives
3 under either grouping (associative); the Latin rule gives 4 versus 5. This shows non-associativity; it is not a loop
lower bound.

## model_sketch (8.0 x 2.6 in)
The structured model behind run 037 (and 033/034): 32 edge records plus one query record, with four supplied
endpoint-match flags per edge, one shared Transformer layer repeated with the encoded input re-injected and no
loop-index embedding, and a six-class readout from the query state. Learned stopping was never trained. The original
atomic 100-token model is drawn separately in `report/figures/architecture.svg`; do not mix the two.
'''


def main():
    if '--check' in sys.argv:check();return
    out=ROOT/'poster/overview'
    config=dict(stage='poster_overview_build',seed=None,source_runs={'graph':IDS['graph']},output='poster/overview')
    with Run(config,'Build poster-overview chart and diagrams',LEAD,sys.executable+' -m scripts.poster_assets',member=LEAD) as run:
        manifest=build_assets(out)
        run.metrics.update(asset_count=len(manifest['assets']),evidence_values=manifest['record_count'],source_files=manifest['source_files'],
            output_manifest='poster/overview/source_manifest.json',output_manifest_sha256=sha(out/'source_manifest.json'),
            model_executions=0,new_model_predictions=0)
        run.record.update(device='cpu',dtype='JSON/Matplotlib',interpretation='Re-presentation of existing run 037 values and frozen operator tables at poster size; no new scientific result.',
            follow_ups='Place at 100% on the 16 x 10 canvas; check group readability on the 14-inch MacBook Pro.')
    check();print('Build run:',run.run_id)


if __name__=='__main__':main()
