"""Final report build: paper-style figures and number macros from retained run files, then the PDF.

No model is loaded or executed. Every number in report/final/final_report.tex is either a macro written here from a
JSON pointer into a retained run file (recorded in report/final/evidence.csv), a value derived here from the frozen
operator tables, or a structural constant on the allowlist in `NUMBER_ALLOWLIST` (for example 24 nodes, 32 edges).

python3 -m scripts.final_report           -> figures, values.tex, evidence.csv, manifest, PDF (tectonic) + run record
python3 -m scripts.final_report --check   -> verify values against sources, figure hashes, and the number lint
"""
import csv
from decimal import Decimal,ROUND_HALF_UP
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'csci566-final-report-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,FancyArrowPatch,Rectangle

from scripts.final_figures import Evidence,sha
from src.data.operators import TABLES,properties
from src.runtime import ROOT,LEAD,Run,write_json

OUT=ROOT/'report/final'
FIG=OUT/'figures'
TEX=OUT/'final_report.tex'
SUBMISSION=OUT/'CSCI566_Final_Report_Group46.pdf'   # the file uploaded to Gradescope; identical bytes to final_report.pdf

RUNS=dict(
    audit='20261024-223415-34ca3a84',      # A  repaired generator audit (atomic inputs)
    overfit='20261024-225005-6b4b2551',    # B  64-example overfit, both rules
    pilot='20261021-000948-0b8e5e48',      # C  first mixed-depth pilot (original model)
    replay='20261024-213605-a0d7347c',     # D  selected/final replay of C
    data10k='20261026-201158-5295f871',    # E  10,000-example pool
    depth1='20261026-211304-27430798',     # F  depth-one retrieval (original model)
    probe='20261103-131355-6ce73048',      # G  depth-one input-binding probe
    local='20261103-175655-7c556da4',      # H  matched local-binding pilot (022)
    calib='20261020-234554-3b19a205',      # J  original model MPS timing
    serial='20261116-234225-0c2c9075',     # 025
    query='20261117-000350-f55e8602',      # 026
    multi='20261117-110723-60d6b0a7',      # 029
    readout='20261118-104512-3c19de3c',    # 031
    struct='20261118-202943-68fbf2ce',     # 033
    retrieval='20261118-210158-b3642ee4',  # 034
    saudit='20261119-121842-6ff8f7dd',     # 035
    graph='20261120-121102-80d334cb',      # 037
    unmasked='20261121-195422-885e9313',   # 038 (failed run status by design)
    masked='20261124-121455-5cfff76c',     # 039
    sequence='20261124-122911-08e5cf20')   # 040
DEPTH_JSON='poster/depth/depth_037.json'
EXAMPLE_JSON='report/final/worked_example.json'
COND={'parallel':'$S_3$','sequential':'Latin'}
LET={'parallel':'S','sequential':'L'}

BLUE,ORANGE,INK,GRAY,LIGHT,GREEN='#0072B2','#B84A0E','#20242A','#6B7075','#D9DCDF','#009E73'
WIDTH=6.5   # text width in inches (letter, 1 in margins)
STYLE={'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
    'legend.fontsize':7.2,'pdf.fonttype':42,'axes.edgecolor':GRAY,'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'lines.linewidth':1.4,
    'lines.markersize':4,'legend.frameon':False,'savefig.dpi':300}

# Numbers that may appear in the manuscript without a macro: structural constants of the task/protocol and dates.
NUMBER_ALLOWLIST={'0','1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16','24','32','33','64','100','128','512',
    '200','250','300','400','600','800','1000','1050','1200','2000','2400','8000','252','36','216','90','566','2016','2019','2020',
    '2021','2022','2023','2024','2025','2026','1980','566','46',   # 46: course group number
    '0.01','0.1','20','16.7','95','10000',
    # run numbers used as names
    '022','025','026','029','031','033','034','035','037','038','039','040'}


def pct(x):
    # Snap float32 storage noise (0.1775 stored as 0.17749999...) before half-up rounding to one decimal.
    return str(Decimal(repr(round(100*x,5))).quantize(Decimal('0.1'),rounding=ROUND_HALF_UP))


class Values:
    """Macros bound to retained files. Each entry keeps file, pointer, raw value and display."""
    def __init__(self,e):self.e=e;self.rows=[];self.names=set()

    def _add(self,name,raw,display,file,pointer,kind='copied',formula=''):
        if not re.fullmatch(r'[A-Za-z]+',name) or name in self.names:raise ValueError(f'Bad or duplicate macro {name}')
        self.names.add(name);self.rows.append(dict(name=name,kind=kind,file=file,pointer=pointer,raw=raw,display=display,formula=formula))
        return raw

    def get(self,alias,path):
        e=self.e;x=e.read(alias)
        for part in path:x=x[part]
        return x

    def num(self,name,alias,path,fmt='{:,.0f}',scale=1):
        x=self.get(alias,path)
        if type(x) not in (int,float) or not math.isfinite(x):raise ValueError(f'{name}: not a finite number')
        return self._add(name,x,fmt.format(x*scale),f'runs/{RUNS[alias]}/metrics.json','/'+'/'.join(map(str,path)))

    def pc(self,name,alias,path):
        x=self.get(alias,path)
        if type(x) not in (int,float) or not 0<=x<=1:raise ValueError(f'{name}: not a proportion')
        return self._add(name,x,pct(x),f'runs/{RUNS[alias]}/metrics.json','/'+'/'.join(map(str,path)),formula='100*x, half-up to 0.1')

    def frac(self,name,alias,cpath,npath,ppath=None):
        """Two macros: <name>Count = 'c/n' and <name> = percent; checks the logged proportion when given."""
        c=self.get(alias,cpath);n=self.get(alias,npath)
        if ppath is not None and not math.isclose(self.get(alias,ppath),c/n,abs_tol=1e-7):raise ValueError(f'{name}: proportion mismatch')
        f=f'runs/{RUNS[alias]}/metrics.json'
        self._add(name+'Count',[c,n],f'{c:,}/{n:,}',f,'/'+'/'.join(map(str,cpath))+' over /'+'/'.join(map(str,npath)))
        return self._add(name,c/n,pct(c/n),f,'/'+'/'.join(map(str,cpath))+' over /'+'/'.join(map(str,npath)),kind='derived',formula='100*correct/total, half-up to 0.1')

    def file(self,name,relpath,path,fmt=None,percent=False):
        x=json.loads((ROOT/relpath).read_text())
        for part in path:x=x[part]
        self.e.sources[relpath]=sha(ROOT/relpath)
        return self._add(name,x,pct(x) if percent else (fmt.format(x) if fmt else str(x)),relpath,'/'+'/'.join(map(str,path)))

    def derived(self,name,value,display,formula):
        return self._add(name,value,display,'src/data/operators.py','TABLES',kind='derived',formula=formula)

    def tex(self):
        return '% Generated by scripts/final_report.py from retained run files; do not edit.\n'+''.join(
            f'\\newcommand{{\\{r["name"]}}}{{{r["display"]}}}\n' for r in self.rows)


def bind(v):
    """All manuscript numbers. Grouped by experiment, in reading order."""
    # Operator tables (derived, frozen).
    for c,name in (('parallel','S'),('sequential','L'),('sub','Sub'),('add','Add')):
        p=properties(TABLES[c]);v.derived(f'Assoc{name}',p['associativity_failures'],str(p['associativity_failures']),f'properties(TABLES["{c}"])["associativity_failures"] over 216 triples')
    # Generator audit A (atomic inputs) and structured audit 035.
    for m in ('logistic','forest'):
        k=m.capitalize()
        v.pc(f'Audit{k}','audit',['nuisance',m,'accuracy']);v.pc(f'Audit{k}Lo','audit',['nuisance',m,'bootstrap_95',0]);v.pc(f'Audit{k}Hi','audit',['nuisance',m,'bootstrap_95',1])
        v.num(f'Audit{k}P','audit',['nuisance',m,'permutation_p'],'{:.2f}')
        for scr,s in (('all_depths','All'),('multi_edge','Multi')):
            v.pc(f'SAudit{s}{k}','saudit',['screens',scr,m,'accuracy']);v.pc(f'SAudit{s}{k}Lo','saudit',['screens',scr,m,'bootstrap_95',0]);v.pc(f'SAudit{s}{k}Hi','saudit',['screens',scr,m,'bootstrap_95',1])
            v.num(f'SAudit{s}{k}P','saudit',['screens',scr,m,'permutation_p'],'{:.2f}')
    v.num('SAuditFeatures','saudit',['feature_count']);v.num('SAuditDirect','saudit',['direct_edge_control','correct'])
    # Model sizes and timing.
    v.num('ParamsOriginal','calib',['unique_parameters']);v.num('SecondsPerStep','calib',['seconds_per_step'],'{:.3f}')
    v.num('ParamsStructured','graph',['conditions','parallel','unique_parameters'])
    v.file('GraphWall',f'runs/{RUNS["graph"]}/run.json',['wall_seconds'],fmt='{:.0f}')
    acc=v.get('graph',['conditions','parallel','final','validation_id','loops','8','accuracy']);nd=100
    v._add('DepthCIHalf',100*1.96*math.sqrt(acc*(1-acc)/nd),f'{100*1.96*math.sqrt(acc*(1-acc)/nd):.0f}',f'runs/{RUNS["graph"]}/metrics.json',
        '/conditions/parallel/final/validation_id/loops/8/accuracy',kind='derived',formula='100*1.96*sqrt(p(1-p)/100), normal approximation, 100 puzzles per depth')
    steps=v.get('graph',['conditions','parallel','steps']);n=v.get('graph',['conditions','parallel','final','train','examples'])
    v._add('GraphPresentations',steps*32/n,f'{steps*32/n:.0f}',f'runs/{RUNS["graph"]}/metrics.json','/conditions/parallel/steps and /conditions/parallel/final/train/examples',
        kind='derived',formula='steps x batch 32 / training examples')
    v.num('ParamsLocal','local',['arms','edge','unique_parameters']);v.num('ParamsReadout','readout',['phases','pilot','query','unique_parameters'])
    # B tiny overfit (original model).
    v.num('OverfitSteps','overfit',['conditions','parallel','steps'])
    # C/D original mixed-depth pilot (selected from C replayed in D; final from D).
    for c,L in (('parallel','S'),('sequential','L')):
        for role,R in (('selected','Sel'),('final','Fin')):
            v.pc(f'Pilot{L}{R}Train','replay',['conditions',c,role,'training','accuracy_by_loop',7])
            v.pc(f'Pilot{L}{R}ID','replay',['conditions',c,role,'validation_id','accuracy_by_loop',7])
        v.pc(f'Data{L}Train','data10k',['conditions',c,'training_accuracy_by_loop',7]);v.pc(f'Data{L}ID','data10k',['conditions',c,'validation_id','accuracy_by_loop',7])
        v.num(f'Data{L}Step','data10k',['conditions',c,'selection','best_step'])
    v.file('DataSConst',f'runs/{RUNS["data10k"]}/analysis.json',['conditions','parallel','training_selected_constant_id_accuracy'],percent=True)
    v.file('DataLConst',f'runs/{RUNS["data10k"]}/analysis.json',['conditions','sequential','training_selected_constant_id_accuracy'],percent=True)
    # F depth-one retrieval, original model.
    v.pc('DepthOneSelTrain','depth1',['conditions','parallel','selected_checkpoint_train_accuracy'])
    v.pc('DepthOneSelID','depth1',['conditions','parallel','validation_id','accuracy_by_loop',7])
    v.pc('DepthOneFinTrain','depth1',['conditions','parallel','final_checkpoint_train_accuracy'])
    v.pc('DepthOneFinID','depth1',['conditions','parallel','final_checkpoint_validation_accuracy'])
    v.pc('DepthOneConst','depth1',['conditions','parallel','constant_baseline','id_accuracy'])
    # G binding probe (first 64 training cases, final checkpoint).
    for key,name in (('original','ProbeOriginal'),('query_relation','ProbeQuery')):
        v.pc(name,'probe',['checkpoints','final','training',key,'accuracy'])
    v.pc('ProbeQueryAgree','probe',['checkpoints','final','training','query_relation','prediction_agreement'])
    v.pc('ProbeOrderAgree','probe',['checkpoints','final','training','edge_order','prediction_agreement'])
    v.pc('ProbeNameAgree','probe',['checkpoints','final','training','entity_names','prediction_agreement'])
    # H local binding 022.
    for arm,A in (('pointwise','Point'),('edge','Edge')):
        for role,R in (('selected','Sel'),('final','Fin')):
            v.pc(f'Local{A}{R}Train','local',['arms',arm,role,'training','accuracy_by_loop',7]);v.pc(f'Local{A}{R}ID','local',['arms',arm,role,'validation_id','accuracy_by_loop',7])
    v.pc('LocalConst','local',['arms','pointwise','constant_baseline','id_accuracy'])
    # 025 serialization.
    for arm,A in (('fixed','Fixed'),('augmented','Aug')):
        v.pc(f'Serial{A}Sel','serial',['arms',arm,'selected','selection','accuracy_by_loop',7])
        v.num(f'Serial{A}Acc','serial',['arms',arm,'selected','acceptance','original','correct_by_loop',7])
        v.num(f'Serial{A}Step','serial',['arms',arm,'selected_step'])
    v.pc('SerialConst','serial',['arms','fixed','constant_baseline','selection_accuracy'])
    # 026 query swap.
    for arm,A in (('fixed','Fixed'),('augmented','Aug')):
        v.num(f'Swap{A}Unchanged','query',['arms',arm,'pools','selection','unchanged_predictions'])
        v.num(f'Swap{A}Both','query',['arms',arm,'pools','selection','both_correct'])
        v.num(f'Swap{A}Correct','query',['arms',arm,'pools','selection','original_correct'])
        v.num(f'Swap{A}Retained','query',['arms',arm,'pools','selection','originally_correct_retained_now_wrong'])
        v.pc(f'Swap{A}Agree','query',['arms',arm,'pools','selection','prediction_agreement'])
    # 029 multi-query and 031 readout.
    for arm,A in (('multi','Multi'),('single','Single')):
        v.num(f'MQ{A}Both','multi',['arms',arm,'selected','acceptance','original','both_correct'])
        v.num(f'MQ{A}Unch','multi',['arms',arm,'selected','acceptance','original','unchanged_predictions'])
        v.pc(f'MQ{A}Sel','multi',['arms',arm,'selected','selection','accuracy'])
    for arm,A in (('constant','Const'),('query','Query')):
        v.num(f'RO{A}Both','readout',['phases','pilot',arm,'selected','selection_views','original','both_correct'])
        v.pc(f'RO{A}Sel','readout',['phases','pilot',arm,'selected','selection_views','original','accuracy'])
    # 033 structured depth-one pilot and 034 fresh confirmation.
    v.num('StructTrainBoth','struct',['phases','pilot','selected','train','both_correct'])
    for view,V in (('original','Orig'),('entity_names','Names'),('edge_order','Order')):
        v.num(f'Conf{V}','retrieval',['views',view,'both_correct']);v.num(f'Conf{V}Q','retrieval',['views',view,'correct'])
    # 037 mixed-depth structured pilot.
    for c,L in (('parallel','S'),('sequential','L')):
        m=['conditions',c]
        for role,R in (('selected','Sel'),('final','Fin')):
            v.frac(f'G{L}{R}Train','graph',m+[role,'train','loops','8','correct'],m+[role,'train','examples'],m+[role,'train','loops','8','accuracy'])
            v.frac(f'G{L}{R}ID','graph',m+[role,'validation_id','loops','8','correct'],m+[role,'validation_id','examples'],m+[role,'validation_id','loops','8','accuracy'])
            v.pc(f'G{L}{R}IDLong','graph',m+[role,'validation_id','loops','16','accuracy'])
            v.pc(f'G{L}{R}Proxy','graph',m+[role,'pseudo_ood','loops','8','accuracy'])
        v.pc(f'G{L}Const','graph',m+['final','validation_id','constant_accuracy'])
        v.num(f'G{L}ConstClass','graph',m+['constant_baseline','selected_class'])
        v.num(f'G{L}Step','graph',m+['selected_step'])
    for c,L in LET.items():
        for d in '1234':
            for role,R in (('selected','Sel'),('final','Fin')):
                v.file(f'D{L}{R}{"ABCD"[int(d)-1]}',DEPTH_JSON,['results',c,role,'validation_id',d,'correct'])
            v.file(f'D{L}Const{"ABCD"[int(d)-1]}',DEPTH_JSON,['results',c,'final','validation_id',d,'baseline_correct'])
            v.file(f'D{L}Train{"ABCD"[int(d)-1]}',DEPTH_JSON,['results',c,'final','train',d,'correct'])
    # 038/039 tiny fit and 040 ordered-path pilot.
    v.num('UnmaskedCorrect','unmasked',['conditions','parallel','overfit','measurement','correct_by_loop',3])
    v.num('UnmaskedSteps','unmasked',['conditions','parallel','overfit','steps'])
    v.num('MaskedSteps','masked',['conditions','parallel','overfit','steps'])
    for c,L in (('parallel','S'),('sequential','L')):
        m=['conditions',c]
        for role,R in (('selected','Sel'),('final','Fin')):
            v.frac(f'Q{L}{R}Train','sequence',m+[role,'train','correct_by_loop',7],m+[role,'train','examples'],m+[role,'train','accuracy_by_loop',7])
            v.frac(f'Q{L}{R}ID','sequence',m+[role,'selection','correct_by_loop',7],m+[role,'selection','examples'],m+[role,'selection','accuracy_by_loop',7])
            v.pc(f'Q{L}{R}IDLong','sequence',m+[role,'selection','accuracy_by_loop',15])
        v.pc(f'Q{L}Const','sequence',m+['selected','selection','constant_accuracy'])
        v.num(f'Q{L}Step','sequence',m+['selected_step'])
    # Worked examples (saved predictions, zero execution).
    ex=json.loads((ROOT/EXAMPLE_JSON).read_text());v.e.sources[EXAMPLE_JSON]=sha(ROOT/EXAMPLE_JSON)
    for pool,P in (('held_out','H'),('training','T')):
        v.file(f'Ex{P}Row',EXAMPLE_JSON,['examples',pool,'bank_row'])
        for c,L in LET.items():
            v.file(f'Ex{P}{L}Gold',EXAMPLE_JSON,['examples',pool,'rules',c,'gold'])
            v.file(f'Ex{P}{L}Pred',EXAMPLE_JSON,['examples',pool,'rules',c,'predictions','final','by_loop',7])
            v.file(f'Ex{P}{L}PredSel',EXAMPLE_JSON,['examples',pool,'rules',c,'predictions','selected','by_loop',7])
            v.file(f'Ex{P}{L}Right',EXAMPLE_JSON,['examples',pool,'rules',c,'right_grouping'])
            v.file(f'Ex{P}{L}Mid',EXAMPLE_JSON,['examples',pool,'rules',c,'left_fold_steps',1])
            v.file(f'Ex{P}{L}ProbGold',EXAMPLE_JSON,['examples',pool,'rules',c,'predictions','final','prob_gold_loop8'],fmt='{:.3f}')
        for i,X in enumerate('ABC'):v.file(f'Ex{P}Lab{X}',EXAMPLE_JSON,['examples',pool,'labels',i])
        for i,X in enumerate('ABCD'):v.file(f'Ex{P}Node{X}',EXAMPLE_JSON,['examples',pool,'path_nodes',i])


# ---------------------------------------------------------------- figures

def save(fig,name,figures):
    fig.canvas.draw();bounds=fig.bbox;r=fig.canvas.get_renderer()
    hidden={id(t) for ax in fig.axes if not ax.axison for t in ax.get_xticklabels()+ax.get_yticklabels()+[ax.xaxis.label,ax.yaxis.label,ax.xaxis.offsetText,ax.yaxis.offsetText]}
    for ax in fig.axes:   # tick labels outside the view limits are never drawn
        for axis,ticks in ((ax.xaxis,ax.get_xticks()),(ax.yaxis,ax.get_yticks())):
            lo,hi=sorted(axis.get_view_interval())
            hidden|={id(t) for x,t in zip(ticks,axis.get_ticklabels()) if not lo-1e-9<=x<=hi+1e-9}
    for t in fig.findobj(match=matplotlib.text.Text):
        if t.get_visible() and t.get_text() and id(t) not in hidden:
            b=t.get_window_extent(r)
            if b.width and (b.x0<-1 or b.y0<-1 or b.x1>bounds.width+1 or b.y1>bounds.height+1):raise ValueError(f'Clipped text in {name}: {t.get_text()!r}')
    for ext in ('pdf','png'):fig.savefig(FIG/f'{name}.{ext}',facecolor='white')
    plt.close(fig);figures[name]={ext:sha(FIG/f'{name}.{ext}') for ext in ('pdf','png')}


def record(e,fig,series,file,pointer,value):
    e.records.append(dict(figure=fig,series=series,file=file,pointer=pointer,kind='copied',value=value,formula=''))


def best_rad(p0,p1,others,R):
    """Curvature for a long edge that keeps the drawn curve clear of other nodes (drawing only)."""
    (x0,y0),(x1,y1)=p0,p1;best=None
    for rad in (0,.15,-.15,.3,-.3,.45,-.45):
        cx,cy=(x0+x1)/2+rad*(y1-y0),(y0+y1)/2-rad*(x1-x0)
        pts=[((1-u)**2*x0+2*(1-u)*u*cx+u*u*x1,(1-u)**2*y0+2*(1-u)*u*cy+u*u*y1) for u in [i/40 for i in range(4,37)]]
        clear=min(math.hypot(px-ox,py-oy) for px,py in pts for ox,oy in others)
        if best is None or clear>best[0]+1e-9:best=(clear,rad)
        if clear>R*1.6:return rad
    return best[1]


def fig_example_graph(e,figures):
    ex=json.loads((ROOT/EXAMPLE_JSON).read_text())['examples']['held_out']
    edges=ex['edges'];layer=ex['layers'];path=set(ex['path_edge_indices']);pnodes=ex['path_nodes'];s,t=pnodes[0],pnodes[-1]
    L=max(layer)+1;cols=[[n for n in range(24) if layer[n]==k] for k in range(L)]
    nbr={n:[] for n in range(24)}
    for a,_,b in edges:nbr[a].append(b);nbr[b].append(a)
    pos={n:float(i) for col in cols for i,n in enumerate(col)}
    for _ in range(12):   # barycentre ordering to reduce crossings (drawing only)
        for col in cols:
            col.sort(key=lambda n:(sum(pos[m] for m in nbr[n])/len(nbr[n]) if nbr[n] else pos[n]))
            for i,n in enumerate(col):pos[n]=i-(len(col)-1)/2
    xy={n:(layer[n]*1.45,pos[n]*0.62) for n in range(24)}
    with plt.rc_context(STYLE):
        ys=[p[1] for p in xy.values()];fig=plt.figure(figsize=(WIDTH,2.55))
        ax=fig.add_axes([0.005,0.02,0.99,0.96]);ax.set_xlim(-.6,(L-1)*1.45+.45);ax.set_ylim(min(ys)-.42,max(ys)+.42);ax.axis('off');ax.set_aspect('equal')
        R=.17
        for i,(a,r,b) in enumerate(edges):
            on=i in path;(x0,y0),(x1,y1)=xy[a],xy[b]
            rad=0 if layer[b]-layer[a]==1 else best_rad(xy[a],xy[b],[xy[n] for n in range(24) if n not in (a,b)],R)
            ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),connectionstyle=f'arc3,rad={rad}',arrowstyle='-|>',mutation_scale=7 if not on else 9,
                shrinkA=R*72*1.05,shrinkB=R*72*1.05,lw=1.9 if on else .55,color=INK if on else '#AEB3B8',zorder=3 if on else 1))
            mx,my=(x0+x1)/2,(y0+y1)/2
            if on:ax.text(mx,my+.13,f'{r}',ha='center',va='center',fontsize=8.5,fontweight='bold',color=INK,zorder=6,
                bbox=dict(boxstyle='round,pad=.15',fc='white',ec=INK,lw=.6))
        for n,(x,y) in xy.items():
            fc='white';ec='#8C9196';lw=.6;tc='#50555A'
            if n in pnodes:ec,lw,tc=INK,1.3,INK
            if n==s:fc,ec,tc=BLUE,BLUE,'white'
            if n==t:fc,ec,tc=ORANGE,ORANGE,'white'
            ax.add_patch(Circle((x,y),R,fc=fc,ec=ec,lw=lw,zorder=4));ax.text(x,y,str(n),ha='center',va='center',fontsize=6.6,color=tc,zorder=5,
                fontweight='bold' if n in pnodes else 'normal')
        ax.text(xy[s][0],xy[s][1]-R-.1,'s (source)',ha='center',va='top',fontsize=7,color=BLUE)
        ax.text(xy[t][0]+R+.06,xy[t][1]+.02,'t (target)',ha='left',va='bottom',fontsize=7,color=ORANGE,bbox=dict(boxstyle='square,pad=.05',fc='white',ec='none'),zorder=6)
        save(fig,'example_graph',figures)


def fig_operator_tables(e,figures):
    ex=json.loads((ROOT/EXAMPLE_JSON).read_text())['examples']['held_out'];a,b,c=ex['labels']
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(WIDTH,2.05))
        fig.subplots_adjust(left=.01,right=.99,top=.9,bottom=.02,wspace=.08)
        for ax,(cond,name),col in zip(axes,COND.items(),(BLUE,ORANGE)):
            T=TABLES[cond];mid=T[a][b];cells={(a,b):'1',(mid,c):'2'}
            ax.set_xlim(-1,6);ax.set_ylim(6,-1.05);ax.axis('off');ax.set_aspect('equal')
            for j in range(6):
                ax.text(j+.5,-.45,str(j),ha='center',va='center',fontsize=7.5,color=GRAY,fontweight='bold')
                ax.text(-.45,j+.5,str(j),ha='center',va='center',fontsize=7.5,color=GRAY,fontweight='bold')
            for i in range(6):
                for j in range(6):
                    hit=(i,j) in cells
                    ax.add_patch(Rectangle((j,i),1,1,fc=col if hit else 'white',ec=LIGHT if not hit else col,lw=.6,alpha=1,zorder=1 if not hit else 2))
                    ax.text(j+.5,i+.5,str(T[i][j]),ha='center',va='center',fontsize=8,color='white' if hit else INK,fontweight='bold' if hit else 'normal',zorder=3)
            for (i,j),k in cells.items():ax.text(j+.93,i+.1,k,ha='right',va='top',fontsize=5.6,color='white',zorder=4)
            ax.add_patch(Rectangle((0,0),6,6,fill=False,ec=GRAY,lw=.8,zorder=5))
            ax.set_title(f'{name}   (row: value so far; column: next label)',loc='left',fontsize=8,pad=2)
            ax.text(6.35,1.6,f'step 1: {a} $\\odot$ {b} = {mid}\nstep 2: {mid} $\\odot$ {c} = {T[mid][c]}\nanswer: class {T[mid][c]}',ha='left',va='center',fontsize=7.6,linespacing=1.5)
            ax.set_xlim(-1,10.2)
        save(fig,'operator_tables',figures)


def fig_depth(e,figures):
    rec=json.loads((ROOT/DEPTH_JSON).read_text());e.sources[DEPTH_JSON]=sha(ROOT/DEPTH_JSON)
    d1=rec['depth_one_only_model']
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(WIDTH,2.45),sharey=True)
        fig.subplots_adjust(left=.085,right=.995,top=.9,bottom=.28,wspace=.08)
        ds=[1,2,3,4]
        for ax,(c,name) in zip(axes,COND.items()):
            r=rec['results'][c]
            def series(role,split,key='accuracy'):
                vals=[]
                for d in ds:
                    x=r[role][split][str(d)];vals.append(100*x[key])
                    record(e,'depth',f'{name} {role} {split} depth {d}',DEPTH_JSON,f'/results/{c}/{role}/{split}/{d}/{key}',x[key])
                return vals
            ax.plot(ds,series('final','train'),'-o',color=GRAY,label='Training, final (step 2000)')
            ax.plot(ds,series('selected','train'),'--o',color=GRAY,mfc='white',label='Training, selected (step 250)')
            ax.plot(ds,series('final','validation_id'),'-o',color=BLUE,label='Held-out, final')
            ax.plot(ds,series('selected','validation_id'),'--o',color=BLUE,mfc='white',label='Held-out, selected')
            ax.plot(ds,series('final','validation_id','baseline'),':s',color=ORANGE,ms=3.5,label='Constant class (held-out)')
            ax.scatter([.62],[100*d1['accuracy']],marker='*',s=70,color=INK,zorder=5,label='Separate depth-one-only model (034)')
            record(e,'depth','034 depth-one-only accuracy',DEPTH_JSON,'/depth_one_only_model/accuracy',d1['accuracy'])
            ax.axhline(100/6,color=LIGHT,lw=.8,zorder=0)
            ax.set_title(name,loc='left',fontweight='bold');ax.set_xticks(ds,[f'depth {d}' for d in ds]);ax.set_xlim(.45,4.25);ax.set_ylim(0,104)
            ax.set_yticks([0,20,40,60,80,100]);ax.grid(axis='y',color='#ECEEF0',lw=.6);ax.set_axisbelow(True)
        axes[0].set_ylabel('Accuracy at loop 8 (%)')
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.54,0),columnspacing=1.6,handlelength=2.4)
        save(fig,'depth_037',figures)


def fig_example_loops(e,figures,roles=('final',),name='example_loops'):
    ex=json.loads((ROOT/EXAMPLE_JSON).read_text())['examples']
    rows=[]
    for role in roles:
        for pool,P in (('training','Training puzzle'),('held_out','Held-out puzzle')):
            for c,n in COND.items():
                r=ex[pool]['rules'][c];rows.append((f'{P}, {n} (gold {r["gold"]})',r['predictions'][role]['by_loop'],r['gold'],role))
    with plt.rc_context(STYLE):
        h=.24*len(rows)+.55;fig=plt.figure(figsize=(WIDTH,h))
        ax=fig.add_axes([.27,.42/h,.72,1-(.42+.2)/h]);n=len(rows)
        ax.set_xlim(0,16);ax.set_ylim(n,0);ax.axis('off')
        for i,(label,preds,gold,role) in enumerate(rows):
            ax.text(-.25,i+.5,label if len(roles)==1 else f'{role.capitalize()}: '+label.replace(' puzzle',''),ha='right',va='center',fontsize=7.2)
            for j,p in enumerate(preds):
                ok=p==gold
                ax.add_patch(Rectangle((j+.04,i+.06),.92,.88,fc=GREEN if ok else '#E6E8EA',ec='none'))
                ax.text(j+.5,i+.5,str(p),ha='center',va='center',fontsize=7.4,color='white' if ok else INK,fontweight='bold' if ok else 'normal')
        for j in range(16):ax.text(j+.5,n+.15,str(j+1),ha='center',va='top',fontsize=6.6,color=GRAY)
        ax.text(8,n+.62,'loop (training horizons were 1–8; loops 9–16 are extra forced loops)',ha='center',va='top',fontsize=7,color=GRAY)
        ax.plot([8,8],[-.05,n+.05],color=INK,lw=1,ls=(0,(2,1.5)))
        ax.text(8.05,-.12,'loop 8: scored answer',ha='left',va='bottom',fontsize=6.8,color=INK)
        save(fig,name,figures)


def bars(ax,e,figname,alias,items,xs=None):
    """items: (label, correct_path, n_path, color, hatch)."""
    xs=xs or list(range(len(items)))
    for x,(lab,cp,np_,col,hatch) in zip(xs,items):
        c=e.number(figname,lab+' count',alias,cp);n=e.number(figname,lab+' n',alias,np_)
        ax.bar(x,100*c/n,color=col,hatch=hatch,edgecolor=INK if hatch else col,lw=.5,width=.7)
        ax.text(x,100*c/n+2,f'{c:,}/{n:,}',ha='center',va='bottom',fontsize=6.8)
    ax.set_xticks(xs,[x[0] for x in items]);ax.set_ylim(0,112);ax.set_yticks([0,20,40,60,80,100])
    ax.grid(axis='y',color='#ECEEF0',lw=.6);ax.set_axisbelow(True)


def fig_query_retrieval(e,figures):
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(WIDTH,2.3),gridspec_kw=dict(width_ratios=[1.15,1]))
        fig.subplots_adjust(left=.08,right=.995,top=.87,bottom=.25,wspace=.3)
        ax=axes[0]
        def p(arm,k):return ['arms',arm,'pools','selection',k]
        items=[('Answer\nunchanged',p('fixed','unchanged_predictions'),p('fixed','examples'),GRAY,None),
               ('Both\nanswers right',p('fixed','both_correct'),p('fixed','examples'),BLUE,None),
               ('Answer\nunchanged',p('augmented','unchanged_predictions'),p('augmented','examples'),GRAY,'///'),
               ('Both\nanswers right',p('augmented','both_correct'),p('augmented','examples'),BLUE,'///')]
        bars(ax,e,'query_swap','query',items,xs=[0,1,2.4,3.4]);ax.set_ylabel('Graph families (%)')
        ax.tick_params(axis='x',labelsize=6.6)
        for x,lab in ((.5,'fixed edge order'),(2.9,'shuffled each epoch')):
            ax.text(x,-.25,lab,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=7,color=GRAY)
        ax.set_title('(a) Query swap, original model (026)',loc='left')
        ax=axes[1]
        items=[(lab,['views',v,'both_correct'],['views',v,'families'],BLUE,None) for lab,v in
               (('Original',"original"),('Entities\nrenamed','entity_names'),('Edges\nreordered','edge_order'))]
        bars(ax,e,'retrieval','retrieval',items);ax.set_title('(b) Depth one, structured model (034)',loc='left')
        ax.set_ylabel('Both answers right (%)');ax.tick_params(axis='x',labelsize=6.8)
        save(fig,'query_retrieval',figures)


def fig_sequence(e,figures):
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,3,figsize=(WIDTH,2.3),gridspec_kw=dict(width_ratios=[1,1.25,1]))
        fig.subplots_adjust(left=.075,right=.995,top=.86,bottom=.27,wspace=.45)
        ax=axes[0]
        for alias,lab,col,mk in (('unmasked','No padding mask (038)',GRAY,'x'),('masked','Padding mask (039)',BLUE,'o')):
            prog=e.read(alias)['conditions']['parallel']['overfit']['progress'];xs=[];ys=[]
            for i in range(len(prog)):
                xs.append(e.number('tiny_fit',lab+' step',alias,['conditions','parallel','overfit','progress',i,'step']))
                ys.append(100*e.number('tiny_fit',lab+' acc',alias,['conditions','parallel','overfit','progress',i,'train_accuracy']))
            ax.plot(xs,ys,marker=mk,color=col,label=lab,ms=3)
        ax.set_ylim(0,105);ax.set_xlabel('Updates');ax.set_ylabel('Training accuracy (%)');ax.set_title('(a) Fit 64 strings, $S_3$',loc='left')
        ax.legend(loc='center right',fontsize=6.4);ax.grid(axis='y',color='#ECEEF0',lw=.6)
        ax=axes[1];w=.36
        for k,(c,name) in enumerate(COND.items()):
            for j,role in enumerate(('selected','final')):
                x=k*2+j;m=['conditions',c,role]
                tr=e.number('sequence',f'{name} {role} train',  'sequence',m+['train','accuracy_by_loop',7])
                te=e.number('sequence',f'{name} {role} held-out','sequence',m+['selection','accuracy_by_loop',7])
                ax.bar(x-w/2,100*tr,w,color=LIGHT,edgecolor=GRAY,lw=.5,hatch='///',label='Training' if x==0 else None)
                ax.bar(x+w/2,100*te,w,color=BLUE if c=='parallel' else ORANGE,label='Held-out' if x==0 else None)
                ax.text(x+w/2,100*te+2,pct(te),ha='center',va='bottom',fontsize=6.3)
                cb=e.number('sequence',f'{name} constant','sequence',['conditions',c,'selected','selection','constant_accuracy'])
                ax.plot([x-.45,x+.45],[100*cb]*2,':',color=INK,lw=1,label='Constant class' if x==0 else None)
        ax.set_xticks(range(4),['$S_3$\nselected','$S_3$\nfinal','Latin\nselected','Latin\nfinal']);ax.set_ylim(0,105);ax.set_ylabel('Accuracy at loop 8 (%)')
        ax.set_title('(b) Ordered labels, 040',loc='left');ax.legend(loc='upper right',fontsize=6.2,ncol=1);ax.grid(axis='y',color='#ECEEF0',lw=.6);ax.set_axisbelow(True)
        ax=axes[2];ends=[]
        for c,name in COND.items():
            col=BLUE if c=='parallel' else ORANGE
            for role,ls,mf in (('selected','-',None),('final','--','white')):
                ys=[100*e.number('sequence_length',f'{name} {role} length {L}','sequence',['conditions',c,role,'selection','by_length',str(L),'accuracy_by_loop',7]) for L in (3,4)]
                ax.plot([3,4],ys,ls,marker='o' if c=='parallel' else 's',color=col,mfc=mf or col,label=f'{name} {role}')
                ends.append((ys[1],f'{name} {role}',col))
        ax.axhline(90,color=INK,lw=.7,ls=':');ax.text(3.5,91.5,'90% gate',ha='center',va='bottom',fontsize=6.6)
        ax.set_xticks([3,4],['length 3','length 4']);ax.set_xlim(2.85,4.95);ax.set_ylim(0,105);ax.set_title('(c) Held-out by length',loc='left')
        ends.sort();ylab=[]
        for y,lab,col in ends:   # direct labels at the right end, nudged apart
            y=max(y,ylab[-1]+7.5) if ylab else y;ylab.append(y);ax.text(4.08,y,lab,va='center',ha='left',fontsize=6.2,color=col)
        ax.grid(axis='y',color='#ECEEF0',lw=.6)
        save(fig,'sequence',figures)


def fig_loops037(e,figures):
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(WIDTH,2.5),sharey=True);fig.subplots_adjust(left=.085,right=.995,top=.9,bottom=.36,wspace=.08)
        for ax,(c,name) in zip(axes,COND.items()):
            loops=sorted(e.read('graph')['conditions'][c]['final']['validation_id']['loops'],key=int)
            for role,ls in (('final','-'),('selected','--')):
                for split,col,lab in (('train',GRAY,'Training'),('validation_id',BLUE,'Held-out'),('pseudo_ood',ORANGE,'Pseudo-OOD depths 5–6')):
                    ys=[100*e.number('loops037',f'{name} {role} {split} loop {L}','graph',['conditions',c,role,split,'loops',L,'accuracy']) for L in loops]
                    ax.plot([int(L) for L in loops],ys,ls,marker='o',ms=2.6,color=col,mfc=col if role=='final' else 'white',label=f'{lab}, {role}')
            ax.axvline(8,color=INK,lw=.7,ls=':');ax.set_xticks([1,2,4,6,8,12,16]);ax.set_xlabel('Loop');ax.set_title(name,loc='left',fontweight='bold')
            ax.set_ylim(0,104);ax.grid(axis='y',color='#ECEEF0',lw=.6)
        axes[0].set_ylabel('Accuracy (%)');h,l=axes[0].get_legend_handles_labels()
        fig.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.54,0))
        save(fig,'loops_037',figures)


def fig_sequence_extra(e,figures):
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,3,figsize=(WIDTH,2.3));fig.subplots_adjust(left=.07,right=.995,top=.88,bottom=.3,wspace=.34)
        ax=axes[0]
        for c,name in COND.items():
            prog=e.read('sequence')['conditions'][c]['progress'];col=BLUE if c=='parallel' else ORANGE
            xs=[e.number('seq_loss',f'{name} step {i}','sequence',['conditions',c,'progress',i,'step']) for i in range(len(prog))]
            ys=[e.number('seq_loss',f'{name} macro CE {i}','sequence',['conditions',c,'progress',i,'selection_macro_ce']) for i in range(len(prog))]
            ax.plot(xs,ys,'-',color=col,label=name,lw=1.1)
            sel=e.number('seq_loss',f'{name} selected step','sequence',['conditions',c,'selected_step'])
            ax.plot([sel],[ys[xs.index(sel)]],'o',mfc='white',color=col,ms=5)
        ax.set_xlabel('Updates');ax.set_ylabel('Held-out cross-entropy');ax.set_title('(a) Selection loss, 040',loc='left');ax.legend(fontsize=6.4)
        for ax,(c,name) in zip(axes[1:],COND.items()):
            col=BLUE if c=='parallel' else ORANGE
            for role,ls in (('selected','-'),('final','--')):
                ys=[100*e.number('seq_loops',f'{name} {role} loop {i+1}','sequence',['conditions',c,role,'selection','accuracy_by_loop',i]) for i in range(16)]
                ax.plot(range(1,17),ys,ls,color=col,marker='o',ms=2.2,mfc=col if role=='final' else 'white',label=role)
            cb=e.number('seq_loops',f'{name} constant','sequence',['conditions',c,'selected','selection','constant_accuracy'])
            ax.axhline(100*cb,color=INK,lw=.8,ls=':',label='constant class');ax.axvline(8,color=GRAY,lw=.6)
            ax.set_ylim(0,60);ax.set_xticks([1,4,8,12,16]);ax.set_xlabel('Loop');ax.set_ylabel('Held-out accuracy (%)')
            ax.set_title(f'({"bc"[list(COND).index(c)]}) {name} by loop, 040',loc='left')
        from matplotlib.lines import Line2D
        fig.legend([Line2D([],[],color=GRAY,marker='o',ms=3,mfc='white'),Line2D([],[],color=GRAY,ls='--',marker='o',ms=3),Line2D([],[],color=INK,ls=':')],
            ['selected checkpoint','final checkpoint','constant class'],loc='lower center',ncol=3,bbox_to_anchor=(.68,0))
        save(fig,'sequence_extra',figures)


def fig_audits(e,figures):
    with plt.rc_context(STYLE):
        fig,ax=plt.subplots(figsize=(WIDTH,1.9));fig.subplots_adjust(left=.43,right=.97,top=.97,bottom=.22)
        rows=[('Atomic tokens, depths 1–6, logistic (A)','audit',['nuisance','logistic']),('Atomic tokens, depths 1–6, forest (A)','audit',['nuisance','forest']),
              ('Structured records, depths 1–6, logistic (035)','saudit',['screens','all_depths','logistic']),('Structured records, depths 1–6, forest (035)','saudit',['screens','all_depths','forest']),
              ('Structured records, depths 2–6, logistic (035)','saudit',['screens','multi_edge','logistic']),('Structured records, depths 2–6, forest (035)','saudit',['screens','multi_edge','forest'])]
        for i,(lab,alias,p) in enumerate(rows):
            a=e.number('audits',lab,alias,p+['accuracy']);lo=e.number('audits',lab+' lo',alias,p+['bootstrap_95',0]);hi=e.number('audits',lab+' hi',alias,p+['bootstrap_95',1])
            col=ORANGE if 'depths 1–6' in lab and alias=='saudit' else BLUE
            ax.errorbar(100*a,i,xerr=[[100*(a-lo)],[100*(hi-a)]],fmt='o',color=col,ms=3.5,capsize=2,lw=.9)
            ax.text(100*hi+.8,i,f'{pct(a)}%',va='center',fontsize=6.8)
        ax.set_yticks(range(len(rows)),[r[0] for r in rows]);ax.invert_yaxis();ax.set_xlim(0,42)
        ax.axvline(100/6,color=GRAY,lw=.7,ls=':');ax.axvline(20,color=GRAY,lw=.7,ls='--')
        ax.set_xlabel('Held-out depth-classification accuracy (%)')
        save(fig,'audits',figures)


# ---------------------------------------------------------------- number lint and build

def lint(tex_text):
    """Return numbers in the manuscript body that are neither macros nor allowlisted constants."""
    body=tex_text.split('\\begin{document}',1)[1]
    body=re.sub(r'(?<!\\)%.*','',body)
    body=re.sub(r'\\(?:cite[pt]?|ref|label|eqref|includegraphics|input|bibliography|bibliographystyle|url|href|vspace|hspace|setlength|fontsize|texttt|definecolor|section\*?)(\[[^\]]*\])?\{[^}]*\}','',body)
    body=re.sub(r'\[[0-9.]+(pt|in|em|ex|cm)\]','',body)
    body=re.sub(r'[0-9.]+\s*(pt|in|em|ex|cm|\\linewidth|\\textwidth|\\columnwidth)','',body)
    body=re.sub(r'\\[A-Za-z]+','',body)
    bad=[]
    for m in re.finditer(r'(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)',body):
        tok=m.group(0).replace(',','')
        if tok not in NUMBER_ALLOWLIST:bad.append(tok+' @ '+body[max(0,m.start()-25):m.end()+10].replace('\n',' '))
    return bad


def build(compile_pdf=True):
    FIG.mkdir(parents=True,exist_ok=True)
    e=Evidence(ids=RUNS);v=Values(e);bind(v)
    figures={}
    fig_example_graph(e,figures);fig_operator_tables(e,figures);fig_depth(e,figures);fig_example_loops(e,figures)
    fig_example_loops(e,figures,roles=('final','selected'),name='example_loops_all')
    fig_query_retrieval(e,figures);fig_sequence(e,figures);fig_loops037(e,figures);fig_sequence_extra(e,figures);fig_audits(e,figures)
    (OUT/'values.tex').write_text(v.tex())
    with (OUT/'evidence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['name','kind','file','pointer','raw','display','formula'],lineterminator='\n');w.writeheader()
        for r in v.rows:w.writerow({**r,'raw':json.dumps(r['raw'])})
    with (OUT/'figure_evidence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['figure','series','file','pointer','kind','value','formula'],lineterminator='\n');w.writeheader();w.writerows(e.records)
    manifest=dict(sources=dict(sorted(e.sources.items())),figures=figures,builder_sha256=sha(__file__),values=len(v.rows),figure_values=len(e.records),model_executions=0)
    if compile_pdf and TEX.exists():
        bad=lint(TEX.read_text())
        if bad:raise ValueError(f'Unbound numbers in the manuscript: {bad}')
        tectonic=shutil.which('tectonic') or '/Users/sohail/miniconda3/bin/tectonic'
        res=subprocess.run([tectonic,'--keep-logs','-o',str(OUT),str(TEX)],capture_output=True,text=True)
        (OUT/'.build-log.txt').write_text(res.stdout+res.stderr)
        if res.returncode:raise RuntimeError('tectonic failed; see report/final/.build-log.txt')
        log=(OUT/'final_report.log').read_text(errors='replace')
        problems=[l for l in log.splitlines() if re.search(r'undefined|Overfull|multiply defined|Citation .* undefined',l)]
        manifest['latex_warnings']=problems;manifest['pdf_sha256']=sha(OUT/'final_report.pdf')
        shutil.copyfile(OUT/'final_report.pdf',SUBMISSION);manifest['submission_pdf']=SUBMISSION.name
        manifest['tex_sha256']=sha(TEX);manifest['bib_sha256']=sha(OUT/'references.bib')
    write_json(OUT/'manifest.json',manifest);return manifest


def check():
    man=json.loads((OUT/'manifest.json').read_text())
    if sha(Path(__file__))!=man['builder_sha256']:raise ValueError('Builder changed since build')
    for rel,h in man['sources'].items():
        if (ROOT/rel).exists() and sha(ROOT/rel)!=h:raise ValueError(f'Source changed: {rel}')
    e=Evidence(ids=RUNS);v=Values(e);bind(v)
    if v.tex()!=(OUT/'values.tex').read_text():raise ValueError('values.tex differs from a rebuild of the bound values')
    for name,h in man['figures'].items():
        for ext,x in h.items():
            if sha(FIG/f'{name}.{ext}')!=x:raise ValueError(f'Figure changed: {name}.{ext}')
    bad=lint(TEX.read_text())
    if bad:raise ValueError(f'Unbound numbers in the manuscript: {bad}')
    if 'pdf_sha256' in man and sha(OUT/'final_report.pdf')!=man['pdf_sha256']:raise ValueError('PDF changed since build')
    if 'submission_pdf' in man and sha(OUT/man['submission_pdf'])!=man['pdf_sha256']:raise ValueError('Submission PDF differs from the built PDF')
    if 'tex_sha256' in man and sha(TEX)!=man['tex_sha256']:raise ValueError('TeX changed since build; rebuild')
    print(f'PASS: final report; {len(v.rows)} bound values, {man["figure_values"]} figure values, {len(man["figures"])} figures; number lint clean. No model execution.')


def main():
    if '--check' in sys.argv:check();return
    config=dict(stage='final_report',seed=None,source_runs=RUNS,output='report/final')
    with Run(config,'Final report figures, bound values and PDF from retained files',LEAD,sys.executable+' -m scripts.final_report',member=LEAD) as run:
        man=build(compile_pdf='--no-pdf' not in sys.argv)
        run.metrics.update(values=man['values'],figure_values=man['figure_values'],figures=sorted(man['figures']),latex_warnings=man.get('latex_warnings'),
            pdf_sha256=man.get('pdf_sha256'),model_executions=0,new_model_predictions=0)
        run.record.update(device='cpu',dtype='Matplotlib/TeX',interpretation='Report build from retained files; no new predictions.',
            follow_ups='Team review of wording and the contribution statement before submission.')
    check();print('Build run:',run.run_id)


if __name__=='__main__':main()
