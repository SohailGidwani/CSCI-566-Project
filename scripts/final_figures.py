"""Build standalone poster-support figures from logged JSON only; never execute a model."""
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'csci566-final-figures-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.runtime import ROOT,LEAD,Run,write_json

IDS=dict(graph='20261120-121102-80d334cb',query='20261117-000350-f55e8602',
    retrieval='20261118-210158-b3642ee4',unmasked='20261121-195422-885e9313',
    masked='20261124-121455-5cfff76c',sequence='20261124-122911-08e5cf20',audit='20261119-121842-6ff8f7dd')
BLUE,ORANGE,INK,GRAY='#0072B2','#B84A0E','#20242A','#61666C'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Evidence:
    def __init__(self,root=ROOT,ids=None):
        self.root=Path(root);self.ids=IDS if ids is None else ids;self.cache={};self.sources={};self.records=[]

    def read(self,alias):
        if alias not in self.cache:
            rid=self.ids[alias];p=self.root/'runs'/rid
            m=json.loads((p/'metrics.json').read_text());r=json.loads((p/'run.json').read_text())
            if r['status']!=('failed' if alias=='unmasked' else 'ok'):raise ValueError('Unexpected source run status')
            note=self.root/f'notes/runs/{rid}.md'
            if json.loads(note.read_text().split('```json\n')[1].split('\n```')[0])!=m:raise ValueError('Source note differs from metrics')
            for path in (p/'metrics.json',p/'run.json',note):self.sources[str(path.relative_to(self.root))]=sha(path)
            self.cache[alias]=m
        return self.cache[alias]

    def number(self,figure,series,alias,path):
        x=self.read(alias)
        for part in path:x=x[part]
        if type(x) not in (int,float) or not math.isfinite(x):raise ValueError('Expected a finite measured number')
        self.records.append(dict(figure=figure,series=series,file=f'runs/{self.ids[alias]}/metrics.json',
            pointer='/'+('/'.join(map(str,path))),kind='copied',value=x,formula=''))
        return x

    def accuracy(self,figure,series,alias,path,correct_path,n_path):
        value=self.number(figure,series,alias,path)
        correct=self.number(figure,series+' correct',alias,correct_path)
        n=self.number(figure,series+' denominator',alias,n_path)
        if n<=0 or not 0<=correct<=n or not math.isclose(value,correct/n,abs_tol=1e-7):raise ValueError('Accuracy denominator mismatch')
        return value


def canvas(title,subtitle,footer):
    fig,ax=plt.subplots(figsize=(8.8,5.5))
    fig.subplots_adjust(left=.115,right=.965,bottom=.20,top=.77)
    fig.text(.115,.94,title,fontsize=20,fontfamily='DejaVu Serif',color=INK,va='top')
    fig.text(.115,.865,subtitle,fontsize=11.5,color=GRAY,va='top')
    fig.text(.115,.035,footer,fontsize=9.3,color=GRAY,va='bottom')
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color(GRAY)
    ax.grid(axis='y',color='#DDDFE1',linewidth=.7);ax.set_axisbelow(True)
    ax.tick_params(labelsize=13,color=GRAY);return fig,ax


def percent(ax):
    ax.set_ylim(0,108);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('Accuracy (%)',fontsize=16)


def save(fig,name,title,caption,alt,e,out,figures):
    fig.canvas.draw()
    # Text must fit the exported page; inspect actual chart overlap separately.
    bounds=fig.bbox
    for text in fig.findobj(match=matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            box=text.get_window_extent(fig.canvas.get_renderer())
            if box.width and box.height and (box.x0< -1 or box.y0< -1 or box.x1>bounds.width+1 or box.y1>bounds.height+1):
                raise ValueError(f'Clipped text in {name}: {text.get_text()}')
    for ext in ('png','pdf','svg'):
        path=out/f'{name}.{ext}';fig.savefig(path,dpi=250,facecolor='white',transparent=False)
        if ext=='svg':path.write_text('\n'.join(x.rstrip() for x in path.read_text().splitlines())+'\n')
    plt.close(fig)
    figures.append(dict(name=name,title=title,caption=caption,alt=alt,
        files={ext:dict(path=f'{name}.{ext}',sha256=sha(out/f'{name}.{ext}')) for ext in ('png','pdf','svg')}))


def generalization(e,out,figures,alias,name,title):
    graph=alias=='graph';val='validation_id' if graph else 'selection'
    footer=('037 · supplied-binding graph model · one seed · cap 8\nTrain n=1,200; ID validation n=400, depths 1–4. Known depth-one cue.' if graph else
        '040 · ordered-sequence auxiliary · one seed · cap 8\nTrain n=1,050 unique strings; ID selection n=252 at lengths 3–4.')
    fig,ax=canvas(title,'Selected by validation loss; final checkpoints shown descriptively.',footer)
    train=[];valid=[];base=[]
    for condition in ('parallel','sequential'):
        for role in ('selected','final'):
            prefix=('conditions',condition,role)
            if graph:
                a=prefix+('train',);b=prefix+(val,)
                train.append(e.accuracy(name,f'{condition} {role} train',alias,a+('loops','8','accuracy'),a+('loops','8','correct'),a+('examples',)))
                valid.append(e.accuracy(name,f'{condition} {role} validation',alias,b+('loops','8','accuracy'),b+('loops','8','correct'),b+('examples',)))
            else:
                a=prefix+('train',);b=prefix+(val,)
                train.append(e.accuracy(name,f'{condition} {role} train',alias,a+('accuracy_by_loop',7),a+('correct_by_loop',7),a+('examples',)))
                valid.append(e.accuracy(name,f'{condition} {role} selection',alias,b+('accuracy_by_loop',7),b+('correct_by_loop',7),b+('examples',)))
            base.append(e.number(name,f'{condition} {role} training-majority accuracy',alias,b+('constant_accuracy',)))
    x=np.arange(4);width=.34
    for xs,values,color,hatch,label in ((x-width/2,train,'#C9CDD1','//','Training'),(x+width/2,valid,BLUE,'','Validation / selection')):
        bars=ax.bar(xs,np.array(values)*100,width,color=color,edgecolor=INK,linewidth=.8,hatch=hatch,label=label)
        for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,v*100+2,f'{v*100:.2f}',ha='center',fontsize=11,color=INK,bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    for i,v in enumerate(base):ax.hlines(v*100,i-.36,i+.36,color=ORANGE,linestyle=':',linewidth=2,label='Training-majority baseline' if i==0 else None)
    ax.set_xticks(x,['S3\nSelected','S3\nFinal','Latin\nSelected','Latin\nFinal']);percent(ax)
    fig.subplots_adjust(top=.70)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.04),ncol=2,frameon=False,fontsize=10.5)
    caption=(f'{title}. '+('Graph pilot 037 uses the supplied-binding structured representation, a declared change from the original atomic encoder. Both selected checkpoints are at step 250; final checkpoints are at step 2,000. The full-depth input audit failed, with a visible depth-one cue. ' if graph else
        'Auxiliary pilot 040 supplies ordered relations rather than graph inputs. S3 was selected at step 500 and Latin at step 250 by minimum cross-entropy, weighting lengths 3 and 4 equally; final checkpoints are at step 8,000. Length 3 has 36 selection strings and length 4 has 216; aggregate bars use the natural pooled population. ')+
        'Dotted lines show constant-class validation accuracy for a class chosen from training labels. One training seed; no cross-seed uncertainty bars. No learned-halting comparison was run.')
    save(fig,name,title,caption,'Grouped bars show training and held-out accuracy for S3 and Latin, selected and final. Training exceeds validation; neither task clears the learning gate.',e,out,figures)


def build_all(e,out):
    figures=[]
    generalization(e,out,figures,'graph','01_graph_generalization','Graph fitting did not yield reliable generalization')
    name='02_query_endpoint';fig,ax=canvas('Changing the query rarely changed the answer','Only the query endpoints changed; every correct label changed.',
        '026 · fixed selected checkpoints · ID selection n=400 graph families per arm\nPrediction agreement is undesirable here; it does not measure accuracy.')
    vals=[]
    for arm in ('fixed','augmented'):
        p=('arms',arm,'pools','selection')
        vals.append(e.accuracy(name,arm,'query',p+('prediction_agreement',),p+('unchanged_predictions',),p+('examples',)))
    bars=ax.bar([0,1],np.array(vals)*100,.48,color=[BLUE,ORANGE],edgecolor=INK,hatch='//')
    for i,(b,v) in enumerate(zip(bars,vals)):ax.text(i,v*100-10,f'{v*100:.2f}%',ha='center',fontsize=18,color='white',bbox=dict(facecolor=[BLUE,ORANGE][i],edgecolor='none',pad=2))
    ax.set_xticks([0,1],['Fixed presentation','Augmented presentation']);percent(ax);ax.set_ylabel('Predictions unchanged (%)',fontsize=15)
    save(fig,name,'Weak query dependence','Endpoint-swap probe 026 uses selected atomic-model checkpoints from 025, with zero optimizer steps. On ID selection families, 391/400 fixed-presentation and 395/400 augmented-presentation predictions stayed unchanged despite different gold labels. These are graph-family intervention results, not an independent test of final performance.',
        'Bars show 97.75% and 98.75% unchanged predictions after query endpoints and gold answers changed. High values indicate poor query dependence.',e,out,figures)
    name='03_retrieval_confirmation';fig,ax=canvas('Supplied binding enabled fresh depth-one retrieval','Both different-answer queries correct in each family.',
        '034 · frozen checkpoint · zero updates · cap 8 (already perfect at loop 1)\nSame 400 fresh graph families reused across all three views; not 1,200 independent families.')
    views=('original','entity_names','edge_order');vals=[]
    for view in views:
        p=('views',view)
        vals.append(e.accuracy(name,view,'retrieval',p+('both_correct_rate',),p+('both_correct',),p+('families',)))
    ax.barh([2,1,0],np.array(vals)*100,.5,color=BLUE,edgecolor=INK,hatch='//')
    for y in [2,1,0]:ax.text(98,y,'400 / 400',ha='right',va='center',fontsize=18,color='white',bbox=dict(facecolor=BLUE,edgecolor='none',pad=2))
    ax.set_yticks([2,1,0],['Original','Entity names changed','Edges reordered']);ax.set_xlim(0,100)
    ax.set_xlabel('Families with both queries correct (%)',fontsize=15);ax.grid(axis='x');ax.set_axisbelow(True)
    # Longer view labels need more left margin, without changing page size.
    fig.subplots_adjust(left=.36)
    save(fig,name,'Fresh retrieval confirmation','Run 034: 400 fresh families, 800 queries per view, all correct. The same families are reused across views. The model has explicit endpoint-binding features; this demonstrates depth-one relation retrieval, not learned entity matching, multi-edge composition or adaptive stopping. Perfect accuracy was already observed after one loop.',
        'Three bars reach 100% for original, renamed and reordered views. Each uses the same 400 fresh families with both queries correct.',e,out,figures)
    name='04_padding_s3';fig,ax=canvas('Masking padding restored the tiny fitting test','Matched S3 inputs, initialization and optimizer; padding keys changed.',
        '038 vs 039 · training only · 64 unique sequences · one seed · fixed 4 loops\nMasked curve ends when 64/64 is reached; no extrapolation beyond its stopping point.')
    for alias,color,marker,label in (('unmasked',GRAY,'x','Unmasked: failed tiny fit'),('masked',BLUE,'o','PAD keys masked')):
        p=('conditions','parallel','overfit');rows=e.read(alias)['conditions']['parallel']['overfit']['progress'];xs=[];ys=[]
        n=e.number(name,alias+' examples',alias,p+('examples',))
        for i in range(len(rows)):
            xs.append(e.number(name,alias+' update',alias,p+('progress',i,'step')))
            value=e.number(name,alias+' train accuracy',alias,p+('progress',i,'train_accuracy'))
            if not math.isclose(value*n,round(value*n),abs_tol=1e-5):raise ValueError('Tiny-fit denominator inconsistent')
            ys.append(value*100)
        ax.plot(xs,ys,color=color,marker=marker,markersize=5,linewidth=2,label=label)
    ax.annotate('64/64 by update 100',xy=(100,100),xytext=(340,87),fontsize=14,color=BLUE,arrowprops=dict(arrowstyle='->',color=BLUE))
    ax.set_xlim(0,1550);ax.set_xticks([0,250,500,750,1000,1250,1500]);ax.set_xlabel('Optimizer updates',fontsize=16);percent(ax);ax.legend(loc='center right',frameon=False,fontsize=12)
    save(fig,name,'Padding-mask tiny-fit comparison','S3 in unmasked run 038 remained at 14/64 after 1,500 updates; masked run 039 reached 64/64 after 100 updates. Curves include every saved 50-update check, with no smoothing or post-stop extension. Both use the same 64 sequences, seed 566, parameters, learning rate 0.003 and horizon 4. Latin has no unmasked overfit reference and is not plotted. This is a one-seed training-only intervention; it does not establish held-out generalization.',
        'The masked curve rises from 84.4% at 50 updates to 100% at 100; the unmasked curve remains near 20% through 1,500 updates.',e,out,figures)
    generalization(e,out,figures,'sequence','05_sequence_generalization','Tiny fitting success did not carry over to new strings')
    name='06_sequence_validation_loss';fig,ax=canvas('Validation loss worsened with later training','Equal weight to lengths 3 and 4; lowest loss selected the checkpoint.',
        '040 · ID selection: 36 strings at length 3; 216 at length 4 · one seed\nAll 32 saved checks per operator shown; final accuracy cannot override this selection rule.')
    max_y=0
    for condition,color,marker,style,label in (('parallel',BLUE,'o','-','S3'),('sequential',ORANGE,'s','--','Latin')):
        rows=e.read('sequence')['conditions'][condition]['progress'];xs=[];ys=[]
        for i in range(len(rows)):
            xs.append(e.number(name,label+' update','sequence',('conditions',condition,'progress',i,'step')))
            ys.append(e.number(name,label+' macro CE','sequence',('conditions',condition,'progress',i,'selection_macro_ce')))
        ax.plot(xs,ys,color=color,marker=marker,markevery=4,linestyle=style,linewidth=2,label=label,markersize=4)
        step=e.number(name,label+' selected step','sequence',('conditions',condition,'selected_step'))
        ce=e.number(name,label+' selected CE','sequence',('conditions',condition,'selected_macro_ce'))
        ax.scatter([step],[ce],s=100,facecolors='white',edgecolors=color,linewidths=2,zorder=5)
        max_y=max(max_y,max(ys))
    ax.set(xlim=(0,8200),ylim=(0,math.ceil(max_y+.2)));ax.set_xticks(range(0,8001,2000));ax.set_yticks(range(0,math.ceil(max_y+.2)+1))
    ax.set_xlabel('Optimizer updates',fontsize=16);ax.set_ylabel('Macro cross-entropy (nats)',fontsize=15);ax.legend(frameon=False,fontsize=13)
    save(fig,name,'Checkpoint-selection loss','Run 040 selection loss is the arithmetic mean of the mean cross-entropy at lengths 3 and 4. Every 250-update check is retained. Selected S3 step 500 and Latin step 250 are shown as open circles; final step 8,000 has higher cross-entropy for both operators. This single-seed tuning curve has no test-set or cross-seed significance interpretation.',
        'S3 macro validation loss has its minimum at step 500 and Latin at step 250; later training raises loss, especially for Latin.',e,out,figures)
    name='07_sequence_by_length';fig,ax=canvas('Neither operator cleared the per-length learning gate','Selected and final checkpoints; held-out strings at trained lengths.',
        '040 · ID selection (tuning data) · cap 8 · n=36 at k=3; n=216 at k=4\n90% is the predeclared per-length threshold; other training/stability conditions also apply.')
    for condition,color,marker,label in (('parallel',BLUE,'o','S3'),('sequential',ORANGE,'s','Latin')):
        for role,style in (('selected','-'),('final','--')):
            ys=[]
            for k in (3,4):
                p=('conditions',condition,role,'selection','by_length',str(k))
                ys.append(100*e.accuracy(name,label+' '+role+f' length{k}','sequence',p+('accuracy_by_loop',7),p+('correct_by_loop',7),p+('examples',)))
            ax.plot([3,4],ys,color=color,marker=marker,linestyle=style,markerfacecolor=color if role=='selected' else 'white',markersize=8,linewidth=2,label=label+' '+role)
    ax.axhline(90,color=GRAY,linestyle=':',linewidth=1.5);ax.text(3.02,92,'90% per-length target',color=GRAY,fontsize=12)
    ax.set_xticks([3,4],['Length 3','Length 4']);ax.set_xlim(2.9,4.1);percent(ax);ax.legend(loc='upper right',bbox_to_anchor=(1,.84),ncol=2,fontsize=11,frameon=False)
    save(fig,name,'Per-length composition accuracy','Run 040 selected/final cap-8 accuracy at length 3 (n=36) and length 4 (n=216). Solid filled markers denote selected checkpoints; dashed open markers denote final checkpoints; circles denote S3 and squares Latin. Neither condition reaches 90% at each length. The full gate also requires training fit and stability over the last four checks. Lengths 1 and 2 are complete-domain training lookup checks and are excluded from unseen-string generalization.',
        'All four curves stay below the 90% target. Final S3 reaches 66.7% at length 3 and 43.5% at length 4; Latin remains weak.',e,out,figures)
    for condition,label in (('parallel','S3'),('sequential','Latin')):
        name='08_sequence_loops_s3' if condition=='parallel' else '09_sequence_loops_latin'
        fig,ax=canvas(f'{label}: extra loops did not yield a reliable solver','Selected and final checkpoint predictions across forced rollouts.',
            '040 · ID selection n=252 at lengths 3–4 · one seed\nEvery trace executed all 16 loops. These prefixes are not early-exit execution or latency measurements.')
        for role,style,marker,color in (('selected','-','o',BLUE),('final','--','s',ORANGE)):
            ys=[];p=('conditions',condition,role,'selection')
            for i in range(16):ys.append(100*e.accuracy(name,role+f' loop{i+1}','sequence',p+('accuracy_by_loop',i),p+('correct_by_loop',i),p+('examples',)))
            ax.plot(range(1,17),ys,color=color,marker=marker,linestyle=style,markersize=4,linewidth=2,label=role.capitalize())
        base=100*e.number(name,'training-majority baseline','sequence',('conditions',condition,'selected','selection','constant_accuracy'))
        ax.axhline(base,color=GRAY,linestyle=':',label='Training-majority baseline');ax.axvline(8,color='#A0A0A0',linewidth=1)
        ax.text(8.2,96,'Training cap 8',fontsize=11,color=GRAY)
        ax.set_xlim(.6,16.4);ax.set_xticks([1,2,4,6,8,10,12,14,16]);ax.set_xlabel('Loop index within a 16-loop rollout',fontsize=15);percent(ax);ax.legend(frameon=False,fontsize=11,loc='upper left')
        save(fig,name,label+' forced-loop accuracy',f'Run 040 {label}, ID selection on 252 strings, with selected/final checkpoints kept distinct. All 16 measured loop outputs are shown without smoothing. Training horizons were 1–8; loops 9–16 extend the cap on the same ID strings and are not depth-OOD 7–12. Each full trace executed 16 loops per example; the raw halting head is untrained. These curves cannot establish necessary computation or speedup.',
            label+' selected/final accuracy remains low across 16 loops; increasing the forced rollout does not establish reliable composition.',e,out,figures)
    name='10_depth_audit';fig,ax=canvas('The full-depth input screen detected a shortcut','Depth prediction from model-visible features; answer prediction is a different task.',
        '035 · 95% graph-family bootstrap intervals copied from logged audit\nFull screen n=1,200; conditional screen n=1,000. Conditional passing does not prove no leakage.')
    labels=[]
    for y,(screen,model,label) in enumerate((('all_depths','logistic','Depths 1–6 · Logistic'),('all_depths','forest','Depths 1–6 · Forest'),('multi_edge','logistic','Depths 2–6 · Logistic'),('multi_edge','forest','Depths 2–6 · Forest'))):
        p=('screens',screen,model);v=e.number(name,label,'audit',p+('accuracy',));lo=e.number(name,label+' CI low','audit',p+('bootstrap_95',0));hi=e.number(name,label+' CI high','audit',p+('bootstrap_95',1))
        color=ORANGE if screen=='all_depths' else BLUE
        ax.errorbar(v*100,3-y,xerr=np.array([[v-lo],[hi-v]])*100,fmt='o' if model=='logistic' else 's',color=color,capsize=4,markersize=8,linewidth=2)
        ax.text(hi*100+1,3-y,f'{v*100:.1f}%',va='center',fontsize=13,color=INK);labels.append(label)
        chance=100/(6 if screen=='all_depths' else 5)
        ax.plot([chance,chance],[3-y-.24,3-y+.24],color=GRAY,linestyle=':',linewidth=2)
        e.records.append(dict(figure=name,series=label+' analytical chance',file=f'runs/{IDS["audit"]}/metrics.json',pointer='/'+('/'.join(p+('accuracy_by_class',))),kind='derived',value=chance/100,formula='1/len(keys)'))
    ax.set_yticks([3,2,1,0],labels);ax.set_xlim(0,45);ax.set_xticks([0,10,20,30,40]);ax.set_ylim(-.6,3.6);ax.set_xlabel('Depth-classification accuracy (%)',fontsize=15);ax.grid(axis='x');fig.subplots_adjust(left=.38)
    save(fig,name,'Visible depth-cue audit','Run 035 full-depth (1–6) screen detected input signal: logistic accuracy 33.67%, forest 32.5%, both permutation p=0.01. The conditional screen (2–6) did not detect signal with the tested features and sample: logistic 20.4%, forest 18.6%. Points and 95% graph-family bootstrap intervals come from the logged audit; short dotted marks indicate analytical uniform chance of 1/6 or 1/5. These intervals do not represent neural-training-seed variability. True distractor count is an excluded oracle positive control. Full-depth screen failure and the semantic direct-edge cue remain limitations.',
        'Four horizontal confidence intervals: full-depth classifiers around 33%, above 16.7% chance; conditional classifiers around 19–20%, near 20% chance. This does not prove the absence of other cues.',e,out,figures)
    return figures


def write_outputs(e,figures,out,run):
    fields=['figure','series','file','pointer','kind','value','formula']
    with (out/'evidence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(e.records)
    records=['# Figure captions, source data and software\n',
        'Standalone empirical figures for poster assembly and full-screen discussion. These are not a finished poster. Values come from retained runs; no model was loaded or executed. Percentage axes multiply recorded proportions by 100. No smoothing, omitted neural-seed runs or invented uncertainty. Neural curves and bars use one training seed; the only error bars are the graph-family bootstrap intervals logged in audit 035.\n',
        'Rebuild: `python3 -m scripts.final_figures`. This overwrites the generated figure files, index and manifests in `poster/figures`; preserve your editable poster elsewhere. `python3 -m scripts.final_figures --check` verifies sources, value pointers and outputs.\n']
    for f in figures:
        records.extend([f'## {f["name"]} · {f["title"]}\n',f'[PNG]({f["name"]}.png) · [Vector PDF]({f["name"]}.pdf) · [SVG]({f["name"]}.svg)\n',f['caption']+'\n','Alt text: '+f['alt']+'\n'])
    records.append('## Tools and review\nMatplotlib generated the plots; CSV pointers and SHA-256 hashes bind source values. The visualization/writing workflow used Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, [arXiv:2609.00065](https://arxiv.org/abs/2609.00065), [DOI](https://doi.org/10.48550/arXiv.2609.00065). Primary record checked November 24. This is a software-workflow reference, not experimental evidence or a model-method claim. Human scientific review and a group-readability check on the actual MacBook remain pending.\n')
    (out/'README.md').write_text('\n'.join(records))
    sections=[]
    for f in figures:
        sections.append(f'<section><h2>{html.escape(f["name"])} · {html.escape(f["title"])}</h2><a href="{f["name"]}.png"><img src="{f["name"]}.png" alt="{html.escape(f["alt"])}"></a><p>{html.escape(f["caption"])}</p><p><a href="{f["name"]}.pdf">Vector PDF</a> · <a href="{f["name"]}.svg">SVG</a></p></section>')
    (out/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CSCI566 measured figure gallery</title><style>body{max-width:1080px;margin:36px auto;padding:0 22px;color:#20242a;background:#fff;font:18px/1.55 Georgia,serif}h1{font-size:32px}h2{font-size:23px}img{width:100%;height:auto}section{margin:48px 0;border-top:1px solid #ddd;padding-top:12px}a{color:#005a8e}</style><h1>Measured figures for poster assembly</h1><p>One chart per file. No learned-halting result is claimed. <a href="evidence.csv">Underlying values and JSON pointers</a> · <a href="README.md">Captions and tool references</a></p>'+''.join(sections)+'</html>\n')
    # A review sheet is a contact sheet only, never a substitute for readable standalone charts.
    fig,axes=plt.subplots(5,2,figsize=(17.6,27.5))
    for ax,f in zip(axes.flat,figures):ax.imshow(plt.imread(out/f'{f["name"]}.png'));ax.axis('off')
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1,wspace=.01,hspace=.01)
    fig.savefig(out/'review_sheet.png',dpi=110,facecolor='white');plt.close(fig)
    outputs={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='source_manifest.json'}
    manifest=dict(build_run=run.run_id,code_commit=run.record['commit_sha'],builder_sha256=sha(__file__),
        source_files=e.sources,figures=figures,outputs=outputs,record_count=len(e.records),
        formats=['png','pdf','svg'],figure_inches=[8.8,5.5],png_dpi=250,matplotlib=matplotlib.__version__,
        uncertainty='one neural seed; no neural error bars; logged 95% graph-family bootstrap only for audit 035',
        model_executions=0,transformations=['copied metrics','accuracy proportions multiplied by 100','unweighted length-3/4 macro CE copied from 040','audit uniform chance = 1 / number of depth classes'],
        limitations=['validation is tuning data','no halting evaluation','no OOD 7–12','human review pending'])
    for relative,value in e.sources.items():
        if sha(e.root/relative)!=value:raise RuntimeError('Source changed during build')
    write_json(out/'source_manifest.json',manifest)
    run.metrics.update(figure_count=len(figures),evidence_values=len(e.records),source_files=e.sources,
        output_manifest=str((out/'source_manifest.json').relative_to(ROOT)),output_manifest_sha256=sha(out/'source_manifest.json'),
        model_executions=0,new_model_predictions=0)


def check(root=ROOT,out=None):
    root=Path(root);out=Path(out or root/'poster/figures');m=json.loads((out/'source_manifest.json').read_text())
    if b'\r' in (out/'evidence.csv').read_bytes():raise ValueError('Evidence CSV must use LF line endings')
    if sha(Path(__file__))!=m['builder_sha256']:raise ValueError('Builder changed since export')
    for relative,value in m['source_files'].items():
        if sha(root/relative)!=value:raise ValueError('Figure source changed')
    for name,value in m['outputs'].items():
        if sha(out/name)!=value:raise ValueError('Generated output changed')
    count=0
    with (out/'evidence.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            value=json.loads((root/row['file']).read_text())
            for part in row['pointer'].strip('/').split('/'):
                value=value[int(part)] if isinstance(value,list) else value[part]
            expected=1/len(value) if row['kind']=='derived' else value
            if not math.isclose(float(row['value']),expected,abs_tol=1e-12):raise ValueError('Source pointer/value mismatch')
            count+=1
    if count!=m['record_count']:raise ValueError('Evidence count mismatch')
    for figure in m['figures']:
        with Image.open(out/f'{figure["name"]}.png') as im:
            if im.size!=(2200,1375) or min(im.info.get('dpi',(0,0)))<249:raise ValueError('PNG dimensions/DPI changed')
            if im.mode=='RGBA' and im.getchannel('A').getextrema()!=(255,255):raise ValueError('Unexpected transparency')
    print(f'PASS: {len(m["figures"])} standalone figures, {count} source-bound values; source/output hashes and PNG metadata verified. No model execution.')


def main():
    if '--check' in sys.argv:check();return
    out=ROOT/'poster/figures';out.mkdir(parents=True,exist_ok=True)
    config=dict(stage='figure_build',seed=None,source_runs=IDS,output='poster/figures')
    with Run(config,'Build measured final poster-support figures',LEAD,sys.executable+' -m scripts.final_figures',member=LEAD) as run:
        with plt.rc_context({'font.family':'DejaVu Sans','font.size':13,'pdf.fonttype':42,'svg.fonttype':'none','axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':GRAY}):
            e=Evidence();figures=build_all(e,out);write_outputs(e,figures,out,run)
        run.record.update(device='cpu',dtype='JSON/Matplotlib',interpretation='Local presentation of existing measured data only; no training, evaluation or new scientific results.',follow_ups='Review captions/figures with team and test readability on the actual MacBook. Sohail assembles the poster; TA email remains unsent.')
    check();print('Build run:',run.run_id)


if __name__=='__main__':main()
