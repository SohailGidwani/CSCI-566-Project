"""Run 037 accuracy by path depth, from saved files only (TA request, November 26). No model is loaded or executed.

Sources: runs/<037>/metrics.json (logged per-depth counts), bank.pt (each example's depth and gold class per rule) and
traces/*.pt (saved loop-8 logits). Predictions are matched to bank rows by their token sequence, recomputed per depth
and required to equal the logged counts. The constant-class baseline is the class most frequent in the *training*
labels for that rule (recorded in metrics); its accuracy at each depth is the share of examples whose gold class is it.

python3 -m scripts.depth_analysis          -> poster/depth/depth_037.{json,png,pdf,svg}
python3 -m scripts.depth_analysis --check  -> verify outputs (and recompute from bank/traces when present locally)
"""
import json
import math
from pathlib import Path
import sys

from scripts.final_figures import BLUE,GRAY,INK,ORANGE,sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.runtime import ROOT,LEAD,Run,write_json

RUN='20261120-121102-80d334cb'          # 037 mixed-depth structured pilot
DEPTH_ONE_RUN='20261118-210158-b3642ee4'  # 034 fresh confirmation of the depth-one-only model from 033
CONDITIONS={'parallel':'S3','sequential':'Latin'}
ROLES=('selected','final')
SPLITS=('train','validation_id')
OUT=ROOT/'poster/depth'
LOOP_INDEX=7                            # loop 8, the training cap used for every reported accuracy


def by_depth(bank,traces,metrics,cond,roles=ROLES):
    """Per-depth correct/total and constant-class baseline for one rule, checked against the logged metrics."""
    import torch
    m=metrics['conditions'][cond];base=m['constant_baseline'];k=base['selected_class']
    counts=torch.bincount(bank['train']['targets'][cond],minlength=6).tolist()
    if counts!=base['training_counts'] or counts[k]!=max(counts):
        raise ValueError(f'{cond}: constant class {k} is not the most frequent training label {counts}')
    out={'constant_class':k}
    for role in roles:
        out[role]={}
        for split in SPLITS:
            t=traces[(role,split)];src=bank['train'] if split=='train' else bank['validation']
            index={tuple(row.tolist()):i for i,row in enumerate(src['tokens'])}
            rows=torch.tensor([index[tuple(row.tolist())] for row in t['tokens']])
            gold=src['targets'][cond][rows]
            if not torch.equal(gold,t['targets']):raise ValueError(f'{cond} {role} {split}: trace targets differ from the bank')
            depth=src['depths'][rows];pred=t['logits'][:,LOOP_INDEX].argmax(-1)
            logged=m[role][split]['by_depth'];table={}
            if sorted(logged,key=int)!=[str(d) for d in sorted(set(depth.tolist()))]:raise ValueError(f'{cond} {role} {split}: depth sets differ from logged')
            for d in sorted(set(depth.tolist())):
                sel=depth==d;n=int(sel.sum());c=int((pred[sel]==gold[sel]).sum());b=int((gold[sel]==k).sum())
                if (c,n)!=(logged[str(d)]['loops']['8']['correct'],logged[str(d)]['examples']):
                    raise ValueError(f'{cond} {role} {split} depth {d}: recomputed {c}/{n} differs from logged')
                table[str(d)]=dict(correct=c,examples=n,accuracy=c/n,baseline_correct=b,baseline=b/n)
            total=sum(v['examples'] for v in table.values())
            if not math.isclose(sum(v['baseline_correct'] for v in table.values())/total,m[role][split]['constant_accuracy'],abs_tol=1e-9):
                raise ValueError(f'{cond} {role} {split}: per-depth constant baseline does not add up to the logged constant accuracy')
            out[role][split]=table
    return out


def load(root=ROOT):
    import torch
    r=Path(root)/'runs'/RUN
    bank=torch.load(r/'bank.pt',map_location='cpu',weights_only=False)
    traces={c:{(role,split):torch.load(r/f'traces/{c}-{role}-{split}.pt',map_location='cpu',weights_only=False)
        for role in ROLES for split in SPLITS} for c in CONDITIONS}
    return bank,traces,json.loads((r/'metrics.json').read_text())


def sources(root=ROOT):
    r=Path(root)/'runs'/RUN;files=[r/'metrics.json',r/'run.json',Path(root)/f'notes/runs/{RUN}.md',r/'bank.pt']
    files+=[r/f'traces/{c}-{role}-{split}.pt' for c in CONDITIONS for role in ROLES for split in SPLITS]
    files+=[Path(root)/f'runs/{DEPTH_ONE_RUN}/metrics.json']
    return {str(f.relative_to(root)):sha(f) for f in files}


def depth_one_only(root=ROOT):
    v=json.loads((Path(root)/f'runs/{DEPTH_ONE_RUN}/metrics.json').read_text())['views']['original']
    return dict(run=DEPTH_ONE_RUN,trained_on='depth 1 only (run 033), query binding supplied',correct=v['correct'],
        examples=v['examples'],accuracy=v['accuracy'],both_correct=v['both_correct'],families=v['families'])


def chart(results,d1,out):
    """Report figure: two panels (S3, Latin); training vs held-out, selected and final, per-depth constant baseline."""
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42,'svg.fonttype':'none','text.color':INK,'axes.labelcolor':INK}):
        fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True,layout='constrained')
        for ax,(cond,label) in zip(axes,CONDITIONS.items()):
            r=results[cond];ds=[1,2,3,4]
            for role,style in (('final','-'),('selected','--')):
                ax.plot(ds,[100*r[role]['train'][str(d)]['accuracy'] for d in ds],style,color=GRAY,marker='o',lw=2,label=f'Training, {role}')
                ax.plot(ds,[100*r[role]['validation_id'][str(d)]['accuracy'] for d in ds],style,color=BLUE,marker='o',lw=2,label=f'Held-out, {role}')
            ax.plot(ds,[100*r['final']['validation_id'][str(d)]['baseline'] for d in ds],':',color=ORANGE,marker='s',lw=2,label='Constant class (held-out)')
            ax.scatter([.72],[100*d1['accuracy']],marker='*',s=260,color=INK,zorder=5,label='Separate depth-one model (034; trained on depth 1 only)')
            ax.set_title(label,fontsize=15,loc='left');ax.set_xticks(ds,[f'depth {d}' for d in ds]);ax.set_ylim(0,105);ax.set_xlim(.5,4.3)
            ax.grid(axis='y',color='#DDDFE1');ax.spines[['top','right']].set_visible(False)
        axes[0].set_ylabel('Accuracy at loop 8 (%)')
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False,fontsize=11)
        fig.suptitle('Run 037 by path depth: training fit at every depth, held-out near the constant class at every depth',fontsize=13,x=.01,ha='left')
        for ext in ('png','pdf','svg'):
            fig.savefig(out/f'depth_037.{ext}',dpi=250,facecolor='white')
        svg=out/'depth_037.svg';svg.write_text('\n'.join(x.rstrip() for x in svg.read_text().splitlines())+'\n')   # Git whitespace check
        plt.close(fig)


def build(out=OUT,root=ROOT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    bank,traces,metrics=load(root)
    results={c:by_depth(bank,traces[c],metrics,c) for c in CONDITIONS}
    d1=depth_one_only(root)
    chart(results,d1,out)
    record=dict(run=RUN,loop=LOOP_INDEX+1,conditions=CONDITIONS,results=results,depth_one_only_model=d1,
        definitions=dict(path_depth='number of edges on the answer path from s to t',
            loop='one application of the shared Transformer layer; accuracies use the prediction after loop 8',
            held_out='fresh graphs at the training depths 1-4 (ID validation, n=100 per depth); depths 7-12 never evaluated',
            constant_baseline='always answer the class most frequent in that rule\'s training labels (S3: class {}, Latin: class {}); its accuracy at a depth is the share of examples at that depth with that gold class'.format(
                results['parallel']['constant_class'],results['sequential']['constant_class']),
            depth_one_only_model='different model and different training data (run 033, depth 1 only, binding supplied); not a matched comparison'),
        sources=sources(root),builder_sha256=sha(__file__),model_executions=0)
    record['outputs']={f'depth_037.{e}':sha(out/f'depth_037.{e}') for e in ('png','pdf','svg')}
    write_json(out/'depth_037.json',record);return record


def check(root=ROOT,out=OUT,recompute=None):
    out=Path(out);rec=json.loads((out/'depth_037.json').read_text())
    if sha(Path(__file__))!=rec['builder_sha256']:raise ValueError('Builder changed since export')
    for n,v in rec['outputs'].items():
        if sha(out/n)!=v:raise ValueError(f'Output changed: {n}')
    metrics=json.loads((Path(root)/f'runs/{RUN}/metrics.json').read_text())
    for c in CONDITIONS:   # Always possible on CI: logged counts and constant accuracies are in Git.
        for role in ROLES:
            for split in SPLITS:
                logged=metrics['conditions'][c][role][split];table=rec['results'][c][role][split]
                for d,v in table.items():
                    if (v['correct'],v['examples'])!=(logged['by_depth'][d]['loops']['8']['correct'],logged['by_depth'][d]['examples']):raise ValueError('Count mismatch')
                if not math.isclose(sum(v['baseline_correct'] for v in table.values())/sum(v['examples'] for v in table.values()),logged['constant_accuracy'],abs_tol=1e-9):raise ValueError('Baseline mismatch')
    local=(Path(root)/f'runs/{RUN}/bank.pt').exists() if recompute is None else recompute
    if local:   # Bank and traces are Git-ignored; recompute everything where they exist.
        if sources(root)!=rec['sources']:raise ValueError('Source files changed')
        bank,traces,metrics=load(root)
        if {c:by_depth(bank,traces[c],metrics,c) for c in CONDITIONS}!=rec['results']:raise ValueError('Recomputed results differ')
    print(f'PASS: run 037 by depth, {len(CONDITIONS)} rules x {len(ROLES)} checkpoints x {len(SPLITS)} splits; logged counts and baselines agree'
          +('; recomputed from bank and traces.' if local else ('; recompute not requested.' if recompute is False else '; bank/traces not present here, recompute skipped.'))+' No model execution.')


def main():
    if '--check' in sys.argv:check();return
    config=dict(stage='depth_analysis',seed=None,source_runs={'graph':RUN,'depth_one':DEPTH_ONE_RUN},output='poster/depth')
    with Run(config,'Run 037 accuracy by path depth from saved bank and traces (TA request)',LEAD,sys.executable+' -m scripts.depth_analysis',member=LEAD) as run:
        rec=build()
        run.metrics.update(results=rec['results'],depth_one_only_model=rec['depth_one_only_model'],outputs=rec['outputs'],model_executions=0,new_model_predictions=0)
        run.record.update(device='cpu',dtype='saved tensors/Matplotlib',interpretation='Re-analysis of saved run 037 predictions by path depth; no new predictions.',
            follow_ups='Use in poster v2 and the final report; depth-one-only model is a different model on different data.')
    check();print('Build run:',run.run_id)


if __name__=='__main__':main()
