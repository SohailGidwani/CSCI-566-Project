"""Two real run-037 puzzles for the final report, read from saved files only. No model is loaded or executed.

Selection rule (fixed in notes/log/2026-12-01.md before any prediction was read):
- held-out: the first row of the 037 ID validation pool (bank order, depths 1-4) with path depth 3 whose S3 and Latin
  gold answers differ;
- training: the first row of the 037 training pool (bank order) with path depth 3 whose S3 and Latin answers differ.
For each, report the saved loop-1..16 argmax answers of the selected (step 250) and final (step 2000) checkpoints of
both rules, whatever they are.

Gold answers are recomputed with the independent solver (src.data.solver) and the frozen tables, and must equal the
bank targets. Traces are matched to bank rows by token sequence.

python3 -m scripts.worked_example          -> report/final/worked_example.json (+ a run record)
python3 -m scripts.worked_example --check  -> verify the JSON (recomputes from bank/traces when present locally)
"""
import json
from pathlib import Path
import sys

from scripts.final_figures import sha
from src.data.encode import decode
from src.data.operators import TABLES,fold
from src.data.solver import solve,unique_path
from src.runtime import ROOT,LEAD,Run,write_json

RUN='20261120-121102-80d334cb'
RULES={'parallel':('S3',),'sequential':('Latin',)}
ROLES={'selected':250,'final':2000}
POOLS={'held_out':('validation','validation_id'),'training':('train','train')}
DEPTH=3
OUT=ROOT/'report/final/worked_example.json'


def load(root=ROOT):
    import torch
    r=Path(root)/'runs'/RUN
    bank=torch.load(r/'bank.pt',map_location='cpu',weights_only=False)
    traces={(c,role,split):torch.load(r/f'traces/{c}-{role}-{split}.pt',map_location='cpu',weights_only=False)
        for c in RULES for role in ROLES for _,split in POOLS.values()}
    return bank,traces


def sources(root=ROOT):
    r=Path(root)/'runs'/RUN
    files=[r/'metrics.json',r/'bank.pt']+[r/f'traces/{c}-{role}-{split}.pt' for c in RULES for role in ROLES for _,split in POOLS.values()]
    return {str(f.relative_to(root)):sha(f) for f in files}


def layers(edges):
    """Longest-path layer of every node (for drawing only)."""
    depth=[0]*24;changed=True
    while changed:
        changed=False
        for a,_,b in edges:
            if depth[b]<depth[a]+1:depth[b]=depth[a]+1;changed=True
    return depth


def pick(bank,traces,pool):
    bank_pool,split=POOLS[pool];src=bank[bank_pool]
    trace_rows={tuple(row.tolist()) for row in traces[('parallel','final',split)]['tokens']}
    for i in range(len(src['tokens'])):
        tok=tuple(src['tokens'][i].tolist())
        if int(src['depths'][i])!=DEPTH or tok not in trace_rows:continue   # validation bank also holds pseudo-OOD 5-6 rows
        gold={c:int(src['targets'][c][i]) for c in RULES}
        if gold['parallel']!=gold['sequential']:return i,tok,gold
    raise ValueError(f'No {pool} row matches the rule')


def example(bank,traces,pool):
    i,tok,gold=pick(bank,traces,pool);bank_pool,split=POOLS[pool]
    visible=decode(list(tok));path=unique_path(visible);labels=[visible['edges'][j][1] for j in path]
    rec=dict(pool=pool,bank_pool=bank_pool,bank_row=i,example_id=bank['manifest'][(0 if bank_pool=='train' else len(bank['train']['tokens']))+i]['example_id'],
        depth=DEPTH,tokens=list(tok),edges=visible['edges'],query=visible['query'],path_edge_indices=path,
        path_nodes=[visible['query']['source']]+[visible['edges'][j][2] for j in path],labels=labels,layers=layers(visible['edges']),rules={})
    if rec['path_nodes'][-1]!=visible['query']['target']:raise ValueError('Path does not end at the target')
    for c,(name,) in RULES.items():
        table=TABLES[c];steps=[labels[0]]
        for r in labels[1:]:steps.append(table[steps[-1]][r])
        right=table[labels[0]][table[labels[1]][labels[2]]]
        if steps[-1]!=fold(labels,table) or steps[-1]!=solve(visible,table)[0] or steps[-1]!=gold[c]:raise ValueError(f'{name}: gold answer mismatch')
        preds={}
        for role in ROLES:
            t=traces[(c,role,split)];index={tuple(row.tolist()):j for j,row in enumerate(t['tokens'])}[tok]
            if int(t['targets'][index])!=gold[c]:raise ValueError('Trace target differs from bank')
            preds[role]=dict(step=ROLES[role],by_loop=t['logits'][index].argmax(-1).tolist(),
                prob_gold_loop8=float(t['logits'][index,7].softmax(-1)[gold[c]]),
                prob_pred_loop8=float(t['logits'][index,7].softmax(-1).max()))
        rec['rules'][c]=dict(name=name,gold=gold[c],left_fold_steps=steps,right_grouping=right,predictions=preds)
    return rec


def build(root=ROOT,out=OUT):
    bank,traces=load(root)
    rec=dict(run=RUN,rule_fixed_in='notes/log/2026-12-01.md',depth=DEPTH,
        examples={pool:example(bank,traces,pool) for pool in POOLS},sources=sources(root),builder_sha256=sha(__file__),model_executions=0)
    Path(out).parent.mkdir(parents=True,exist_ok=True);write_json(out,rec);return rec


def check(root=ROOT,out=OUT):
    rec=json.loads(Path(out).read_text())
    if sha(Path(__file__))!=rec['builder_sha256']:raise ValueError('Builder changed since export')
    for ex in rec['examples'].values():   # Always possible: gold answers from the frozen tables and independent solver.
        visible=dict(edges=ex['edges'],query=ex['query'])
        if unique_path(visible)!=ex['path_edge_indices']:raise ValueError('Path mismatch')
        for c,r in ex['rules'].items():
            if solve(visible,TABLES[c])[0]!=r['gold']:raise ValueError('Gold mismatch')
    local=(Path(root)/f'runs/{RUN}/bank.pt').exists()
    if local:
        if sources(root)!=rec['sources']:raise ValueError('Source files changed')
        bank,traces=load(root)
        if {p:example(bank,traces,p) for p in POOLS}!=rec['examples']:raise ValueError('Recomputed examples differ')
    print('PASS: worked examples; gold answers re-solved'+('; recomputed from bank and traces.' if local else '; bank/traces absent, recompute skipped.')+' No model execution.')


def main():
    if '--check' in sys.argv:check();return
    config=dict(stage='worked_example',seed=None,source_runs={'graph':RUN},output='report/final/worked_example.json',rule='first depth-3 row per pool with differing S3/Latin gold')
    with Run(config,'Two real run-037 puzzles (held-out and training) with saved per-loop answers, for the final report',LEAD,sys.executable+' -m scripts.worked_example',member=LEAD) as run:
        rec=build()
        run.metrics.update(examples={p:dict(bank_row=e['bank_row'],labels=e['labels'],gold={RULES[c][0]:r['gold'] for c,r in e['rules'].items()},
            loop8={RULES[c][0]:{role:r['predictions'][role]['by_loop'][7] for role in ROLES} for c,r in e['rules'].items()}) for p,e in rec['examples'].items()},
            model_executions=0,new_model_predictions=0)
        run.record.update(device='cpu',dtype='saved tensors',interpretation='Reads saved predictions for two rule-selected puzzles; no new predictions.',
            follow_ups='Figure and worked example in the final report.')
    check();print('Build run:',run.run_id)


if __name__=='__main__':main()
