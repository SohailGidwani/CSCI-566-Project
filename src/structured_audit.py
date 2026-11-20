"""Visible structured-feature audit; semantic depth-one cue reported separately."""
import argparse
import copy
import json
import shlex
import sys

import numpy as np
import yaml
from src.audit import classifier_report
from src.data.encode import encode
from src.data.generator import VERSION,make_dataset,namespace_seed
from src.data.operators import TABLES,table_hash
from src.data.solver import solve
from src.runtime import Run,load_config,require_smoke_limits,seed_all,digest
from src.serialization import file_hash

EXPERIMENT='structured_input_audit_v1'
NAMESPACE='structured-audit-v1'
CONFIRMED='20261118-210158-b3642ee4'


def flag_patterns(visible):
    encode(visible)  # Validate the same visible-only grammar as the model boundary.
    edges=np.asarray(visible['edges']);q=visible['query']
    flags=np.stack([edges[:,i]==q[k] for i,k in ((0,'source'),(0,'target'),(2,'source'),(2,'target'))],1)
    return flags.astype(np.int64)@np.array([1,2,4,8])


def direct_edge(visible):
    return bool(np.any((flag_patterns(visible)&9)==9))


def features(visible):
    patterns=flag_patterns(visible);edges=np.asarray(visible['edges']);q=visible['query']
    indeg=np.bincount(edges[:,2],minlength=24);outdeg=np.bincount(edges[:,0],minlength=24)
    return np.concatenate([outdeg,indeg,np.eye(24)[q['source']],np.eye(24)[q['target']],
        np.bincount(indeg,minlength=33),np.bincount(outdeg,minlength=33),
        [indeg[q['source']],outdeg[q['source']],indeg[q['target']],outdeg[q['target']]],
        np.bincount(edges[:,1],minlength=6),np.bincount(patterns,minlength=16),
        np.bincount(patterns*6+edges[:,1],minlength=96)]).astype(np.float64)


def normalize(config):
    c=copy.deepcopy(config);a=c['audit'];depths=list(range(1,7))
    if c['data']['train_depths']!=depths or c['data']['validation_depths']!=depths:
        raise ValueError('Audit requires exactly ID depths1..6')
    if c['stage']=='smoke':
        require_smoke_limits(c)
        a['examples_per_split']=min(a['examples_per_split'],60)
    elif (c['stage']!='structured_audit' or c['seed']!=566 or a.get('confirmed_run')!=CONFIRMED
          or a['examples_per_split']!=1200 or a['bootstrap_samples']!=1000 or a['permutations']!=99):
        raise ValueError('Frozen audit counts/seed/confirmation required')
    if a.get('representation','structured')!='structured':raise ValueError('Structured representation required')
    a['representation']='structured'
    if (type(a['examples_per_split']) is not int or a['examples_per_split']<60 or a['examples_per_split']%6
            or a['bootstrap_samples']<1 or a['permutations']<1):raise ValueError('Balanced positive audit settings required')
    return c


def screening(screens,permutations,oracle_accuracy):
    enough=permutations>=79;leaks={}
    for domain,chance in (('all_depths',1/6),('multi_edge',1/5)):
        leaks[domain]=[name for name,row in screens[domain].items() if row['permutation_p']<=.0125 and row['bootstrap_95'][0]>chance]
    return dict(status='screened' if enough else 'inconclusive_smoke',depth_cues_detected=leaks,
                all_depths_passed=enough and not leaks['all_depths'] and oracle_accuracy>=.95,
                multi_edge_passed=enough and not leaks['multi_edge'] and oracle_accuracy>=.95,
                training_authorized=False,
                criterion='Four tests: Bonferroni p<=0.0125 and lower bootstrap95 bound above domain chance; oracle>=0.95',
                limitations='Conditional2..6 screen cannot erase full1..6 cues; no absence-of-leakage or loop lower-bound claim.')


def run_audit(config,run):
    c=normalize(config);a=c['audit'];n=a['examples_per_split'];smoke=c['stage']=='smoke'
    run.config=c;run.record.update(config_hash=digest(c),stage=c['stage'],device='cpu',dtype='float64 (scikit-learn)')
    (run.path/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));seed_all(c['seed'])
    if not smoke:
        path=run.root/'runs'/CONFIRMED;m=json.loads((path/'metrics.json').read_text());r=json.loads((path/'run.json').read_text())
        if (r['status']!='ok' or m.get('experiment')!='structured_confirmation_v1' or m.get('confirmation_gate_passed') is not True
                or m.get('optimizer_steps')!=0 or any(m['views'][v]['both_correct']<360 for v in ('original','entity_names','edge_order'))):
            raise ValueError('Fresh retrieval confirmation required before recovery audit')
        run.metrics['confirmation_metrics_sha256']=file_hash(path/'metrics.json')
    namespace=('smoke-' if smoke else '')+NAMESPACE
    seed=namespace_seed(c['seed'],namespace);pools={}
    for pool,split in (('train','train'),('heldout','validation')):
        print(f'structured audit: generating {n} {pool} families',flush=True)
        pools[pool]=make_dataset(n,range(1,7),seed,split)
    ids={p:[pair['parallel']['audit']['group_id'] for pair in rows] for p,rows in pools.items()}
    if any(len(set(v))!=n for v in ids.values()) or set(ids['train'])&set(ids['heldout']):raise ValueError('Audit needs disjoint unique families')
    for rows in pools.values():
        for pair in rows:
            for name,r in pair.items():
                if r['visible']!=pair['parallel']['visible'] or solve(r['visible'],TABLES[name])!=(r['target'],r['audit']['path_edge_ids']):
                    raise ValueError('Paired visible inputs or independent gold mismatch')
    x={p:np.stack([features(pair['parallel']['visible']) for pair in rows]) for p,rows in pools.items()}
    y={p:np.array([pair['parallel']['audit']['depth'] for pair in rows]) for p,rows in pools.items()}
    direct={p:np.array([direct_edge(pair['parallel']['visible']) for pair in rows]) for p,rows in pools.items()}
    correct=sum(int((direct[p]==(y[p]==1)).sum()) for p in pools)
    if correct!=2*n:raise ValueError('Declared direct-edge identity failed')
    manifest=[dict(pool=p,**pair['parallel']['audit']) for p,rows in pools.items() for pair in rows]
    (run.path/'manifest.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in manifest))
    run.metrics.update(experiment=EXPERIMENT,stage='pilot',split='ID',namespace=namespace,generator_version=VERSION,
        tables={k:table_hash(v) for k,v in TABLES.items()},model_executions=0,optimizer_steps=0,split_overlap=0,
        feature_count=x['train'].shape[1],feature_contract='visible entity-role/query-ID/degree/relation counts and aligned endpoint-flag histograms; no oracle metadata or model weights',
        manifest_sha256=file_hash(run.path/'manifest.jsonl'),depth_counts={p:{str(k):int((v==k).sum()) for k in range(1,7)} for p,v in y.items()},
        direct_edge_control=dict(correct=correct,examples=2*n,accuracy=correct/(2*n),meaning='direct queried edge iff depth1 under unique-path contract'),screens={})
    for domain,min_depth in (('all_depths',1),('multi_edge',2)):
        masks={p:v>=min_depth for p,v in y.items()};run.metrics['screens'][domain]={}
        for name in ('logistic','forest'):
            row=classifier_report(x['train'][masks['train']],y['train'][masks['train']],x['heldout'][masks['heldout']],y['heldout'][masks['heldout']],
                np.array(ids['heldout'])[masks['heldout']],c['seed'],a['bootstrap_samples'],a['permutations'],name)
            run.metrics['screens'][domain][name]=row;run.save()
            print(f'{domain} {name}: accuracy={row["accuracy"]:.4f} p={row["permutation_p"]:.4f} CI={row["bootstrap_95"]}',flush=True)
    # The oracle is a positive control, not a fifth hypothesis test or model input.
    oracle=classifier_report((32-y['train'])[:,None],y['train'],(32-y['heldout'])[:,None],y['heldout'],np.array(ids['heldout']),c['seed'],a['bootstrap_samples'],1,'forest')
    run.metrics['oracle_distractor_count']=oracle
    run.metrics['gate']=screening(run.metrics['screens'],a['permutations'],oracle['accuracy'])
    run.metrics['gate_passed']=True  # Execution only; individual scientific screens are above.
    run.record['interpretation']='Input-only screen. Full-depth cues and conditional multi-edge cues are reported separately; engineered matching exposes depth1.'
    run.record['follow_ups']='Review all screens before one mixed-depth composition protocol. No automatic training, halting or OOD; confirmation bank remains consumed.'
    return run.metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/smoke.yaml');parser.add_argument('--member',required=True)
    args=parser.parse_args();c=load_config(args.config)
    with Run(c,'structured representation depth-cue audit',args.member,shlex.join([sys.executable,'-m','src.structured_audit',*sys.argv[1:]]),config_path=args.config,member=args.member) as run:
        run_audit(c,run)
    print(f'Completed {run.run_id}',flush=True)
