"""One frozen, zero-update depth-one confirmation of the supplied-binding solver."""
import copy
import json

import torch
import yaml
from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.data.encode import encode, decode
from src.data.generator import generate, namespace_seed, group_id, partition, VERSION
from src.data.operators import TABLES, table_hash
from src.data.solver import solve
from src.multi_query import measure_pairs
from src.query_swap import make_cases
from src.serialization import file_hash, serialize_tokens
from src.structured import model_for
from src.structured_pilot import SOURCES as PILOT_SOURCES, candidate_passes
from src.runtime import LEAD, digest, load_config, require_smoke_limits, require_training_machine, select_device

SOURCE_RUN='20261118-202943-68fbf2ce'
CHECKPOINT='aeb9926f5656592e4ba39ca339a21b46e626d36f75df9f07dfb454460b62399e'
LEGACY_DISPATCH='2a6ce252b4edb5dd6fff2f884c9a63d32ade0621b8592db1e8cd929ff8446fb8'
EXCLUSION_RUNS=('20261116-230744-1ea1e7a4','20261117-002313-32d5f418')
NAMESPACE='structured-confirmation-v1'
EXPERIMENT='structured_confirmation_v1'
VIEWS=('original','entity_names','edge_order')
SOURCES=PILOT_SOURCES+('src/structured_confirmation.py','scripts/structured_confirmation.py')


def validate_config(config,member):
    c=copy.deepcopy(config);t=c['training']
    if c['stage']=='smoke':
        require_smoke_limits(c)
        n=c['data']['validation_examples']
        if n%2:raise ValueError('Smoke requires paired rows')
        expected=dict(phase='smoke',families=n//2)
        if c.get('confirmation',expected)!=expected:raise ValueError('Smoke cannot access real confirmation')
        c['confirmation']=expected;c['conditions']=['parallel']
        c['data'].update(train_depths=[1],validation_depths=[1]);c['evaluation']['caps']=[8]
    else:
        q=c['confirmation']
        if member!=LEAD:raise PermissionError('Real confirmation belongs to Sohail')
        if (c['stage']!='structured_confirmation' or q['phase'] not in ('preflight','evaluate')
                or q['families']!=400 or q['source_run']!=SOURCE_RUN or q['namespace']!=NAMESPACE or c['seed']!=566
                or c['conditions']!=['parallel'] or c['data']['train_depths']!=[1] or c['data']['validation_depths']!=[1]
                or c['evaluation']['caps']!=[8]
                or c['model']!=dict(width=128,attention_heads=4,ffn_width=512,shared_layers_per_loop=1,input_injection=True,recurrence_index_embedding=False,dropout=0.)):
            raise ValueError('Frozen depth-one confirmation settings required')
        expected=dict(device='mps',dtype='float32',batch_size=32,max_steps=8,steps=0,cpu_threads=1)
        if any(t.get(k)!=v for k,v in expected.items()):raise ValueError('Zero-update FP32 MPS confirmation required')
        if q['phase']=='evaluate':require_training_machine(member)
    if t['dtype']!='float32' or t['max_steps']!=8:raise ValueError('FP32 cap8 required')
    return c


def source(config,root):
    folder=_folder(root,SOURCE_RUN,'candidate');r=json.loads((folder/'run.json').read_text())
    m=json.loads((folder/'metrics.json').read_text());prior=load_config(folder/'config.yaml')
    if (r['status']!='ok' or r['device']!='mps' or r['dtype']!='float32'
            or r['config_hash']!=digest(prior) or r['source_hash']!=digest(r['source_files'])
            or m.get('experiment')!='structured_pilot_v1' or m.get('phase')!='pilot'
            or m.get('candidate_gate_passed') is not True or not candidate_passes(m['phases']['pilot']['selected'])
            or prior['model']!=config['model'] or prior['seed']!=config['seed']):
        raise ValueError('Verified selected candidate required')
    numerical=tuple(p for p in PILOT_SOURCES if p!='scripts/run_queue.py')
    if (any(r['source_files'].get(k)!=v for k,v in source_hashes(numerical).items())
            or r['source_files'].get('scripts/run_queue.py')!=LEGACY_DISPATCH):
        raise ValueError('Candidate numerical source changed')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name)!=value:raise ValueError('Candidate archive changed')
    path=folder/'pilot/checkpoints/multi-selected.pt'
    if file_hash(path)!=CHECKPOINT or m['phases']['pilot']['selected']['checkpoint_id']!=CHECKPOINT:
        raise ValueError('Frozen candidate checkpoint changed')
    cp=torch.load(path,map_location='cpu',weights_only=True)
    if (cp['source_hash']!=r['source_hash'] or cp['config_hash']!=m['phases']['pilot']['resolved_config_hash']
            or cp['steps']!=2000 or not all(bool(torch.isfinite(v).all()) for v in cp['model'].values())):
        raise ValueError('Candidate checkpoint provenance mismatch')
    return cp


def exclusions(root):
    groups=set();hashes={}
    for rid in EXCLUSION_RUNS:
        folder=_folder(root,rid,'exclusion');r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text())
        path=folder/'manifest.jsonl';value=file_hash(path)
        if r['status']!='ok' or value!=m['manifest_sha256']:raise ValueError('Exclusion manifest changed')
        groups.update(json.loads(line)['group_id'] for line in path.read_text().splitlines())
        hashes[str(path.relative_to(root))]=value
    return groups,hashes


def view_tokens(original,config):
    views={'original':original}
    namespace=('smoke-' if config['stage']=='smoke' else '')+NAMESPACE
    for name in VIEWS[1:]:
        seed=namespace_seed(config['seed'],f'{namespace}:{name}')
        views[name]=torch.stack([serialize_tokens(original[:,j],seed,rename=name=='entity_names',reorder=name=='edge_order') for j in (0,1)],1)
    return views


def build_bank(config,excluded,checkpoint_id):
    smoke=config['stage']=='smoke';namespace=('smoke-' if smoke else '')+NAMESPACE
    split='validation' if smoke else 'id_test';count=config['confirmation']['families']
    rows=[];targets=[];groups=[];manifest=[]
    for candidate in range(count*100):
        seed=namespace_seed(config['seed'],f'{namespace}:{candidate}')
        puzzle=generate(1,seed,split)['parallel'];group=puzzle['audit']['group_id']
        if group in excluded or group in groups:continue
        cases,_=make_cases(torch.tensor([encode(puzzle['visible'])]),torch.tensor([puzzle['target']]),config['seed'])
        if not cases:continue
        case=cases[0];rows.append([case['original_tokens'],case['swapped_tokens']])
        targets.append([case['original_target'],case['swapped_target']]);groups.append(group)
        manifest.append(dict(group_id=group,generator_seed=seed,candidate=candidate,split=split,eligible_candidates=case['eligible_candidates']))
        if len(rows)==count:break
    if len(rows)!=count:raise ValueError('Could not fill fresh confirmation bank')
    bank=dict(views=view_tokens(torch.tensor(rows,dtype=torch.long),config),targets=torch.tensor(targets,dtype=torch.long),
              groups=groups,manifest=manifest,checkpoint_id=checkpoint_id,namespace=namespace)
    validate_bank(bank,config,excluded,checkpoint_id)
    return bank


def validate_bank(bank,config,excluded,checkpoint_id):
    n=config['confirmation']['families'];smoke=config['stage']=='smoke'
    y=bank['targets'];views=bank['views'];groups=bank['groups']
    if (bank['checkpoint_id']!=checkpoint_id or bank['namespace']!=('smoke-' if smoke else '')+NAMESPACE
            or len(groups)!=n or len(set(groups))!=n or set(groups)&excluded or len(bank['manifest'])!=n
            or y.dtype!=torch.int64 or y.shape!=(n,2) or not bool(((y>=0)&(y<6)).all())
            or not bool((y[:,0]!=y[:,1]).all()) or set(views)!=set(VIEWS)):
        raise ValueError('Frozen paired bank identity mismatch')
    for name,x in views.items():
        if (x.dtype!=torch.int64 or x.shape!=(n,2,100) or not torch.equal(x[:,0,:96],x[:,1,:96])
                or not bool((x[:,0,97:99]!=x[:,1,97:99]).all())):raise ValueError('Invalid paired token views')
        for i in range(n):
            for j in (0,1):
                visible=decode(x[i,j].tolist())
                for table in TABLES.values():
                    gold,path=solve(visible,table)
                    if gold!=int(y[i,j]) or len(path)!=1:raise ValueError('Independent direct-edge gold mismatch')
            if name=='original':
                group=group_id(visible['edges'])
                if group!=groups[i] or partition(group)!=('validation' if smoke else 'id_test') or bank['manifest'][i]['group_id']!=group:
                    raise ValueError('Frozen group/split mismatch')
    for name,x in view_tokens(views['original'],config).items():
        if not torch.equal(x,views[name]):raise ValueError('Frozen serialization changed')


def identity(bank):
    return digest({**bank,'views':{k:v.tolist() for k,v in bank['views'].items()},'targets':bank['targets'].tolist()})


def passes(views):
    return set(views)==set(VIEWS) and all(v['families']==400 and v['both_correct']>=360 for v in views.values())


def evidence(root,rid,phase):
    folder=_folder(root,rid,phase);r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text())
    c=load_config(folder/'config.yaml')
    if (r['status']!='ok' or m.get('experiment')!=EXPERIMENT or m.get('phase')!=phase or m.get('gate_passed') is not True
            or m.get('optimizer_steps')!=0 or r['config_hash']!=digest(c) or r['source_hash']!=digest(r['source_files'])
            or any(r['source_files'].get(k)!=v for k,v in source_hashes(SOURCES).items())):
        raise ValueError('Failed or stale confirmation prerequisite')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name)!=value:raise ValueError('Confirmation prerequisite archive changed')
    return folder,m,c


def frozen_bank(config,root,excluded,hashes):
    q=config['confirmation'];folder,m,prior=evidence(root,q['preflight_run'],'preflight')
    if (prior['stage']!='structured_confirmation' or m['checkpoint_id']!=CHECKPOINT or m['exclusion_manifests']!=hashes
            or m['model_executions']!=0 or file_hash(folder/'bank.pt')!=m['bank_sha256']
            or file_hash(folder/'manifest.jsonl')!=m['manifest_sha256']):raise ValueError('Frozen preflight changed')
    bank=torch.load(folder/'bank.pt',map_location='cpu',weights_only=True)
    validate_bank(bank,config,excluded,CHECKPOINT)
    if identity(bank)!=m['bank_identity']:raise ValueError('Frozen bank identity changed')
    _,sm,sc=evidence(root,q['smoke_run'],'smoke')
    if sc['stage']!='smoke' or sm.get('fixture_untrained') is not True or sm['parameter_hash_before']!=sm['parameter_hash_after']:
        raise ValueError('Zero-update CPU fixture smoke required')
    return bank


def run_confirmation(config,run,member):
    c=validate_config(config,member);q=c['confirmation'];phase=q['phase'];smoke=phase=='smoke'
    run.config=c;run.record.update(config_hash=digest(c),stage=c['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    run.metrics.update(experiment=EXPERIMENT,phase=phase,stage='pilot',split='ID',optimizer_steps=0,fixture_untrained=smoke)
    cp=None;hashes={};excluded=set()
    if not smoke:cp=source(c,run.root);excluded,hashes=exclusions(run.root)
    if phase=='evaluate':bank=frozen_bank(c,run.root,excluded,hashes)
    else:bank=build_bank(c,excluded,'untrained-fixture' if smoke else CHECKPOINT)
    run.metrics.update(checkpoint_id=bank['checkpoint_id'],bank_identity=identity(bank),families=len(bank['groups']),
                       generator_version=VERSION,table_hashes={k:table_hash(v) for k,v in TABLES.items()},exclusion_manifests=hashes)
    if phase=='preflight':
        torch.save(bank,run.path/'bank.pt')
        (run.path/'manifest.jsonl').write_text(''.join(json.dumps(row,sort_keys=True)+'\n' for row in bank['manifest']))
        run.metrics.update(bank_sha256=file_hash(run.path/'bank.pt'),manifest_sha256=file_hash(run.path/'manifest.jsonl'),model_executions=0,gate_passed=True)
        run.record.update(device='cpu',dtype='float32',interpretation='Fresh depth-one inputs frozen; no model execution or learned confirmation result.')
        return run.metrics
    device=select_device(c['training']['device'])
    if not smoke:
        # Claim before inference: even interrupted attempts consume this frozen bank.
        claims=run.root/'queue/confirmation-claims';claims.mkdir(parents=True,exist_ok=True)
        claim=claims/f'{identity(bank)}.json'
        with claim.open('x') as handle:
            json.dump(dict(run_id=run.run_id,checkpoint_id=CHECKPOINT,bank_identity=identity(bank)),handle,sort_keys=True)
            handle.write('\n')
        run.metrics.update(confirmation_consumed=True,confirmation_claim=str(claim.relative_to(run.root)))
        run.save()
    model=model_for(c,device)
    if cp is not None:model.load_state_dict(cp['model'])
    model.eval();before=_parameter_hash(model)
    run.record.update(device=str(device),dtype='float32',model_class='StructuredTransformer')
    (run.path/'traces').mkdir()
    if smoke:
        (run.path/'checkpoints').mkdir();path=run.path/'checkpoints/untrained-fixture.pt'
        torch.save(dict(model=model.state_dict()),path);cp_id=file_hash(path)
    else:cp_id=CHECKPOINT
    run.metrics.update(parameter_hash_before=before,checkpoint_id=cp_id,views={})
    for name in VIEWS:
        row=measure_pairs(model,dict(tokens=bank['views'][name],targets=bank['targets']),8,c['training']['batch_size'],run.path/f'traces/{name}.pt',cp_id)
        run.metrics['views'][name]=row;run.save()
        print(f'{name}: correct={row["correct"]}/{row["examples"]}, both_correct={row["both_correct"]}/{row["families"]}',flush=True)
    after=_parameter_hash(model)
    if after!=before:raise ValueError('Confirmation changed weights')
    run.metrics.update(parameter_hash_after=after,confirmation_gate_passed=not smoke and passes(run.metrics['views']),gate_passed=True,
                       confirmation_consumed=not smoke)
    run.record['interpretation']='Zero-update depth-one retrieval with supplied endpoint matching; no composition or learned binding claim.'
    run.record['follow_ups']='Stop. Successful fresh confirmation permits a separate mixed-depth representation audit/plan; no automatic training, halting or OOD.'
    return run.metrics
