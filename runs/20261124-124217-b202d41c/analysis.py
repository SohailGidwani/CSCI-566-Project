"""Verify040 and summarize existing arrays only: no model/optimizer construction or forward."""
from pathlib import Path
import hashlib
import json
import math
import random
import sys
import torch
from src.runtime import ROOT,LEAD,Run,digest,load_config
from src.sequence_pilot import SOURCES,PREPARE,preparation,make_inputs,summarize,summarize_opportunity,learning_passes,resolve_solver_budget
from src.binding_ablation import source_hashes
from src.serialization import file_hash

torch.set_num_threads(1)
rid='20261124-122911-08e5cf20';p=ROOT/'runs'/rid
r=json.loads((p/'run.json').read_text());m=json.loads((p/'metrics.json').read_text());c=load_config(p/'config.yaml')
assert r['status']=='ok' and r['device']=='mps' and r['dtype']=='float32' and r['seed']==566
assert r['request_path']=='queue/040-sequence-mask-pilot.yaml' and (p/'request.yaml').read_bytes()==(ROOT/'queue/done/040-sequence-mask-pilot.yaml').read_bytes()
assert r['config_hash']==digest(c) and r['source_hash']==digest(r['source_files'])
assert all(r['source_files'][k]==v for k,v in source_hashes(SOURCES).items())
assert all(file_hash(p/'source'/name)==value for name,value in r['source_files'].items())
assert json.loads((ROOT/f'notes/runs/{rid}.md').read_text().split('```json\n')[1].split('\n```')[0])==m
assert not list((ROOT/'queue').glob('*.yaml')) and not list((ROOT/'queue/running').glob('*.yaml'))
bank,prepared,pr=preparation(ROOT);data=make_inputs(c,bank)
assert torch.load(p/'bank.pt',map_location='cpu',weights_only=True)==bank
assert m['bank_sha256']==file_hash(p/'bank.pt') and m['bank_identity']==digest(bank)
assert c['training']['steps']==resolve_solver_budget({k:prepared['conditions'][k]['calibrate']['seconds_per_step'] for k in ('parallel','sequential')})==8000
assert m['confirmation_predictions']==0 and m['halting_head_trained'] is False
assert m['populations']=={k:dict(examples=len(v['tokens']),unique_examples=len(torch.unique(v['tokens'],dim=0))) for k,v in data.items()}
assert sorted(t.name for t in (p/'traces').glob('*'))==sorted([f'{k}-history.pt' for k in ('parallel','sequential')]+[f'{k}-{role}-{pool}.pt' for k in ('parallel','sequential') for role in ('selected','final') for pool in ('train','selection','pseudo_ood')])

def same(actual,expected):
    if isinstance(expected,dict):return isinstance(actual,dict) and all(k in actual and same(actual[k],v) for k,v in expected.items())
    if isinstance(expected,list):return isinstance(actual,list) and len(actual)==len(expected) and all(same(a,b) for a,b in zip(actual,expected))
    if isinstance(expected,float):return math.isclose(actual,expected,rel_tol=1e-6,abs_tol=1e-6)
    return actual==expected

summary={};head_states=[]
for condition in ('parallel','sequential'):
    row=m['conditions'][condition]
    assert row['steps']==8000 and row['unique_parameters']==265863
    assert row['initial_parameter_hash']=='5e849177d9c1e6adb381fb7f17a5b0130b60e0e1f24cc722a7f14f4e9067cfe2'
    history=p/f'traces/{condition}-history.pt';assert file_hash(history)==row['history_sha256']
    h=torch.load(history,map_location='cpu',weights_only=True)
    assert h['steps']==8000 and len(h['loss_history'])==8000 and all(math.isfinite(v) for v in h['loss_history'])
    assert h['checks']==row['progress'] and [v['step'] for v in h['checks']]==list(range(250,8001,250))
    g=torch.Generator().manual_seed(566);hr=random.Random(566)
    for _ in range(8000):torch.randperm(3456,generator=g)
    assert torch.equal(g.get_state(),h['index_rng_state'])
    assert h['horizon_history']==[hr.randint(1,8) for _ in range(8000)]
    assert digest(h['horizon_history'])==row['horizon_sequence_sha256']
    assert hashlib.sha256(g.get_state().numpy().tobytes()).hexdigest()==row['index_rng_state_sha256']
    chosen=min(row['progress'],key=lambda v:v['selection_macro_ce'])
    assert chosen['step']==row['selected_step'] and chosen['selection_macro_ce']==row['selected_macro_ce']
    counts=torch.bincount(data['train']['targets'][condition],minlength=6)
    assert counts.tolist()==row['constant_baseline']['unique_training_label_counts'] and int(counts.argmax())==row['constant_baseline']['selected_class']
    summary[condition]=dict(selected_step=row['selected_step'],selected_macro_CE=row['selected_macro_ce'],roles={})
    for role in ('selected','final'):
        result=row[role];cp_path=p/f'checkpoints/{condition}-{role}.pt'
        assert file_hash(cp_path)==result['checkpoint_id']
        cp=torch.load(cp_path,map_location='cpu',weights_only=True)
        assert cp['condition']==condition and cp['steps']==result['step'] and cp['source_hash']==r['source_hash'] and cp['config_hash']==digest(c) and cp['bank_sha256']==m['bank_sha256']
        assert all(torch.isfinite(v).all() for v in cp['model'].values())
        head_states.append({k:v for k,v in cp['model'].items() if k.startswith('halt_head.')})
        for pool in ('train','selection','pseudo_ood'):
            path=p/f'traces/{condition}-{role}-{pool}.pt';assert file_hash(path)==result[pool]['trace_sha256']
            t=torch.load(path,map_location='cpu',weights_only=True);d=data[pool]
            assert torch.equal(t['tokens'],d['tokens']) and torch.equal(t['targets'],d['targets'][condition])
            assert t['checkpoint_id']==result['checkpoint_id'] and t['logits'].shape==(len(d['tokens']),16,6) and t['raw_halt_logits'].shape==(len(d['tokens']),16)
            assert torch.isfinite(t['logits']).all() and torch.isfinite(t['raw_halt_logits']).all()
            assert same(result[pool],summarize(t['logits'],t['targets'],d['lengths']))
            assert result[pool]['constant_accuracy']==float(d['targets'][condition].eq(int(counts.argmax())).double().mean())
            if pool=='selection':
                assert same(result['opportunity'],summarize_opportunity(t['logits'],t['targets'],d['lengths']))
                assert math.isclose(result[pool]['macro_ce_by_loop'][7],row['selected_macro_ce'] if role=='selected' else row['progress'][-1]['selection_macro_ce'],abs_tol=1e-5)
        summary[condition]['roles'][role]=dict(
            step=result['step'],train8=result['train']['accuracy_by_loop'][7],selection8=result['selection']['accuracy_by_loop'][7],selection16=result['selection']['accuracy_by_loop'][15],
            selection_correct8=result['selection']['correct_by_loop'][7],selection_examples=result['selection']['examples'],
            by_length_selection_correct8={k:v['correct_by_loop'][7] for k,v in result['selection']['by_length'].items()},
            by_length_train_accuracy8={k:v['accuracy_by_loop'][7] for k,v in result['train']['by_length'].items()},
            training_selected_constant_selection_accuracy=result['selection']['constant_accuracy'],
            pseudo_ood_accuracy8={k:v['accuracy_by_loop'][7] for k,v in result['pseudo_ood']['by_length'].items()},
            opportunity=result['opportunity'])
    assert learning_passes(row)==m['learning_gate_by_condition'][condition]
    assert row['selected']['opportunity']['gate_passed']==m['opportunity_gate_by_condition'][condition]
    summary[condition].update(learning_gate=m['learning_gate_by_condition'][condition],opportunity_gate=m['opportunity_gate_by_condition'][condition])
# No head training or accidental optimizer update of the unused head.
prior_cp=torch.load(ROOT/f'runs/{PREPARE}/checkpoints/parallel-overfit.pt',map_location='cpu',weights_only=True)
assert all(torch.equal(state[k],prior_cp['model'][k]) for state in head_states for k in state)
for key in ('initial_parameter_hash','steps','horizon_sequence_sha256','index_rng_state_sha256'):
    assert m['conditions']['parallel'][key]==m['conditions']['sequential'][key]
assert m['candidate_gate_passed'] is False and not any(m['learning_gate_by_condition'].values()) and not any(m['opportunity_gate_by_condition'].values())

config=dict(stage='cached_analysis',seed=566,source_run=rid,analysis='cached040arraysonly')
command=f'{sys.executable} -c "exec(open(\'/private/tmp/csci566-verify-sequence-pilot-result.py\').read())"'
with Run(config,'Verify040 and summarize recorded solver-learning failure without model execution',LEAD,command,member=LEAD) as run:
    script=Path('/private/tmp/csci566-verify-sequence-pilot-result.py').read_bytes();(run.path/'analysis.py').write_bytes(script)
    run.record.update(device='cpu',dtype='float32',analysis_script_sha256=hashlib.sha256(script).hexdigest(),
        interpretation='Both predeclared learning and opportunity gates failed. Mask restored tiny-fit mechanics but reliable held-out composition was not established. Learned stopping remains untested.',
        follow_ups='Close040; preserve failures/checkpoints. No automatic head training, confirmation, seed replacement or longer run. Prepare source-bound final figures and seek TA scope guidance.')
    run.metrics.update(source_run=rid,source_record_sha256=file_hash(p/'run.json'),source_metrics_sha256=file_hash(p/'metrics.json'),
        stage='auxiliary_pilot_cached_analysis',splits=['training','ID_selection','pseudo_OOD_tuning'],model_executions=0,new_predictions=0,optimizer_steps=0,
        confirmation_predictions=0,verified_checkpoints=4,verified_raw_traces=12,verified_histories=2,matched_schedules=True,raw_head_untrained_unchanged=True,
        candidate_gate_passed=False,conditions=summary,source_wall_seconds=r['wall_seconds'],source_peak_process_rss_mb=r['peak_process_rss_mb'],
        study_real_wall_seconds_to_date=pr['wall_seconds']+r['wall_seconds'])
print('Verified040: exact sources/config/request/bank/golds, four checkpoints,12finite16looptraces, paired8000update histories, macroselectedroles, all metrics/notes and failed gates. Zero model executions.')
print('Cached verification run:',run.run_id)
for k,v in summary.items():
    print(k,'selectedstep',v['selected_step'],'train8',v['roles']['selected']['train8'],'selection8',v['roles']['selected']['selection8'],'constantselection',v['roles']['selected']['training_selected_constant_selection_accuracy'],'gates',v['learning_gate'],v['opportunity_gate'])
