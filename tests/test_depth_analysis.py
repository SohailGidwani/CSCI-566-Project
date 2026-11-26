import unittest

import torch


def fixture():
    """Two depths, six examples per split; condition 'parallel' only."""
    tokens=torch.arange(12*100,dtype=torch.int64).reshape(12,100)
    depths=torch.tensor([1,1,1,2,2,2,1,1,1,2,2,2])
    targets=torch.tensor([3,3,0,3,1,2,3,0,0,1,3,3])
    bank={'train':{'tokens':tokens[:6],'depths':depths[:6],'targets':{'parallel':targets[:6]}},
          'validation':{'tokens':tokens[6:],'depths':depths[6:],'targets':{'parallel':targets[6:]}}}
    def trace(rows,preds):
        logits=torch.zeros(len(rows),16,6);logits[torch.arange(len(rows)),7,torch.tensor(preds)]=5.
        return {'tokens':tokens[rows],'targets':targets[rows],'logits':logits}
    # Trace rows deliberately out of bank order: matching must use tokens, not position.
    traces={('selected','train'):trace([2,1,0,5,4,3],[0,3,3,2,1,3]),('selected','validation_id'):trace([11,6,7,8,9,10],[3,3,0,1,1,3])}
    def block(correct,const):
        return {'by_depth':{str(d):{'examples':3,'loops':{'8':{'correct':c}}} for d,c in correct.items()},'constant_accuracy':const}
    metrics={'conditions':{'parallel':{'constant_baseline':{'selected_class':3,'training_counts':[1,1,1,3,0,0]},
        'selected':{'train':block({1:3,2:3},.5),'validation_id':block({1:2,2:3},.5)}}}}
    return bank,traces,metrics


class DepthAnalysisTests(unittest.TestCase):
    def test_counts_and_baseline_by_depth_match_logged_metrics(self):
        from scripts.depth_analysis import by_depth
        bank,traces,metrics=fixture()
        rows=by_depth(bank,traces,metrics,'parallel',roles=('selected',))
        val=rows['selected']['validation_id']
        self.assertEqual(val['1'],dict(correct=2,examples=3,accuracy=2/3,baseline_correct=1,baseline=1/3))
        self.assertEqual(val['2']['baseline_correct'],2)
        self.assertEqual(rows['constant_class'],3)

    def test_disagreement_with_logged_counts_is_rejected(self):
        from scripts.depth_analysis import by_depth
        bank,traces,metrics=fixture()
        metrics['conditions']['parallel']['selected']['validation_id']['by_depth']['1']['loops']['8']['correct']=3
        with self.assertRaisesRegex(ValueError,'logged'):by_depth(bank,traces,metrics,'parallel',roles=('selected',))

    def test_wrong_constant_class_or_baseline_is_rejected(self):
        from scripts.depth_analysis import by_depth
        bank,traces,metrics=fixture()
        metrics['conditions']['parallel']['constant_baseline']['selected_class']=0
        with self.assertRaisesRegex(ValueError,'constant'):by_depth(bank,traces,metrics,'parallel',roles=('selected',))
        bank,traces,metrics=fixture()
        metrics['conditions']['parallel']['selected']['validation_id']['constant_accuracy']=.9
        with self.assertRaisesRegex(ValueError,'constant'):by_depth(bank,traces,metrics,'parallel',roles=('selected',))


    def test_build_passes_each_rule_its_own_traces(self):
        from unittest.mock import patch
        import scripts.depth_analysis as da
        bank,traces,metrics=fixture()
        seen=[]
        def fake(bank_,traces_,metrics_,cond,roles=da.ROLES):
            seen.append(sorted(traces_));return {'constant_class':3}
        with patch.object(da,'load',return_value=(bank,{'parallel':traces,'sequential':traces},metrics)),patch.object(da,'by_depth',side_effect=fake),\
             patch.object(da,'depth_one_only',side_effect=RuntimeError('stop after by_depth')):
            import tempfile
            with tempfile.TemporaryDirectory() as tmp,self.assertRaisesRegex(RuntimeError,'stop'):da.build(out=tmp)
        self.assertEqual(seen,[sorted(traces)]*2)


if __name__=='__main__':
    unittest.main()
