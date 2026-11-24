import unittest
from unittest.mock import patch

import torch
from src.models.recurrent import RecurrentTransformer
from src.runtime import seed_all
from src.sequence_diagnostic import encode_sequence


def batch():
    return torch.tensor([encode_sequence([1]),encode_sequence([2,3,4,5])])


class MaskedSequenceTests(unittest.TestCase):
    def model(self,device='cpu'):
        from src.models.masked_sequence import MaskedSequenceTransformer
        seed_all(566)
        return MaskedSequenceTransformer(32,4,128,0.).to(device)

    def test_same_initial_parameters_and_strict_legacy_checkpoint_loading(self):
        model=self.model();seed_all(566);legacy=RecurrentTransformer(32,4,128,0.)
        self.assertEqual(list(model.state_dict()),list(legacy.state_dict()))
        self.assertTrue(all(torch.equal(v,legacy.state_dict()[k]) for k,v in model.state_dict().items()))
        model.load_state_dict(legacy.state_dict(),strict=True)

    def test_padding_cannot_influence_active_states_across_recurrences(self):
        model=self.model().eval();x=batch();e=model.encode(x);changed=e.clone();mask=x==7
        changed[mask]=torch.randn_like(changed[mask])*50
        a=torch.zeros_like(e);b=a.clone()
        with torch.no_grad():
            for _ in range(4):
                a,ya,ha=model.step_with_mask(a,e,mask)
                b,yb,hb=model.step_with_mask(b,changed,mask)
                torch.testing.assert_close(a[~mask],b[~mask],atol=2e-6,rtol=2e-6)
                torch.testing.assert_close(ya,yb,atol=2e-6,rtol=2e-6)
                torch.testing.assert_close(ha,hb,atol=2e-6,rtol=2e-6)
        with patch.object(model,'step_with_mask',wraps=model.step_with_mask) as step:
            logits,raw=model.rollout(x,4)
            self.assertEqual(step.call_count,4)
            self.assertTrue(all(torch.equal(call.args[2],mask) for call in step.call_args_list))
            torch.testing.assert_close(logits[:,-1],ya)
            torch.testing.assert_close(raw[:,-1],ha)
        with torch.no_grad():
            one,_=model.rollout(x[:1],4);two,_=model.rollout(x[1:],4)
        torch.testing.assert_close(logits,torch.cat([one,two]),atol=2e-6,rtol=2e-6)

    def test_canonical_encoding_and_mask_shape_are_enforced(self):
        model=self.model()
        cases=[]
        for col,value in ((99,7),(0,8),(10,1),(2,6)):
            bad=batch();bad[0,col]=value;cases.append(bad)
        cases.extend([torch.tensor([encode_sequence([1]*6)])[:,:99],batch().float(),{'depth':4}])
        bad=batch();bad[0]=torch.tensor([0]*7+[6]+[7]*91+[8]);cases.append(bad)
        for x in cases:
            with self.subTest(x=type(x)),self.assertRaises((TypeError,ValueError)):model.rollout(x,1)
        e=model.encode(batch())
        for mask in (torch.ones(2,100,dtype=torch.bool),torch.zeros(2,99,dtype=torch.bool),torch.zeros(2,100)):
            with self.assertRaises(ValueError):model.step_with_mask(torch.zeros_like(e),e,mask)
        for cap in (0,True,1.5):
            with self.assertRaises(ValueError):model.rollout(batch(),cap)
        with self.assertRaises(NotImplementedError):model.rollout(batch(),1,force_all=False)

    def test_cpu_gradients_are_finite_and_pad_embedding_gets_no_gradient(self):
        model=self.model();logits,raw=model.rollout(batch(),4)
        torch.nn.functional.cross_entropy(logits[:,-1],torch.tensor([1,2])).backward()
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(raw).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertEqual(float(model.token_embedding.weight.grad[7].abs().max()),0.)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS unavailable')
    def test_mps_masked_sequence_has_finite_gradients(self):
        model=self.model('mps');logits,raw=model.rollout(batch().to('mps'),4)
        torch.nn.functional.cross_entropy(logits[:,-1],torch.tensor([1,2],device='mps')).backward()
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(raw).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
