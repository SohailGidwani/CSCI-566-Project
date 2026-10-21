"""ID-only fixed forced traces. Halting policy comparison follows next gate."""
import torch


@torch.no_grad()
def forced_metrics(model, tokens, targets, depths, cap=16, batch_size=32):
    if bool(((depths < 1) | (depths > 6)).any()):
        raise ValueError('OOD depths 7–12 remain sealed')
    if model.training:
        raise ValueError('Call eval() before forced evaluation')
    traces = torch.cat([model.rollout(batch, cap)[0].cpu() for batch in tokens.split(batch_size)])
    targets, depths = targets.cpu(), depths.cpu()
    probabilities = traces.softmax(-1)
    correct = traces.argmax(-1) == targets[:, None]
    true_probability = probabilities.gather(2, targets[:, None, None].expand(-1, cap, 1)).squeeze(-1)
    true_logit = traces.gather(2, targets[:, None, None].expand(-1, cap, 1)).squeeze(-1)
    wrong_logits = traces.clone()
    wrong_logits.scatter_(2, targets[:, None, None].expand(-1, cap, 1), float('-inf'))
    margin = true_logit-wrong_logits.max(-1).values
    flipped = (correct.cumsum(1) > 0) & ~correct
    ever = correct.any(1)
    return dict(examples=len(tokens), forced_trace_executed_steps=cap,
                accuracy_by_loop=correct.float().mean(0).tolist(),
                true_class_probability_by_loop=true_probability.mean(0).tolist(),
                logit_margin_by_loop=margin.mean(0).tolist(),
                accuracy_by_depth={str(int(k)): correct[depths == k].float().mean(0).tolist() for k in depths.unique()},
                peak_to_cap_drop=float(correct.float().mean(0).max()-correct[:, -1].float().mean()),
                ever_correct_then_wrong_fraction=float(flipped.any(1)[ever].float().mean()) if bool(ever.any()) else None,
                compute_note='Every forced trace executes cap layers; no expected/early-exit compute saving claimed')


def compare_policies(checkpoint, manifest, policies, caps=(8, 16)):
    raise NotImplementedError('Next gate: compare policies on one learned checkpoint, ID selection only')


def benchmark_latency(model, tokens, policy, cap, warmup=20, repeats=100):
    raise NotImplementedError('Next gate: M4 Pro only, synchronize and report batch-1 p50/p95')
