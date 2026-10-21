"""Frozen interfaces for the next stage. No halting experiments yet."""


def stop_distribution(halt_logits):
    """Return (stop_mass, log_stop_mass, survival_before_step), each [B,T]."""
    raise NotImplementedError("Next gate: log-space tail-collapsed halting math and gradient tests")


def geometric_prior(alpha, max_steps, device=None):
    """Return a tail-collapsed geometric prior [T] on the same support."""
    raise NotImplementedError("Next gate: prior and terminal-tail tests")


def ponder_loss(step_logits, halt_logits, targets, alpha, beta):
    """Expected per-step CE + beta KL(p||g); no extra step penalty."""
    raise NotImplementedError("Next gate: probability and extreme-logit tests before warm-start")
