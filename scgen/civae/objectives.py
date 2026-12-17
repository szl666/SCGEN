"""Probability mass on valid counts, neutral final pairs and population targets."""

import torch
from torch.nn import functional as F


def count_cost(logits, rows, counts):
    """Conditional probability of any feasible count, before applying Wyckoff."""
    valid = rows[..., 1:]
    x = logits[..., 1:].float()
    active = (counts > 0) & rows.gather(-1, counts[..., None]).squeeze(-1)
    cost = x.logsumexp(-1) - x.masked_fill(~valid, -1e9).logsumexp(-1)
    return cost, active


def charge_cost(el, ct, possible, wyck, close, classes, true_el, true_ct):
    """Sum p(Z|prefix) p(n|prefix,Z) over exactly closable final pairs.

    Only the charge constraint is relaxed. Keep ascending order, positive
    multiplicity and Wyckoff restrictions, also when computing denominators.
    """
    valid = wyck.clone()
    valid[:, 0] = False
    support = close & valid[:, None, :] & possible[:, :, None]
    i = torch.arange(len(el), device=el.device)
    active = (classes == 1) & support[i, true_el, true_ct]
    log_el = F.log_softmax(el.float().masked_fill(~possible, -1e9), 1)
    log_ct = F.log_softmax(ct.float().masked_fill(~valid[:, None, :], -1e9), 2)
    joint = log_el[:, :, None] + log_ct
    cost = -joint.masked_fill(~support, -1e9).flatten(1).logsumexp(1)
    return cost, active


def conditional_kl(logits, system, ref):
    member = F.one_hot(system, 7).float()
    n = member.sum(0)
    avg = (member.T @ logits.float().softmax(-1)) / n[:, None].clamp_min(1.0)
    per = (ref * (ref.log() - avg.clamp_min(1.0e-9).log())).sum(1)
    return (per * n).sum() / n.sum().clamp_min(1.0)


def distribution(logits, ref):
    """Jensen-Shannon divergence of the marginal plus conditional entropy."""
    p = logits.float().softmax(1)
    mean = p.mean(0)
    mix = (ref + mean) * 0.5

    def entropy(x):
        return -(x * x.clamp_min(1e-10).log()).sum(-1)

    return entropy(mix) - 0.5 * (entropy(ref) + entropy(mean)) + 0.025 * entropy(p).mean()


def latent(model, u, refs, systems, diverse):
    sg_logits = model.sg_out(model._hidden(u)[:, 0])
    sg = sg_logits.argmax(1)
    cls = model.cls_out(model._hidden(u, sg)[:, 1])
    out = dict(prior=conditional_kl(cls, systems[sg], refs[0]))
    if diverse:
        nel = model.nel_out(model._hidden(u, sg, cls.argmax(1))[:, 2])
        out["coverage"] = distribution(sg_logits, refs[1]) + distribution(nel, refs[2])
    return out


def risk(logits, good):
    return (logits.softmax(-1) * (~good).float()).sum(-1).mean()


def divergence(logits, ref):
    return (logits.softmax(-1) * (logits.log_softmax(-1) - ref.log_softmax(-1))).sum(-1).mean()
