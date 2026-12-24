"""What one hospital does with its own images during a round, and how the server combines the results."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fedderm.data import CLASSES
from fedderm.model import get_weights, set_weights


@dataclass(frozen=True)
class Method:
    name: str
    mu: float = 0.0  # FedProx: pull towards the shared model
    scaffold: bool = False  # SCAFFOLD: correct for each hospital's own direction
    adjust: float = 0.0  # logit adjustment: how strongly to allow for the hospital's own class mix
    lr: float = 0.02
    batch: int = 64
    epochs: int = 1
    rounds: int = 40
    weight_decay: float = 1e-4


METHODS = {m.name: m for m in (
    Method("FedAvg"),
    Method("FedProx", mu=0.1),
    Method("SCAFFOLD", scaffold=True),
    Method("FedAvg + adjusted", adjust=1.0),
    Method("SCAFFOLD + adjusted", scaffold=True, adjust=1.0),
)}


def class_offsets(labels, strength):
    """log(share of each class at this hospital). Added to the scores in training only.

    A hospital with 94% moles would otherwise teach the shared model to say "mole". A class that the
    hospital has never seen gets a very low offset, so the hospital does not push it down for the others.
    """
    share = torch.bincount(labels, minlength=len(CLASSES)).float()
    return strength * torch.log((share + 1e-3) / (share + 1e-3).sum())


def train_locally(model, start, rows, method, generator, control=None):
    """Train a copy of the shared weights on one hospital's images. Returns (weights, number of steps)."""
    set_weights(model, start)
    params = list(model.parameters())
    offsets = class_offsets(rows.y, method.adjust) if method.adjust else 0.0
    shared = [p.detach().clone() for p in params]
    corrections = None
    if control is not None:
        pieces = control.split([p.numel() for p in params])
        corrections = [c.view_as(p) for c, p in zip(pieces, params, strict=True)]
    steps = 0
    for _ in range(method.epochs):
        for chosen in torch.randperm(len(rows), generator=generator).split(method.batch):
            loss = F.cross_entropy(model(rows.x[chosen], generator) + offsets, rows.y[chosen])
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for i, (p, g) in enumerate(zip(params, grads, strict=True)):
                    g = g + method.weight_decay * p + method.mu * (p - shared[i])
                    p -= method.lr * (g + corrections[i] if corrections else g)
            steps += 1
    return get_weights(model), steps


def run(model, hospitals, method, seed=0, after_round=None):
    """Federated training in one process. hospitals: a list of Rows. Returns the final shared weights."""
    weights = get_weights(model)
    share = torch.tensor([len(h) for h in hospitals], dtype=torch.float)
    share /= share.sum()
    controls = torch.zeros(len(hospitals), len(weights)) if method.scaffold else None
    for round_number in range(method.rounds):
        updates = []
        shared_control = share @ controls if method.scaffold else None
        for h, rows in enumerate(hospitals):
            generator = torch.Generator().manual_seed(1_000_003 * seed + 1_009 * round_number + h)
            control = shared_control - controls[h] if method.scaffold else None
            local, steps = train_locally(model, weights, rows, method, generator, control)
            if method.scaffold:
                controls[h] += -shared_control + (weights - local) / (steps * method.lr)
            updates.append(local - weights)
        weights = weights + share @ torch.stack(updates)
        if after_round:
            after_round(round_number, weights)
    return weights


def run_pooled(model, rows, method, seed=0, after_round=None):
    """The comparison that privacy rules out: all images in one place, or one hospital on its own."""
    return run(model, [rows], method, seed, after_round)
