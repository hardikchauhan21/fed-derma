"""The part that is trained and shared: a small classifier on top of frozen image features."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from fedderm.data import CLASSES


class Head(nn.Module):
    def __init__(self, inputs=1536, hidden=256, dropout=0.3):
        """hidden=0 gives a plain linear classifier. Privacy noise grows with size, so it is used there."""
        super().__init__()
        self.first = nn.Linear(inputs, hidden) if hidden else None
        self.last, self.dropout = nn.Linear(hidden or inputs, len(CLASSES)), dropout

    def forward(self, x, generator=None):
        x = scaled(x)
        if self.first is not None:
            x = torch.relu(self.first(x))
        if generator is not None and self.dropout:  # only in training
            x = x * (torch.rand(x.shape, generator=generator) >= self.dropout) / (1 - self.dropout)
        return self.last(x)


def scaled(x):
    """Every image's features get mean 0 and spread 1, without numbers learned from other images."""
    return F.layer_norm(x, x.shape[-1:])


def new_head(seed, inputs=1536, **options):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return Head(inputs, **options)


def get_weights(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_weights(model, vector):
    start = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(vector[start:start + p.numel()].view_as(p))
            start += p.numel()
    return model
