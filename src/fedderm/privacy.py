"""Two protections that keep different secrets.

Differential privacy (DP): limits what the final model can reveal about any single lesion.
Secure aggregation: hides each hospital's update from the server, which only learns the sum.
"""
import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from fedderm.data import CLASSES
from fedderm.model import scaled

# ---- Differential privacy -------------------------------------------------------------------------

ORDERS = list(range(2, 129))


def _log_sum(values):
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def epsilon(noise, sample_rate, steps, delta):
    """Privacy cost of `steps` noisy steps, each on a random `sample_rate` share of the lesions.

    Renyi DP of the subsampled Gaussian mechanism at whole orders (Mironov, Talwar, Zhang 2019), turned
    into (epsilon, delta) with the bound of Canonne, Kamath and Steinke (2020).
    """
    if noise == 0:
        return math.inf
    best = math.inf
    for a in ORDERS:
        if sample_rate == 1:
            rdp = a / (2 * noise**2)
        else:
            terms = [math.lgamma(a + 1) - math.lgamma(k + 1) - math.lgamma(a - k + 1)
                     + k * math.log(sample_rate) + (a - k) * math.log1p(-sample_rate)
                     + k * (k - 1) / (2 * noise**2) for k in range(a + 1)]
            rdp = _log_sum(terms) / (a - 1)
        best = min(best, steps * rdp + math.log1p(-1 / a) - (math.log(delta) + math.log(a)) / (a - 1))
    return max(best, 0.0)


def noise_for(target, sample_rate, steps, delta):
    """The smallest noise that keeps epsilon at or below the target."""
    low, high = 0.3, 0.6
    while epsilon(high, sample_rate, steps, delta) > target:
        low, high = high, high * 2
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if epsilon(middle, sample_rate, steps, delta) > target else (low, middle)
    return high


def train_privately(weights, rows, *, steps, lesions_per_step, noise, clip, lr, offsets, generator):
    """DP-SGD for the linear classifier. The protected unit is a lesion, not an image.

    Some lesions have 30 pictures. In each step a chosen lesion sends one of them, picked at random, and
    its gradient is cut to length `clip`, so no lesion can pull harder than another. A linear classifier's
    gradient for one image is error x features, so its length is known without building it.
    """
    lesions, owner = np.unique(rows.lesion, return_inverse=True)
    order = torch.from_numpy(np.argsort(owner, kind="stable"))
    sizes = torch.from_numpy(np.bincount(owner))
    first = torch.cumsum(sizes, 0) - sizes
    rate = min(1.0, lesions_per_step / len(lesions))
    for _ in range(steps):
        picked = torch.nonzero(torch.rand(len(lesions), generator=generator) < rate)[:, 0]
        which = (torch.rand(len(picked), generator=generator) * sizes[picked]).long()
        images = order[first[picked] + which]
        x = scaled(rows.x[images])
        size = len(CLASSES) * x.shape[1]
        scores = x @ weights[:size].view(len(CLASSES), -1).T + weights[size:] + offsets
        error = torch.softmax(scores, 1) - F.one_hot(rows.y[images], len(CLASSES))
        length = error.norm(dim=1) * (x.square().sum(1) + 1).sqrt()
        error = error * (clip / length.clamp_min(1e-12)).clamp_max(1)[:, None]
        total = torch.cat([(error.T @ x).reshape(-1), error.sum(0)])
        total = total + noise * clip * torch.randn(len(total), generator=generator)
        weights = weights - lr * total / (rate * len(lesions))
    return weights


# ---- Secure aggregation ---------------------------------------------------------------------------

SCALE = 2**32  # weights become whole numbers, because masks must cancel exactly


def new_key():
    private = X25519PrivateKey.generate()
    public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return private, public.hex()


def _mask(private, other_public, round_id, length):
    """The same random numbers for both hospitals of a pair, and for nobody else."""
    secret = private.exchange(X25519PublicKey.from_public_bytes(bytes.fromhex(other_public)))
    info = b"fedderm mask " + str(round_id).encode()
    key = HKDF(hashes.SHA256(), 32, salt=None, info=info).derive(secret)
    stream = Cipher(algorithms.ChaCha20(key, bytes(16)), mode=None).encryptor().update(bytes(8 * length))
    return np.frombuffer(stream, dtype="<u8")


def hide(update, me, private, public_keys, round_id):
    """Whole-number update plus one mask per other hospital. public_keys: {hospital: hex}, mine included."""
    hidden = np.round(np.asarray(update, dtype=np.float64) * SCALE).astype(np.int64).astype(np.uint64)
    for other, public in public_keys.items():
        if other != me:
            mask = _mask(private, public, round_id, len(hidden))
            hidden = hidden + mask if me < other else hidden - mask  # wraps around, so pairs cancel
    return hidden


def reveal_sum(hidden_updates):
    """Only works once every hospital of the round is in: the masks cancel and the sum is left."""
    total = np.zeros_like(hidden_updates[0])
    for hidden in hidden_updates:
        total = total + hidden
    return total.astype(np.int64) / SCALE


def fingerprint(public_keys):
    """Hospitals can read this aloud to each other to be sure that the server did not swap keys."""
    joined = "|".join(f"{name}:{key}" for name, key in sorted(public_keys.items()))
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def noisy_offsets(rows, strength, budget, generator):
    """Class offsets from lesion counts with Laplace noise, so the class mix does not give a lesion away."""
    _, first = np.unique(rows.lesion, return_index=True)
    counts = torch.bincount(rows.y[torch.from_numpy(first)], minlength=len(CLASSES)).double()
    uniform = torch.rand(len(counts), generator=generator, dtype=torch.double) - 0.5
    counts -= uniform.sign() * torch.log1p(-2 * uniform.abs()) / budget
    share = counts.clamp_min(1.0)
    return (strength * torch.log(share / share.sum())).float()
