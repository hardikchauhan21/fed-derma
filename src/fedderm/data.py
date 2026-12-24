"""Six real hospital collections, and a split in which no lesion is on both sides."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

HOSPITALS = ["Barcelona", "Vienna (MoleMax)", "Vienna (modern)", "Queensland", "New York (MSK)", "Vienna (slides)"]
CLASSES = ["melanoma", "mole", "basal cell carcinoma", "actinic keratosis", "benign keratosis",
           "dermatofibroma", "vascular lesion", "squamous cell carcinoma"]
MELANOMA = 0


@dataclass
class Table:
    """One row per image."""
    features: np.ndarray
    label: np.ndarray
    hospital: np.ndarray
    lesion: np.ndarray
    original_split: np.ndarray

    def __len__(self):
        return len(self.label)


def load(path=Path("data/features.npz")):
    with np.load(path) as saved:
        return Table(*(saved[k] for k in ("features", "label", "hospital", "lesion", "original_split")))


def clean_split(table, seed=0):
    """'train', 'val' or 'test' per image, 70/10/20. All images of a lesion go to the same part."""
    strata = table.hospital * len(CLASSES) + table.label
    folds = StratifiedGroupKFold(10, shuffle=True, random_state=seed).split(table.label, strata, table.lesion)
    part = np.full(len(table), "train", dtype="<U5")
    for fold, (_, rows) in enumerate(folds):
        if fold < 3:
            part[rows] = "test" if fold < 2 else "val"
    return part


def original_split(table, seed=0):
    """The published split. A tenth of its training images, chosen at random, is used for validation."""
    part = table.original_split.astype("<U5").copy()
    train = np.flatnonzero(part == "train")
    part[np.random.default_rng(seed).permutation(train)[:len(train) // 10]] = "val"
    return part


def shared_lesions(table, part, first="train", second="test"):
    """For each image in `second`: is another picture of the same lesion in `first`?"""
    return np.isin(table.lesion[part == second], table.lesion[part == first])


@dataclass
class Rows:
    x: torch.Tensor
    y: torch.Tensor
    lesion: np.ndarray

    def __len__(self):
        return len(self.y)


def rows(table, chosen):
    return Rows(torch.from_numpy(table.features[chosen].astype(np.float32)),
                torch.from_numpy(table.label[chosen].astype(np.int64)), table.lesion[chosen])


def load_own(path):
    """One hospital's training images, from a file made by scripts/split_data.py."""
    with np.load(path) as saved:
        return Rows(torch.from_numpy(saved["features"].astype(np.float32)),
                    torch.from_numpy(saved["label"].astype(np.int64)), saved["lesion"])


def by_hospital(table, part, name):
    return [rows(table, (part == name) & (table.hospital == h)) for h in range(len(HOSPITALS))]
