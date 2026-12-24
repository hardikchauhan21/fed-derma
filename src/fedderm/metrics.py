import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from fedderm.data import CLASSES, HOSPITALS, MELANOMA


@torch.inference_mode()
def predict(model, x):
    return torch.softmax(model(x), 1).numpy()


def recalls(labels, chance):
    said = chance.argmax(1)
    return np.array([(said[labels == c] == c).mean() if (labels == c).any() else np.nan
                     for c in range(len(CLASSES))])


def balanced_accuracy(labels, chance):
    return float(np.nanmean(recalls(labels, chance)))


def report(labels, chance, hospital=None):
    """Balanced accuracy counts every diagnosis equally, however rare."""
    per_class = recalls(labels, chance)
    out = {
        "balanced_accuracy": float(np.nanmean(per_class)),
        "accuracy": float((chance.argmax(1) == labels).mean()),
        "melanoma_recall": float(per_class[MELANOMA]),
        "melanoma_auc": float(roc_auc_score(labels == MELANOMA, chance[:, MELANOMA])),
    }
    if hospital is not None:
        each = [balanced_accuracy(labels[hospital == h], chance[hospital == h]) for h in range(len(HOSPITALS))]
        out |= {"by_hospital": each, "hospital_mean": float(np.mean(each)), "hospital_worst": float(np.min(each))}
    return out
