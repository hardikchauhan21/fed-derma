"""Every experiment in the README. Each part adds its results to reports/study.json.

  python scripts/run_study.py leak methods new_hospital privacy --seeds 5
"""
import argparse
import dataclasses
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fedderm import data, privacy
from fedderm.metrics import balanced_accuracy, predict, report
from fedderm.model import get_weights, new_head, set_weights
from fedderm.training import METHODS, class_offsets, run, run_pooled

TABLE = None


def start_worker(path):
    global TABLE
    torch.set_num_threads(1)
    TABLE = data.load(path)


def everything(parts):
    return data.Rows(torch.cat([p.x for p in parts]), torch.cat([p.y for p in parts]),
                     np.concatenate([p.lesion for p in parts]))


def best_on_validation(train, val, every=5, hidden=256):
    """Run `train` and keep the round that does best on validation images. The test images stay untouched."""
    model, best = new_head(0, hidden=hidden), {"score": -1.0, "model": new_head(0, hidden=hidden)}

    def check(round_number, weights):
        if (round_number + 1) % every == 0:
            score = balanced_accuracy(val.y.numpy(), predict(set_weights(model, weights), val.x))
            if score > best["score"]:
                set_weights(best["model"], weights)
                best.update(score=score, round=round_number + 1)

    train(check)
    return best


def tested(best, table, part, extra=None):
    chosen = part == "test"
    chance = predict(best["model"], data.rows(table, chosen).x)
    out = report(table.label[chosen], chance, table.hospital[chosen])
    return out | {"round": best["round"], "validation": best["score"]} | (extra or {}), chance


def leak(seed):
    """The same model, trained and tested on the published split and on the clean one."""
    out = {}
    method = METHODS["FedAvg + adjusted"]
    for name, split in (("published split", data.original_split), ("clean split", data.clean_split)):
        part = split(TABLE, seed)
        hospitals, val = data.by_hospital(TABLE, part, "train"), data.rows(TABLE, part == "val")
        best = best_on_validation(lambda check, h=hospitals: run(new_head(seed), h, method, seed, check), val)
        result, chance = tested(best, TABLE, part)
        seen, y = data.shared_lesions(TABLE, part), TABLE.label[part == "test"]
        result["test_images_with_a_training_lesion"] = float(seen.mean())
        for label, rows in (("seen", seen), ("new", ~seen)):
            if rows.any():
                result[f"{label}_lesions"] = report(y[rows], chance[rows])
        out[name] = result
    return out


def methods(seed):
    part = data.clean_split(TABLE, seed)
    hospitals, val = data.by_hospital(TABLE, part, "train"), data.rows(TABLE, part == "val")
    val_each, test_each = data.by_hospital(TABLE, part, "val"), data.by_hospital(TABLE, part, "test")
    out = {}
    for name, method in METHODS.items():
        best = best_on_validation(lambda check, m=method: run(new_head(seed), hospitals, m, seed, check), val)
        out[name] = tested(best, TABLE, part)[0]
    pooled = everything(hospitals)
    for name, adjust in (("Pooled", 0.0), ("Pooled + adjusted", 1.0)):
        method = dataclasses.replace(METHODS["FedAvg"], adjust=adjust)
        best = best_on_validation(lambda check, m=method: run_pooled(new_head(seed), pooled, m, seed, check), val)
        out[name] = tested(best, TABLE, part)[0]
    alone, own = METHODS["FedAvg + adjusted"], []
    everywhere = []
    for h, rows in enumerate(hospitals):
        best = best_on_validation(
            lambda check, r=rows: run_pooled(new_head(seed), r, alone, seed, check), val_each[h])
        own.append(balanced_accuracy(test_each[h].y.numpy(), predict(best["model"], test_each[h].x)))
        everywhere.append(tested(best, TABLE, part)[0]["balanced_accuracy"])
    out["Each hospital alone"] = {"by_hospital": own, "hospital_mean": float(np.mean(own)),
                                  "hospital_worst": float(np.min(own)),
                                  "balanced_accuracy": float(np.mean(everywhere))}
    return out


def tuned_locally(seed, longest=10):
    """After federated training, each hospital goes on alone for a few passes over its own images.

    The number of passes, zero included, is chosen on the hospital's own validation images."""
    part = data.clean_split(TABLE, seed)
    hospitals, vals = data.by_hospital(TABLE, part, "train"), data.by_hospital(TABLE, part, "val")
    method = METHODS["SCAFFOLD + adjusted"]
    everyone = data.rows(TABLE, part == "val")
    shared = best_on_validation(lambda check: run(new_head(seed), hospitals, method, seed, check), everyone)
    start, own, passes = get_weights(shared["model"]), [], []
    tests = data.by_hospital(TABLE, part, "test")
    for train, val, test in zip(hospitals, vals, tests, strict=True):
        alone = dataclasses.replace(METHODS["FedAvg + adjusted"], rounds=longest)
        before = balanced_accuracy(val.y.numpy(), predict(shared["model"], val.x))
        best = best_on_validation(lambda check, r=train, m=alone: run_pooled(
            set_weights(new_head(0), start), r, m, seed, check), val, every=1)
        keep = best["score"] > before
        model = best["model"] if keep else shared["model"]
        passes.append(best["round"] if keep else 0)
        own.append(balanced_accuracy(test.y.numpy(), predict(model, test.x)))
    return {"by_hospital": own, "hospital_mean": float(np.mean(own)), "hospital_worst": float(np.min(own)),
            "passes": passes}


def new_hospital(seed):
    """Train on five hospitals, test on all images of the sixth."""
    out = {}
    part = data.clean_split(TABLE, seed)
    hospitals, vals = data.by_hospital(TABLE, part, "train"), data.by_hospital(TABLE, part, "val")
    for h, name in enumerate(data.HOSPITALS):
        out[name] = {}
        visitors = data.rows(TABLE, (TABLE.hospital == h)
                             & ~np.isin(TABLE.lesion, TABLE.lesion[TABLE.hospital != h]))
        for method in ("FedAvg", "FedAvg + adjusted"):
            others = [r for i, r in enumerate(hospitals) if i != h]
            val = everything([r for i, r in enumerate(vals) if i != h])
            best = best_on_validation(
                lambda check, o=others, m=METHODS[method]: run(new_head(seed), o, m, seed, check), val)
            chance = predict(best["model"], visitors.x)
            out[name][method] = report(visitors.y.numpy(), chance)
    return out


BUDGETS = {"epsilon 1": 1, "epsilon 3": 3, "epsilon 8": 8, "no limit": math.inf}


def with_privacy(seed, budgets=BUDGETS, rounds=60, steps=10, per_step=512, clip=1.0, lr=1.0):
    """Lesion-level differential privacy at every hospital. The last round is used: picking the best one on
    validation images would spend privacy that the budget does not count."""
    part = data.clean_split(TABLE, seed)
    hospitals, val = data.by_hospital(TABLE, part, "train"), data.rows(TABLE, part == "val")
    delta, for_counts, out = 1e-5, 0.2, {}
    share = torch.tensor([len(r) for r in hospitals], dtype=torch.float)
    share /= share.sum()
    for name, budget in budgets.items():
        generator = torch.Generator().manual_seed(seed)
        settings = []
        for r in hospitals:
            rate = min(1.0, per_step / len(np.unique(r.lesion)))
            private = math.isfinite(budget)
            noise = privacy.noise_for(budget - for_counts, rate, rounds * steps, delta) if private else 0.0
            offsets = privacy.noisy_offsets(r, 1.0, for_counts, generator) if private else class_offsets(r.y, 1.0)
            settings.append((noise, offsets))

        def train(check, settings=settings, generator=generator):
            weights = torch.zeros_like(get_weights(new_head(0, hidden=0)))
            for round_number in range(rounds):
                updates = [privacy.train_privately(
                    weights, r, steps=steps, lesions_per_step=per_step, noise=noise, clip=clip, lr=lr,
                    offsets=offsets, generator=generator) - weights
                    for r, (noise, offsets) in zip(hospitals, settings, strict=True)]
                weights = weights + share @ torch.stack(updates)
                check(round_number, weights)

        best = best_on_validation(train, val, every=rounds, hidden=0)
        out[name] = tested(best, TABLE, part, {"noise": [round(n, 2) for n, _ in settings], "delta": delta})[0]
    return out


PARTS = {"leak": leak, "methods": methods, "tuned_locally": tuned_locally, "new_hospital": new_hospital,
         "privacy": with_privacy}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parts", nargs="+", choices=PARTS)
    ap.add_argument("--data", type=Path, default=Path("data/features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("reports/study.json"))
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=start_worker, initargs=(args.data,)) as pool:
        for part in args.parts:
            runs = list(pool.map(PARTS[part], range(args.seeds)))
            saved = json.loads(args.out.read_text()) if args.out.exists() else {}
            args.out.parent.mkdir(exist_ok=True)
            args.out.write_text(json.dumps(saved | {part: runs}, indent=1) + "\n")
            print(part, "done", flush=True)


if __name__ == "__main__":
    main()
