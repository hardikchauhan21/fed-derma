"""A real run on one computer: a server and six hospital programs that only talk over HTTP.

  python scripts/split_data.py && python scripts/run_demo.py --rounds 20

Afterwards it checks that every hospital holds the same model, that this model equals the one from the
simulation (scripts/run_study.py uses the same training code), and scores it on the test images.
"""
import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import torch

from fedderm import data
from fedderm.metrics import predict, report
from fedderm.model import new_head, set_weights
from fedderm.training import METHODS, run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--data", type=Path, default=Path("data"))
    args = ap.parse_args()
    here = f"http://127.0.0.1:{args.port}"
    tokens = [secrets.token_hex(16) for _ in data.HOSPITALS]
    quiet = os.environ | {"OMP_NUM_THREADS": "1"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "fedderm.server:app", "--port", str(args.port),
         "--log-level", "warning"],
        env=quiet | {"ROUNDS": str(args.rounds),
                     "HOSPITAL_TOKENS": ",".join(f"{i}:{t}" for i, t in enumerate(tokens))})
    try:
        for _ in range(120):
            try:
                httpx.get(here + "/health").raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(0.5)
        start = time.time()
        with tempfile.TemporaryDirectory() as folder:
            outputs = [Path(folder) / f"{i}.npy" for i in range(len(tokens))]
            programs = [subprocess.Popen(
                [sys.executable, "-m", "fedderm.hospital", "--number", str(i), "--server", here,
                 "--data", str(args.data / "hospitals" / f"{i}.npz"), "--out", str(out)],
                env=quiet | {"HOSPITAL_TOKEN": tokens[i]}) for i, out in enumerate(outputs)]
            if any(p.wait() for p in programs):
                sys.exit("A hospital program failed.")
            models = [np.load(out) for out in outputs]
    finally:
        server.terminate()
    seconds = time.time() - start

    table = data.load(args.data / "features.npz")
    part = data.clean_split(table)
    last = {}
    simulated = METHODS["FedAvg + adjusted"]
    simulated = type(simulated)(**{**simulated.__dict__, "rounds": args.rounds})
    torch.set_num_threads(1)  # as in the hospital programs, so rounding is the same
    run(new_head(0), data.by_hospital(table, part, "train"), simulated, 0,
        lambda _, weights: last.update(weights=weights.clone()))
    test = part == "test"
    model = set_weights(new_head(0), torch.from_numpy(models[0]))
    scores = report(table.label[test], predict(model, data.rows(table, test).x), table.hospital[test])
    difference = float(np.abs(models[0] - last["weights"].numpy()).max())
    result = {"rounds": args.rounds, "seconds": round(seconds, 1),
              "all_hospitals_hold_the_same_model": all(np.array_equal(models[0], m) for m in models),
              "largest_weight_difference_from_simulation": difference,
              "balanced_accuracy": scores["balanced_accuracy"], "melanoma_auc": scores["melanoma_auc"]}
    Path("reports/demo.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
