"""The program each hospital runs next to its own images.

  python -m fedderm.hospital --number 0 --server http://localhost:8000 --data data/hospitals/0.npz
"""
import argparse
import os
import time
from pathlib import Path

import httpx
import numpy as np
import torch

from fedderm import data
from fedderm.messages import pack, unpack
from fedderm.model import get_weights, new_head
from fedderm.privacy import hide, new_key
from fedderm.training import METHODS, train_locally


def take_part(client, number, rows, method, seed=0, pause=0.5):
    """Join, then train and send a masked update every round until the server says it is finished."""
    model = new_head(seed)
    size = len(get_weights(model))
    private, public = new_key()
    client.post("/join", json={"public_key": public, "images": len(rows)}).raise_for_status()
    keys = None
    while True:
        plan = client.get("/plan").raise_for_status().json()
        if plan["state"] == "finished":
            break
        weights = client.get("/weights").raise_for_status()
        if plan["state"] == "waiting" or done(plan, weights):
            time.sleep(pause)
            continue
        if keys is None:
            keys = {int(h): k for h, k in plan["public_keys"].items()}
            if keys[number] != public:
                raise RuntimeError("The server passed on a different key for this hospital.")
            print(f"Hospital {number}: key check {plan['fingerprint']}", flush=True)
        shared = torch.from_numpy(unpack(weights.content, np.float32, size))
        round_number = plan["round"]
        generator = torch.Generator().manual_seed(1_000_003 * seed + 1_009 * round_number + number)
        local, _ = train_locally(model, shared, rows, method, generator)
        update = (local - shared).double().numpy() * (len(rows) / plan["images"])
        hidden = hide(update, number, private, keys, round_number)
        client.post(f"/updates/{round_number}", content=pack(hidden)).raise_for_status()
        while client.get("/plan").raise_for_status().json()["round"] == round_number:
            time.sleep(pause)
    final = client.get("/weights").raise_for_status()
    return torch.from_numpy(unpack(final.content, np.float32, size))


def done(plan, weights):
    """The round changed between the two requests, so ask again."""
    return int(weights.headers["X-Round"]) != plan["round"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--number", type=int, required=True)
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--data", type=Path, required=True, help="this hospital's own file")
    ap.add_argument("--out", type=Path, help="where to save the final weights (.npy)")
    ap.add_argument("--method", default="FedAvg + adjusted",
                    choices=[n for n, m in METHODS.items() if not m.scaffold])
    args = ap.parse_args()
    rows = data.load_own(args.data)
    headers = {"Authorization": f"Bearer {os.environ['HOSPITAL_TOKEN']}"}
    with httpx.Client(base_url=args.server, headers=headers, timeout=60) as client:
        weights = take_part(client, args.number, rows, METHODS[args.method])
    if args.out:
        np.save(args.out, weights.numpy())
    print(f"Hospital {args.number}: finished with {len(rows)} images", flush=True)


if __name__ == "__main__":
    main()
