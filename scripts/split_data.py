"""Give every hospital a file with only its own images, as it would be in real life.

  python scripts/split_data.py --data data/features.npz --out data/hospitals
"""
import argparse
from pathlib import Path

import numpy as np

from fedderm import data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/features.npz"))
    ap.add_argument("--out", type=Path, default=Path("data/hospitals"))
    args = ap.parse_args()
    table = data.load(args.data)
    train = data.clean_split(table) == "train"
    args.out.mkdir(parents=True, exist_ok=True)
    for h, name in enumerate(data.HOSPITALS):
        own = train & (table.hospital == h)
        np.savez(args.out / f"{h}.npz", features=table.features[own], label=table.label[own],
                 lesion=table.lesion[own])
        print(f"{h}.npz: {name}, {own.sum()} training images")


if __name__ == "__main__":
    main()
