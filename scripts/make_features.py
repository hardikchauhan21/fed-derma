"""Turn every image into a feature vector with a frozen DINOv2 network. Each hospital could do this alone.

  python scripts/make_features.py --parquet data/raw --backbone facebook/dinov2-base --out data/features.npz

data/raw holds the two files of huggingface.co/datasets/flwrlabs/fed-isic2019 (named train*, test*) and
ISIC_2019_Training_Metadata.csv from the ISIC archive, which says which images show the same lesion.
"""
import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import Dinov2Model

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def read(content):
    image = Image.open(io.BytesIO(content)).convert("RGB").resize((224, 224), Image.BICUBIC)
    return (torch.from_numpy(np.array(image)).permute(2, 0, 1) / 255 - MEAN) / STD


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--backbone", default="facebook/dinov2-base")
    ap.add_argument("--out", type=Path, default=Path("data/features.npz"))
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    model = Dinov2Model.from_pretrained(args.backbone).eval()
    features, rows = [], []
    for split in ("train", "test"):
        table = pq.read_table(next(args.parquet.glob(f"*{split}*.p*q*")))
        images = table["image"].to_pylist()
        rows.append(pd.DataFrame({
            "image": [Path(r["path"]).stem for r in images], "hospital": table["center"].to_numpy(),
            "label": table["label"].to_numpy(), "original_split": split}))
        for start in range(0, len(images), args.batch):
            x = torch.stack([read(r["bytes"]) for r in images[start:start + args.batch]])
            with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
                tokens = model(x).last_hidden_state.float()
            # The summary token and the average patch say different things, so keep both.
            features.append(torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], 1).numpy().astype(np.float16))
            if start % (args.batch * 20) == 0:
                print(split, start, len(images), flush=True)
    rows = pd.concat(rows, ignore_index=True)
    lesions = pd.read_csv(next(args.parquet.glob("*Metadata*.csv"))).set_index("image")["lesion_id"]
    rows["lesion"] = lesions.reindex(rows["image"]).to_numpy()
    if rows["lesion"].isna().any():
        raise SystemExit("Some images have no lesion number, so a clean split is impossible.")
    columns = {c: rows[c].to_numpy() if rows[c].dtype.kind in "iu" else rows[c].to_numpy(dtype=str) for c in rows}
    np.savez(args.out, features=np.concatenate(features), **columns)


if __name__ == "__main__":
    main()
