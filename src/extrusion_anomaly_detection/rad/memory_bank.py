import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from tqdm import tqdm

from extrusion_anomaly_detection.data.dataset import Adam3DDataset
from extrusion_anomaly_detection.rad import BANK_DIR
from extrusion_anomaly_detection.rad.bank import MemoryBank
from extrusion_anomaly_detection.rad.model import (
    FeatureExtractor,
    collate,
    load_processor,
)

BATCH_SIZE = 16
NUM_WORKERS = 2
ROTATIONS = (0, 45, 90, 135, 180, 225, 270, 315)


class RotatedDataset(Dataset):
    """Every image of `dataset` at every angle: item i is image i % n rotated by
    angles[i // n] degrees."""

    def __init__(self, dataset, angles):
        self.dataset = dataset
        self.angles = tuple(angles)
        self.rows = dataset.rows

    def __len__(self):
        return len(self.dataset) * len(self.angles)

    def __getitem__(self, index):
        image, parameters = self.dataset[index % len(self.dataset)]
        angle = self.angles[index // len(self.dataset)]
        if angle:
            image = v2.functional.rotate(
                image, angle, interpolation=v2.InterpolationMode.BILINEAR
            )
        return image, parameters


def make_loader(dataset, extractor, batch_size=BATCH_SIZE):
    """DataLoader over `dataset` with the image processor of `extractor`."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=NUM_WORKERS,
        collate_fn=partial(collate, processor=load_processor(extractor.model_id)),
    )


def build_memory_bank(
    dataset, extractor, out_dir, batch_size=BATCH_SIZE, rotations=(0,)
):
    """Extract features for every image of `dataset` and write them to `out_dir`.

    Patches are written batch by batch into fp16 memmaps, so the full bank never
    has to fit in RAM. meta.json is written last and marks the bank as complete.
    With several rotations the patches of every image are stored at every angle
    (row r * n + i is image i at rotations[r]); the [CLS] bank keeps angle 0 only.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(dataset)
    source = RotatedDataset(dataset, rotations)

    loader = make_loader(source, extractor, batch_size)

    cls_bank = None
    patch_banks = {}
    offset = 0

    for pixel_values, _ in tqdm(loader, desc=f"features -> {out_dir}"):
        cls, patches = extractor.extract(pixel_values)
        b = cls.shape[0]

        if cls_bank is None:
            cls_bank = np.zeros((n, cls.shape[1]), dtype=np.float32)
            for layer, feats in patches.items():
                patch_banks[layer] = np.lib.format.open_memmap(
                    out_dir / f"patch_l{layer}.npy",
                    mode="w+",
                    dtype=np.float16,
                    shape=(len(source), *feats.shape[1:]),
                )

        if offset < n:
            cls_bank[offset : offset + b] = cls[: n - offset].cpu().numpy()
        for layer, feats in patches.items():
            patch_banks[layer][offset : offset + b] = feats.half().cpu().numpy()

        offset += b

    np.save(out_dir / "cls.npy", cls_bank)
    for bank in patch_banks.values():
        bank.flush()

    grid = list(next(iter(patch_banks.values())).shape[1:3])
    meta = {
        "model_id": extractor.model_id,
        "layers": list(extractor.layers),
        "grid": grid,
        "dim": extractor.hidden_size,
        "recentered": True,
        "n_images": n,
        "rotations": list(rotations),
        "img_paths": [row["img_path"] for row in dataset.rows],
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return MemoryBank.open(out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--out", type=Path, default=BANK_DIR)
    parser.add_argument("--rotations", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    extractor = FeatureExtractor(dtype=dtype).to(device)
    dataset = Adam3DDataset("train")

    bank = build_memory_bank(
        dataset,
        extractor,
        args.out,
        batch_size=args.batch_size,
        rotations=ROTATIONS if args.rotations else (0,),
    )

    grid_h, grid_w = bank.meta["grid"]
    print(
        f"saved {bank.n_images} images to {args.out}: layers {list(bank.layers)}, "
        f"{grid_h}x{grid_w} patches of dim {bank.meta['dim']}"
    )


if __name__ == "__main__":
    main()
