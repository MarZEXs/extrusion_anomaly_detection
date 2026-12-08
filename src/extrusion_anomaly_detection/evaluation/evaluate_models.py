import argparse
from pathlib import Path

import polars as pl
import torch
from matplotlib.figure import Figure
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import AutoImageProcessor

from extrusion_anomaly_detection.data.dataset import Adam3DDataset
from extrusion_anomaly_detection.dinomaly2.model import BACKBONE, Dinomaly2
from extrusion_anomaly_detection.dinomaly2.model import MODEL_PATH as DINOMALY2_PATH
from extrusion_anomaly_detection.efficientAD import MODEL_PATH as EFFICIENTAD_PATH
from extrusion_anomaly_detection.efficientAD.model import EfficientAD
from extrusion_anomaly_detection.efficientAD.train import normalize, prepare
from extrusion_anomaly_detection.rad.model import RADModel, load_processor

RESULTS_DIR = Path("results")
IMAGES_DIR = RESULTS_DIR / "images"


def load_weights(model, path, device):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def load_models(device):
    """{name: (model, preprocess)}: preprocess turns raw uint8 images
    [B, 3, H, W] into the model input."""
    dtype = torch.float16 if device == "cuda" else torch.float32
    rad_processor = load_processor()
    dinomaly2_processor = AutoImageProcessor.from_pretrained(
        BACKBONE, do_center_crop=False
    )
    return {
        "RAD": (
            RADModel(dtype=dtype).to(device).eval(),
            lambda x: rad_processor(images=x, return_tensors="pt").pixel_values,
        ),
        "Dinomaly2": (
            load_weights(Dinomaly2(), DINOMALY2_PATH, device),
            lambda x: dinomaly2_processor(list(x), return_tensors="pt").pixel_values,
        ),
        "EfficientAD": (
            load_weights(EfficientAD(), EFFICIENTAD_PATH, device),
            lambda x: normalize(torch.stack([prepare(image) for image in x])),
        ),
    }


@torch.inference_mode()
def run_models(models, loader, device):
    """Anomaly maps {name: [N, H, W]} and scores {name: [N]}."""
    maps = {name: [] for name in models}
    scores = {name: [] for name in models}
    for images in tqdm(loader):
        for name, (model, preprocess) in models.items():
            amap, score = model.anomaly_map(preprocess(images).to(device))
            maps[name].append(amap[:, 0].cpu())
            scores[name].append(score.cpu())
    return (
        {name: torch.cat(m) for name, m in maps.items()},
        {name: torch.cat(s) for name, s in scores.items()},
    )


def save_figure(path, image, title, panels):
    """Original image, then one anomaly map per panel (name, amap, score,
    color range) overlaid on it, with model name and score below."""
    rgb = image.permute(1, 2, 0).numpy()
    extent = (0, rgb.shape[1], rgb.shape[0], 0)
    fig = Figure(figsize=(16, 4.6))
    axes = fig.subplots(1, 1 + len(panels))
    axes[0].imshow(rgb, extent=extent)
    axes[0].set_title(title, fontsize=10)
    for ax, (name, amap, score, (vmin, vmax)) in zip(axes[1:], panels):
        ax.imshow(rgb, extent=extent)
        ax.imshow(amap, cmap="jet", vmin=vmin, vmax=vmax, alpha=0.5, extent=extent)
        ax.set_xlabel(f"{name}\nscore {score:.4f}", fontsize=11)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = Adam3DDataset(args.split)
    rows = dataset.df[: args.n]
    loader = DataLoader(
        Subset(dataset, range(len(rows))),
        batch_size=args.batch_size,
        collate_fn=lambda batch: torch.stack([image for image, _ in batch]),
    )
    maps, scores = run_models(load_models(device), loader, device)
    ranges = {name: (m.min().item(), m.max().item()) for name, m in maps.items()}

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    figures = []
    for i, row in enumerate(tqdm(rows.iter_rows(named=True), total=len(rows))):
        figures.append(f"{i:04d}_{row['object']}_{Path(row['img_path']).stem}.png")
        save_figure(
            IMAGES_DIR / figures[-1],
            dataset[i][0],
            f"{row['object']}  label {row['label']}  {row['defect']}",
            [(n, maps[n][i], scores[n][i].item(), ranges[n]) for n in maps],
        )

    scores_path = RESULTS_DIR / f"scores_{args.split}.csv"
    rows.with_columns(
        pl.Series("figure", figures),
        *(pl.Series(f"score_{n}", s.numpy()) for n, s in scores.items()),
    ).write_csv(scores_path)
    print(f"Saved {len(rows)} figures in {IMAGES_DIR} and the scores in {scores_path}")


if __name__ == "__main__":
    main()
