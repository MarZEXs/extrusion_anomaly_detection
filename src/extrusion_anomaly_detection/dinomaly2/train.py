import io
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, default_collate
from torchvision.transforms import v2
from tqdm import tqdm
from transformers import AutoImageProcessor

from extrusion_anomaly_detection.data.dataset import Adam3DDataset
from extrusion_anomaly_detection.dinomaly2.model import Dinomaly2
from extrusion_anomaly_detection.evaluation.evaluation import evaluate


def collate_fn(batch, processor):
    images, params = zip(*batch)
    pixel_values = processor(list(images), return_tensors="pt")["pixel_values"]
    return pixel_values, default_collate(list(params))


class CosineDistance(nn.CosineSimilarity):
    def __init__(self, dim=-1):
        super().__init__(dim=dim)

    def forward(self, x1, x2):
        return (1.0 - super().forward(x1, x2)).mean()


class EarlyStopping:
    def __init__(self, model, patience=10):
        self.model = model
        self.patience = patience
        self.iteration = 0
        self.best_score = float("-inf")
        self.best_iteration = 0
        self.best_weights = io.BytesIO()
        torch.save(self.model.state_dict(), self.best_weights)

    def step(self, score):
        self.iteration += 1
        if score > self.best_score:
            self.best_score = score
            self.best_iteration = self.iteration
            self.best_weights = io.BytesIO()
            torch.save(self.model.state_dict(), self.best_weights)

        return (self.iteration - self.best_iteration) >= self.patience

    def load_best_weights(self):
        self.best_weights.seek(0)
        state_dict = torch.load(self.best_weights, weights_only=True)
        self.model.load_state_dict(state_dict)


class Trainer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = Dinomaly2().to(self.device)
        self.model.train()

        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = Adam(params, lr=2e-3)

        self.loss_fn = CosineDistance(dim=-1)

        self.early_stopping = EarlyStopping(self.model)

        self.model_dir = Path("models/dinomaly2")
        self.model_dir.mkdir(parents=True, exist_ok=True)

        processor = AutoImageProcessor.from_pretrained(
            "facebook/dinov2-with-registers-small", do_center_crop=False
        )
        collate = partial(collate_fn, processor=processor)

        train_transform = v2.Compose(
            [
                v2.ColorJitter(
                    brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02
                ),
            ]
        )
        train_dataset = Adam3DDataset(transform=train_transform)
        self.train_dataloader = DataLoader(
            train_dataset,
            collate_fn=collate,
            batch_size=16,
            num_workers=2,
            shuffle=True,
            pin_memory=True,
            persistent_workers=True,
        )

        self.num_epochs = 40
        total_iters = self.num_epochs * len(self.train_dataloader)
        warmup_iters = int(total_iters * 0.05)

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1e-6,
            end_factor=1.0,
            total_iters=warmup_iters,
        )

        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_iters - warmup_iters,
            eta_min=2e-4,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_iters],
        )

        eval_dataset = Adam3DDataset(split="val")
        self.eval_dataloader = DataLoader(
            eval_dataset,
            collate_fn=collate,
            batch_size=16,
            num_workers=1,
            pin_memory=True,
            persistent_workers=True,
        )

        test_dataset = Adam3DDataset(split="test")
        self.test_dataloader = DataLoader(
            test_dataset,
            collate_fn=collate,
            batch_size=16,
            num_workers=1,
            pin_memory=True,
        )

    def fit(self):
        pbar_epoch = tqdm(range(self.num_epochs), desc="epoch", dynamic_ncols=True)
        for epoch in pbar_epoch:
            self.model.train()
            pbar = tqdm(self.train_dataloader, desc="train")
            for image, _ in pbar:
                image = image.to(self.device)
                self.optimizer.zero_grad()
                t, y = self.model(image)
                loss = self.loss_fn(t, y)
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                pbar.set_postfix(loss=f"{loss:.4f}")
            metrics = self.eval("eval")
            print("Eval:")
            print(metrics)
            if self.early_stopping.step(metrics["ap"]):
                break
        self.early_stopping.load_best_weights()
        print("Test:")
        print(self.eval("test"))
        torch.save(self.model.state_dict(), self.model_dir / "model.pth")

    def eval(self, split):
        self.model.eval()
        with torch.inference_mode():
            if split == "eval":
                val = evaluate(self.model, self.eval_dataloader, self.device)
            if split == "test":
                val = evaluate(self.model, self.test_dataloader, self.device)
        return val


def main():
    trainer = Trainer()
    trainer.fit()


if __name__ == "__main__":
    main()
