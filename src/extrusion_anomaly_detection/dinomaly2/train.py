from functools import partial

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, default_collate
from tqdm import tqdm
from transformers import AutoImageProcessor

from extrusion_anomaly_detection.data.dataset import CaxtonDataset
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


class Trainer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = Dinomaly2().to(self.device)
        self.model.train()

        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = Adam(params, lr=5e-4)

        self.loss_fn = CosineDistance(dim=-1)

        processor = AutoImageProcessor.from_pretrained(
            "facebook/dinov2-with-registers-small", do_center_crop=False
        )
        collate = partial(collate_fn, processor=processor)

        train_dataset = CaxtonDataset()
        self.train_dataloader = DataLoader(
            train_dataset,
            collate_fn=collate,
            batch_size=16,
            num_workers=1,
            shuffle=True,
        )

        eval_dataset = CaxtonDataset(split="test")
        self.eval_dataloader = DataLoader(
            eval_dataset, collate_fn=collate, batch_size=16, num_workers=1
        )

    def fit(self):
        pbar_epoch = tqdm(range(10), desc="epoch")
        for epoch in pbar_epoch:
            self.model.train()
            pbar = tqdm(self.train_dataloader, desc="train")
            for image, _ in pbar:
                image = image.to(self.device)
                t, y = self.model(image)
                loss = self.loss_fn(t, y)
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                pbar.set_postfix(loss=f"{loss:.4f}")
            print(self.eval())

    def eval(self):
        self.model.eval()
        with torch.inference_mode():
            val = evaluate(self.model, self.eval_dataloader, self.device)
        return val


def main():
    trainer = Trainer()
    trainer.fit()


if __name__ == "__main__":
    main()
