from pathlib import Path
from typing import Literal

import polars as pl
from torch.utils.data import Dataset
from torchcodec.decoders import decode_image
from torchvision.transforms import v2

CROPS = {
    "spiralgear": (416, 300, 448),
    "spurgear": (480, 320, 384),
    "tapa2m1": (432, 306, 416),
    "rackgear": (400, 276, 480),
}


def crop_transform(part):
    """Fixed square crop (left, top, side) of the part in the 1280 x 1024 photo, then 512 x 512."""
    left, top, side = CROPS[part]
    return v2.Compose(
        [
            v2.Lambda(lambda image: v2.functional.crop(image, top, left, side, side)),
            v2.Resize(size=512),
        ]
    )


class Adam3DDataset(Dataset):
    def __init__(
        self, split: Literal["train", "test", "val"] = "train", transform=None
    ):
        self.df = pl.read_csv(Path("dataset_resized") / f"{split}.csv")
        self.rows = self.df.to_dicts()
        self.transform = transform

        self.parameter_columns = [
            col for col in self.df.columns if col not in "img_path"
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image = decode_image(row["img_path"])
        if self.transform is not None:
            image = self.transform(image)

        parameters = {col: row[col] for col in self.parameter_columns}

        return image, parameters
