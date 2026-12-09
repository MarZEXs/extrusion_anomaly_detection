import random
from pathlib import Path

import polars as pl
from torchcodec.decoders import decode_image
from torchcodec.encoders import JpegEncoder
from tqdm import tqdm

from extrusion_anomaly_detection.data.dataset import CROPS, crop_transform

NORMAL_VIEWS = {
    "train": [0, 2, 4, 8, 10, 12, 16, 17],
    "val": [1, 5, 6, 9, 13, 18, 20, 22],
    "test": [3, 7, 11, 14, 15, 19, 21, 23],
}


def process_image(img_path, output_path, transform):
    image = transform(decode_image(img_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    JpegEncoder(image).to_file(output_path, quality=99)


def parse_metadata(img_paths):
    """Metadata from paths <Part>_<Copy>_<Defect>/MechMind-Nano/images/<...>_<view>_image.png

    copy: printed copy (A, A1, B, ...); view: 0-7 first tilt, 8-15 second tilt.
    """
    folder = pl.col("img_path").str.split("/").list.get(-4)
    fields = folder.str.extract_groups(r"^([^_]+)_([^_]+)_([A-Za-z]+)$")
    return (
        pl.DataFrame({"img_path": img_paths})
        .with_columns(
            fields.struct[0].str.to_lowercase().alias("part"),
            fields.struct[1].alias("copy"),
            fields.struct[2]
            .str.replace_all(r"([a-z])([A-Z])", "${1}_${2}")
            .str.to_lowercase()
            .alias("defect"),
            pl.col("img_path")
            .str.extract(r"_(\d{3})_image\.png$")
            .cast(pl.Int64)
            .alias("view"),
        )
        .with_columns(
            (pl.col("defect") != "good").cast(pl.Int8).alias("label"),
            pl.concat_str("part", "defect", "copy", separator="_").alias("object"),
        )
    )


def assign_splits(df, seed):
    """Good prints: every split, divided by view. Defective prints: per print 2 views
    in val and 2 in test, one per tilt, drawn in CROPS part order."""
    view_split = {v: split for split, views in NORMAL_VIEWS.items() for v in views}
    normal = df.filter(pl.col("label") == 0).with_columns(
        pl.col("view").replace_strict(view_split).alias("split")
    )

    rng = random.Random(seed)
    defective = (
        df.filter(pl.col("label") == 1)
        .group_by("object", "part")
        .agg("view")
        .sort(pl.col("part").cast(pl.Enum(list(CROPS))), "object")
    )
    picks = []
    for obj, views in defective.select("object", "view").iter_rows():
        first = rng.sample(sorted(v for v in views if v < 8), 2)
        second = rng.sample(sorted(v for v in views if 8 <= v < 16), 2)
        picks += [(obj, first[0], "val"), (obj, second[0], "val")]
        picks += [(obj, first[1], "test"), (obj, second[1], "test")]
    picks = pl.DataFrame(picks, schema=["object", "view", "split"], orient="row")

    anomalies = df.join(picks, on=["object", "view"]).select(normal.columns)
    return pl.concat([normal, anomalies])


def main():
    raw_dir = Path("dataset")
    output_dir = Path("dataset_resized")
    transforms = {part: crop_transform(part) for part in CROPS}

    img_paths = sorted(str(p) for p in raw_dir.glob("*/MechMind-Nano/images/*.png"))
    df = parse_metadata(img_paths).filter(pl.col("part").is_in(list(CROPS)))
    df = assign_splits(df, seed=0)

    for split in NORMAL_VIEWS:
        split_df = df.filter(pl.col("split") == split).sort("img_path")
        output_paths = [
            output_dir / split / Path(p).parts[-4] / Path(p).with_suffix(".jpg").name
            for p in split_df["img_path"]
        ]

        for img_path, part, output_path in zip(
            tqdm(split_df["img_path"], desc=split), split_df["part"], output_paths
        ):
            process_image(img_path, output_path, transforms[part])

        split_df.with_columns(
            pl.Series("img_path", [str(p) for p in output_paths])
        ).select("img_path", "part", "defect", "object", "label").write_csv(
            output_dir / f"{split}.csv"
        )


if __name__ == "__main__":
    main()
