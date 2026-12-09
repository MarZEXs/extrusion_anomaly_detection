from pathlib import Path

from huggingface_hub import snapshot_download

DEST = Path("dataset")

PARTS = ["SpurGear", "SpiralGear", "Tapa2M1", "RackGear"]


def main():
    snapshot_download(
        repo_id="pmchard/3D-ADAM",
        repo_type="dataset",
        allow_patterns=[f"{part}_*/MechMind-Nano/images/*.png" for part in PARTS],
        local_dir=DEST,
    )


if __name__ == "__main__":
    main()
