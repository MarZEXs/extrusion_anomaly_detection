import hashlib

import httpx

from extrusion_anomaly_detection.efficientAD import MODELS_DIR, TEACHER_WEIGHTS

# Pretrained EfficientAD-S teacher (distilled from WideResNet-101 on ImageNet).
# The paper authors did not release weights: this file comes from the public
# reproduction github.com/nelson1425/EfficientAD
URL = "https://github.com/nelson1425/EfficientAD/raw/main/models/teacher_small.pth"
SHA256 = "b98a6a139087a0d743783ee59f367f0284af6003eb1a5fed0ce92bd9c0acd337"


def main():
    if TEACHER_WEIGHTS.exists():
        print(f"{TEACHER_WEIGHTS} already exists")
        return
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    response = httpx.get(URL, follow_redirects=True, timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != SHA256:
        raise RuntimeError(f"Checksum mismatch for {URL}")
    TEACHER_WEIGHTS.write_bytes(response.content)
    print(f"Saved {TEACHER_WEIGHTS}")


if __name__ == "__main__":
    main()
