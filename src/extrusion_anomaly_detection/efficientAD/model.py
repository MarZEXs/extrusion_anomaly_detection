import torch
import torch.nn.functional as F
from torch import nn


class PDN(nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            # Input: 3 x 256 x 256 (RGB image)
            #
            # Conv-1: 128 kernels 4x4, stride 1, padding 3, ReLU
            #   (256 + 2*3 - 4) / 1 + 1 = 259  ->  128 x 259 x 259
            nn.Conv2d(3, 128, kernel_size=4, padding=3),
            nn.ReLU(),
            # AvgPool-1: 2x2, stride 2, padding 1
            #   floor((259 + 2*1 - 2) / 2) + 1 = 130  ->  128 x 130 x 130
            nn.AvgPool2d(kernel_size=2, stride=2, padding=1),
            #
            # Conv-2: 256 kernels 4x4, stride 1, padding 3, ReLU
            #   (130 + 2*3 - 4) / 1 + 1 = 133  ->  256 x 133 x 133
            nn.Conv2d(128, 256, kernel_size=4, padding=3),
            nn.ReLU(),
            # AvgPool-2: 2x2, stride 2, padding 1
            #   floor((133 + 2*1 - 2) / 2) + 1 = 67  ->  256 x 67 x 67
            nn.AvgPool2d(kernel_size=2, stride=2, padding=1),
            #
            # Conv-3: 256 kernels 3x3, stride 1, padding 1, ReLU
            #   (67 + 2*1 - 3) / 1 + 1 = 67  ->  256 x 67 x 67
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            #
            # Conv-4: out_channels kernels 4x4, stride 1, padding 0, no activation
            #   (67 + 2*0 - 4) / 1 + 1 = 64  ->  out_channels x 64 x 64
            #   No ReLU: the output must take any value (also negative)
            #   to match the teacher features.
            nn.Conv2d(256, out_channels, kernel_size=4),
        )

    def forward(self, x):
        return self.layers(x)


def up_block(size):
    """One decoder block: enlarge to `size`, then Conv (+1 pixel) + ReLU + Dropout."""
    return [
        nn.Upsample(size=size, mode="bilinear"),
        nn.Conv2d(64, 64, kernel_size=4, padding=2),
        nn.ReLU(),
        # 0.5 instead of the paper's 0.2: less overfitting on 112 training images
        nn.Dropout(0.5),
    ]


class Autoencoder(nn.Module):
    """Autoencoder of EfficientAD (paper Table 8, p. 15).

    Squeezes the whole image into 64 numbers ([B, 64, 1, 1]), then rebuilds
    a map with the same shape as the teacher output ([B, 384, 64, 64]).
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            # EncConv-1..5: kernel 4, stride 2, padding 1 -> halves H and W
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # 256 -> 128
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1),  # 128 -> 64
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(),
            # EncConv-6: kernel 8 on an 8x8 map -> 1x1, no ReLU
            nn.Conv2d(64, 64, kernel_size=8),  # 8 -> 1
        )
        self.decoder = nn.Sequential(
            # DecConv-1..6: Upsample -> Conv (k=4, p=2, adds +1) -> ReLU -> Dropout
            *up_block(3),  # 1 -> 3 -> 4
            *up_block(8),  # 4 -> 8 -> 9
            *up_block(15),  # 9 -> 15 -> 16
            *up_block(32),  # 16 -> 32 -> 33
            *up_block(63),  # 33 -> 63 -> 64
            *up_block(127),  # 64 -> 127 -> 128
            # Bilinear-7 + DecConv-7 + DecConv-8 (no ReLU at the end)
            nn.Upsample(size=64, mode="bilinear"),  # 128 -> 64
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 384, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class EfficientAD(nn.Module):
    """EfficientAD-S: frozen teacher + student + autoencoder."""

    def __init__(self):
        super().__init__()
        # Pretrained teacher: train.py loads its weights, then it stays frozen
        self.teacher = PDN(out_channels=384)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.student = PDN(out_channels=768)
        self.autoencoder = Autoencoder()

        # Statistics computed by train.py and saved together with the weights.
        # Teacher channel normalization mu, sigma (Algorithm 1, lines 3-10)
        self.register_buffer("teacher_mean", torch.zeros(1, 384, 1, 1))
        self.register_buffer("teacher_std", torch.ones(1, 384, 1, 1))
        # 0.9 / 0.995 quantiles of the maps on validation images (Algorithm 1, lines 44-57)
        self.register_buffer("q_st_start", torch.tensor(0.0))
        self.register_buffer("q_st_end", torch.tensor(0.1))
        self.register_buffer("q_ae_start", torch.tensor(0.0))
        self.register_buffer("q_ae_end", torch.tensor(0.1))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            teacher = (self.teacher(x) - self.teacher_mean) / self.teacher_std
        student = self.student(x)
        autoencoder = self.autoencoder(x)
        # First 384 channels mimic the teacher, last 384 mimic the autoencoder
        return teacher, student[:, :384], student[:, 384:], autoencoder

    def anomaly_maps(self, x):
        """Raw maps M_ST and M_AE, resized to the input size (Algorithm 2, lines 1-7)."""
        teacher, student_st, student_ae, autoencoder = self(x)
        map_st = ((teacher - student_st) ** 2).mean(dim=1, keepdim=True)
        map_ae = ((autoencoder - student_ae) ** 2).mean(dim=1, keepdim=True)
        size = x.shape[-2:]
        map_st = F.interpolate(map_st, size=size, mode="bilinear")
        map_ae = F.interpolate(map_ae, size=size, mode="bilinear")
        return map_st, map_ae

    def anomaly_map(self, x):
        """Returns (amap [B, 1, 512, 512], scores [B]): the combined map and its
        maximum (Algorithm 2, lines 8-11)."""
        map_st, map_ae = self.anomaly_maps(x)
        map_st = 0.1 * (map_st - self.q_st_start) / (self.q_st_end - self.q_st_start)
        map_ae = 0.1 * (map_ae - self.q_ae_start) / (self.q_ae_end - self.q_ae_start)
        combined = 0.5 * map_st + 0.5 * map_ae
        score = combined.amax(dim=(1, 2, 3))
        # 512 x 512, the size of the dataset images
        amap = F.interpolate(combined, size=512, mode="bilinear")
        return amap, score

    def score(self, x):
        _, score = self.anomaly_map(x)
        return score
