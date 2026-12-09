from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel

BACKBONE = "facebook/dinov2-with-registers-small"
MODEL_PATH = Path("models") / "dinomaly2" / "model.pth"


class NoisyBottleneck(nn.Module):
    def __init__(self, embed_dim, dropout):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.Dropout(p=dropout),
            nn.Linear(256, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(p=dropout),
        )

    def forward(self, x):
        x = self.bottleneck(x)
        return x


class LinearAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.Wo = nn.Linear(embed_dim, embed_dim)

    def mfn(self, x):
        return F.elu(x) + 1

    def forward(self, x):
        B, N, D = x.shape
        H, d = self.num_heads, self.head_dim

        qkv = self.qkv(x).reshape(B, N, 3, H, d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.mfn(q)
        k = self.mfn(k)

        kv = k.transpose(-2, -1) @ v

        numerator = q @ kv

        denominator = q @ k.sum(dim=2).unsqueeze(-1)

        y = numerator / (denominator + 1e-5)

        y = y.transpose(1, 2).reshape(B, N, D)

        return self.Wo(y)


class LinearDecoderLayer(nn.Module):
    def __init__(self, in_features, hidden_dim, nhead):
        super().__init__()

        self.norm1 = nn.LayerNorm(in_features)

        self.attn = LinearAttention(in_features, nhead)

        self.norm2 = nn.LayerNorm(in_features)

        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_features),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class LinearDecoder(nn.Module):
    def __init__(self, in_features, hidden_dim, nhead, num_layers):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                LinearDecoderLayer(in_features, hidden_dim, nhead)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        outputs = []
        for layer in self.layers:
            x = layer(x)
            outputs.append(x)
        layers = torch.stack(outputs, dim=1)
        return layers


class Dinomaly2(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(BACKBONE)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.embed_dim = self.backbone.config.hidden_size

        self.bottleneck = NoisyBottleneck(
            embed_dim=self.embed_dim,
            dropout=0.5,
        )
        self.decoder = LinearDecoder(
            in_features=self.embed_dim,
            hidden_dim=self.embed_dim * 4,
            nhead=6,
            num_layers=8,
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.no_grad(), torch.autocast(device_type, dtype=torch.float16):
            outputs = self.backbone(x, output_hidden_states=True)

        # Get 8 middle layers
        encoder_layers = torch.stack(outputs.hidden_states[3:11], dim=1)

        patches = encoder_layers[:, :, 5:, :].float()
        cls = encoder_layers[:, :, 0:1, :].float()
        encoder_layers = torch.cat([encoder_layers[:, :, :5, :], patches - cls], dim=2)

        encoder_groups = torch.stack(
            [
                encoder_layers[:, :4].mean(dim=1),
                encoder_layers[:, 4:].mean(dim=1),
            ],
            dim=1,
        )

        encoder_sum = encoder_layers.mean(1)
        bottleneck = self.bottleneck(encoder_sum)

        decoder_layers = self.decoder(bottleneck).flip([1])

        decoder_groups = torch.stack(
            [
                decoder_layers[:, :4].mean(dim=1),
                decoder_layers[:, 4:].mean(dim=1),
            ],
            dim=1,
        )

        return encoder_groups[:, :, 5:, :], decoder_groups[:, :, 5:, :]

    def _dist_and_score(self, x):
        t, o = self(x)
        dist = (1.0 - F.cosine_similarity(t, o, dim=-1)).mean(dim=1)
        k = max(1, int(dist.shape[1] * 0.05))
        score = dist.topk(k, dim=-1).values.mean(dim=-1)
        return dist, score

    def score(self, x):
        _, score = self._dist_and_score(x)
        return score

    def anomaly_map(self, x):
        dist, score = self._dist_and_score(x)
        B, _, H, W = x.shape
        p = self.backbone.config.patch_size
        patch_map = dist.view(B, 1, H // p, W // p)
        amap = F.interpolate(
            patch_map, size=(H, W), mode="bilinear", align_corners=False
        )
        return amap, score
