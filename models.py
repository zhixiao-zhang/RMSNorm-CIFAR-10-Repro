"""ConvPool-CNN-C for CIFAR-10 with optional LayerNorm / RMSNorm.

Architecture follows the CIFAR-10 setup that the RMSNorm paper (Zhang & Sennrich,
2019, Sec. 6.4 / App. A.4) borrows from the WeightNorm code (Salimans & Kingma,
github.com/TimSalimans/weight_norm, train.py):

    input 3x32x32 -> Gaussian noise (sigma=0.15, train only)
    3 x [conv3x3, 96]  -> maxpool 2 -> dropout 0.5
    3 x [conv3x3, 192] -> maxpool 2 -> dropout 0.5
    conv3x3 192 (valid) -> conv1x1 192 -> conv1x1 192
    global average pool -> dense 10
Every conv / 1x1 conv / dense layer is followed by the normalizer (if any) and
then leaky ReLU (slope 0.1); the final dense layer has no nonlinearity.

Normalization axes (paper App. A.4 and the author's Theano RMSNormLayer):
statistics are computed per sample and per channel over H and W
(``norm_dims="hw"``); gain and bias are per channel. On the final 2-D dense
output, statistics are over the 10 features. ``norm_dims="chw"`` gives the
more common CNN LayerNorm (statistics over C, H, W) for an ablation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NORM_TYPES = ("none", "layernorm", "rmsnorm")
EPS = 1e-6  # author's CIFAR code: x / sqrt(mean(x^2) + 1e-6)


class _Norm(nn.Module):
    """Shared code for LayerNorm / RMSNorm with per-channel gain and bias.

    impl="naive"  : explicit mean / mean-square ops (mirrors the paper's code)
    impl="builtin": torch's fused F.layer_norm / F.rms_norm kernels
    """

    def __init__(self, num_channels, norm_dims="hw", impl="naive", eps=EPS):
        super().__init__()
        if norm_dims not in ("hw", "chw"):
            raise ValueError(f"norm_dims must be 'hw' or 'chw', got {norm_dims!r}")
        if impl not in ("naive", "builtin"):
            raise ValueError(f"impl must be 'naive' or 'builtin', got {impl!r}")
        self.norm_dims, self.impl, self.eps = norm_dims, impl, eps
        self.weight = nn.Parameter(torch.ones(num_channels))  # gain g
        self.bias = nn.Parameter(torch.zeros(num_channels))   # bias b

    def _dims(self, x):
        if x.dim() == 2:  # dense output (N, C): normalize over features
            return (1,)
        if x.dim() == 4:
            return (2, 3) if self.norm_dims == "hw" else (1, 2, 3)
        raise ValueError(f"expected 2-D or 4-D input, got shape {tuple(x.shape)}")

    def _affine(self, x):
        shape = (1, -1) + (1,) * (x.dim() - 2)
        return x * self.weight.view(shape) + self.bias.view(shape)

    def normalize(self, x, dims):
        raise NotImplementedError

    def forward(self, x):
        return self._affine(self.normalize(x, self._dims(x)))

    def extra_repr(self):
        return (f"{self.weight.numel()}, norm_dims={self.norm_dims}, "
                f"impl={self.impl}, eps={self.eps}")


class LayerNorm(_Norm):
    """y = g * (x - mean) / sqrt(var + eps) + b"""

    def normalize(self, x, dims):
        if self.impl == "builtin":
            return F.layer_norm(x, x.shape[dims[0]:], eps=self.eps)
        mean = x.mean(dim=dims, keepdim=True)
        var = (x - mean).pow(2).mean(dim=dims, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps)


class RMSNorm(_Norm):
    """y = g * x / sqrt(mean(x^2) + eps) + b  (no mean subtraction)"""

    def normalize(self, x, dims):
        if self.impl == "builtin":
            return F.rms_norm(x, x.shape[dims[0]:], eps=self.eps)
        ms = x.pow(2).mean(dim=dims, keepdim=True)
        return x * torch.rsqrt(ms + self.eps)


def make_norm(norm, num_channels, norm_dims="hw", impl="naive"):
    if norm == "none":
        return nn.Identity()
    if norm == "layernorm":
        return LayerNorm(num_channels, norm_dims, impl)
    if norm == "rmsnorm":
        return RMSNorm(num_channels, norm_dims, impl)
    raise ValueError(f"unknown norm {norm!r}; choose from {NORM_TYPES}")


class ConvBlock(nn.Module):
    """conv -> norm -> leaky ReLU(0.1). The conv bias is dropped when a norm
    layer supplies its own bias (as in the author's rms_norm() wrapper)."""

    def __init__(self, cin, cout, k, pad, norm, norm_dims, impl):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=pad, bias=(norm == "none"))
        self.norm = make_norm(norm, cout, norm_dims, impl)

    def forward(self, x):
        return F.leaky_relu(self.norm(self.conv(x)), 0.1)


class ConvPoolCNNC(nn.Module):
    def __init__(self, norm="none", norm_dims="hw", impl="naive",
                 num_classes=10, input_noise=0.15, dropout=0.5):
        super().__init__()
        self.norm_type = norm
        self.input_noise = input_noise
        blk = lambda cin, cout, k, pad: ConvBlock(cin, cout, k, pad, norm, norm_dims, impl)
        self.features = nn.Sequential(
            blk(3, 96, 3, 1), blk(96, 96, 3, 1), blk(96, 96, 3, 1),
            nn.MaxPool2d(2), nn.Dropout(dropout),
            blk(96, 192, 3, 1), blk(192, 192, 3, 1), blk(192, 192, 3, 1),
            nn.MaxPool2d(2), nn.Dropout(dropout),
            blk(192, 192, 3, 0),          # 8x8 -> 6x6 (valid conv)
            blk(192, 192, 1, 0),          # NIN layers
            blk(192, 192, 1, 0),
        )
        self.fc = nn.Linear(192, num_classes, bias=(norm == "none"))
        self.fc_norm = make_norm(norm, num_classes, norm_dims, impl)

    def forward(self, x):
        if self.training and self.input_noise > 0:
            x = x + self.input_noise * torch.randn_like(x)
        x = self.features(x)
        x = x.mean(dim=(2, 3))           # global average pooling
        return self.fc_norm(self.fc(x))  # logits


if __name__ == "__main__":
    for n in NORM_TYPES:
        m = ConvPoolCNNC(n)
        y = m(torch.randn(4, 3, 32, 32))
        print(f"{n:10s} out={tuple(y.shape)} params={sum(p.numel() for p in m.parameters()):,}")
