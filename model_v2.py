"""Student model variants with BN folding for minimal inference size.

Train with BN for stability, fold into conv weights before save.
Variants: tiny (~13K), micro (~6K), nano (~3K trainable params).
After BN folding, only conv weights+bias and fc weight+bias are stored.
"""
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn_dw = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn_dw(self.dw(x))
        x = self.bn_pw(self.pw(x))
        return x


class TinyStudentV2(nn.Module):
    """~13K weight params. After BN fold: conv weights+biases + fc."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.block1 = DepthwiseSeparableConv(16, 32, stride=2)
        self.block2 = DepthwiseSeparableConv(32, 64, stride=2)
        self.block3 = DepthwiseSeparableConv(64, 128, stride=2)
        self.fc = nn.Linear(128, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.block1(x))
        x = F.relu(self.block2(x))
        x = F.relu(self.block3(x))
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        return self.fc(x)


class MicroStudent(nn.Module):
    """~6K weight params."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(12)
        self.block1 = DepthwiseSeparableConv(12, 24, stride=2)
        self.block2 = DepthwiseSeparableConv(24, 48, stride=2)
        self.block3 = DepthwiseSeparableConv(48, 64, stride=2)
        self.fc = nn.Linear(64, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.block1(x))
        x = F.relu(self.block2(x))
        x = F.relu(self.block3(x))
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        return self.fc(x)


class NanoStudent(nn.Module):
    """~3K weight params."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.block1 = DepthwiseSeparableConv(8, 16, stride=2)
        self.block2 = DepthwiseSeparableConv(16, 32, stride=2)
        self.block3 = DepthwiseSeparableConv(32, 48, stride=2)
        self.fc = nn.Linear(48, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.block1(x))
        x = F.relu(self.block2(x))
        x = F.relu(self.block3(x))
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        return self.fc(x)


MODELS = {
    "tiny_v2": TinyStudentV2,
    "micro": MicroStudent,
    "nano": NanoStudent,
}


# ============ BN Folding ============

def fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm into Conv2d, returning new weight and bias."""
    gamma = bn.weight.data
    beta = bn.bias.data
    mean = bn.running_mean
    var = bn.running_var
    eps = bn.eps

    scale = gamma / torch.sqrt(var + eps)
    w = conv.weight.data.clone()
    w = w * scale.view(-1, 1, 1, 1)
    b = beta - mean * scale
    return w, b


def extract_folded_params(model: nn.Module) -> list[tuple[str, np.ndarray]]:
    """Extract all params after BN folding. Returns list of (name, numpy_array)."""
    params = []
    model.eval()

    if hasattr(model, 'conv1') and hasattr(model, 'bn1'):
        w, b = fold_bn(model.conv1, model.bn1)
        params.append(("conv1.weight", w.numpy()))
        params.append(("conv1.bias", b.numpy()))

    for block_name in ['block1', 'block2', 'block3']:
        if not hasattr(model, block_name):
            continue
        block = getattr(model, block_name)
        w, b = fold_bn(block.dw, block.bn_dw)
        params.append((f"{block_name}.dw.weight", w.numpy()))
        params.append((f"{block_name}.dw.bias", b.numpy()))
        w, b = fold_bn(block.pw, block.bn_pw)
        params.append((f"{block_name}.pw.weight", w.numpy()))
        params.append((f"{block_name}.pw.bias", b.numpy()))

    params.append(("fc.weight", model.fc.weight.data.numpy()))
    params.append(("fc.bias", model.fc.bias.data.numpy()))

    return params


class FoldedModel(nn.Module):
    """Inference-only model with folded BN (no BN layers)."""
    def __init__(self, model_type: str = "micro"):
        super().__init__()
        ref = MODELS[model_type]()
        self.conv1 = nn.Conv2d(
            ref.conv1.in_channels, ref.conv1.out_channels,
            ref.conv1.kernel_size, stride=ref.conv1.stride,
            padding=ref.conv1.padding, bias=True
        )

        self.blocks = nn.ModuleList()
        for bname in ['block1', 'block2', 'block3']:
            block = getattr(ref, bname)
            dw = nn.Conv2d(
                block.dw.in_channels, block.dw.out_channels,
                block.dw.kernel_size, stride=block.dw.stride,
                padding=block.dw.padding, groups=block.dw.groups, bias=True
            )
            pw = nn.Conv2d(
                block.pw.in_channels, block.pw.out_channels,
                block.pw.kernel_size, bias=True
            )
            self.blocks.append(nn.ModuleDict({"dw": dw, "pw": pw}))

        self.fc = nn.Linear(ref.fc.in_features, ref.fc.out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        for block in self.blocks:
            x = F.relu(block["pw"](block["dw"](x)))
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        return self.fc(x)


# ============ Compression ============

def _kmeans(data: np.ndarray, k: int, n_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    flat = data.flatten().astype(np.float32)
    if len(flat) == 0:
        return np.zeros(k, dtype=np.float32), np.zeros(0, dtype=np.uint8)
    percentiles = np.linspace(0, 100, k)
    centroids = np.percentile(flat, percentiles).astype(np.float32)
    for _ in range(n_iter):
        dists = np.abs(flat[:, None] - centroids[None, :])
        indices = dists.argmin(axis=1)
        for c in range(k):
            mask = indices == c
            if mask.sum() > 0:
                centroids[c] = flat[mask].mean()
    return centroids, indices.astype(np.uint8)


def _pack_bits(indices: np.ndarray, bits: int) -> bytes:
    if bits == 4:
        padded = indices
        if len(padded) % 2 != 0:
            padded = np.append(padded, np.uint8(0))
        packed = (padded[0::2].astype(np.uint8) << 4) | padded[1::2].astype(np.uint8)
        return packed.tobytes()
    elif bits == 2:
        padded = indices
        while len(padded) % 4 != 0:
            padded = np.append(padded, np.uint8(0))
        p = padded.astype(np.uint8)
        packed = (p[0::4] << 6) | (p[1::4] << 4) | (p[2::4] << 2) | p[3::4]
        return packed.tobytes()
    elif bits == 1:
        padded = indices
        while len(padded) % 8 != 0:
            padded = np.append(padded, np.uint8(0))
        p = padded.astype(np.uint8)
        packed = np.zeros(len(p) // 8, dtype=np.uint8)
        for i in range(8):
            packed |= (p[i::8] << (7 - i))
        return packed.tobytes()
    else:
        return indices.tobytes()


def _unpack_bits(data: bytes, n: int, bits: int) -> np.ndarray:
    packed = np.frombuffer(data, dtype=np.uint8)
    if bits == 4:
        result = np.empty(len(packed) * 2, dtype=np.uint8)
        result[0::2] = (packed >> 4) & 0x0F
        result[1::2] = packed & 0x0F
    elif bits == 2:
        result = np.empty(len(packed) * 4, dtype=np.uint8)
        result[0::4] = (packed >> 6) & 0x03
        result[1::4] = (packed >> 4) & 0x03
        result[2::4] = (packed >> 2) & 0x03
        result[3::4] = packed & 0x03
    elif bits == 1:
        result = np.empty(len(packed) * 8, dtype=np.uint8)
        for i in range(8):
            result[i::8] = (packed >> (7 - i)) & 0x01
    else:
        return np.frombuffer(data, dtype=np.uint8)[:n]
    return result[:n]


def save_compressed(model: nn.Module, path: str, n_clusters: int = 4,
                    model_type: str = "micro") -> int:
    """Save with BN folding + codebook quantization.

    Format: SHR2 | model_type(1B) | n_clusters(1B) | n_weight_layers(1B)
    Per weight layer: n_dims(1B) | shape(n_dims*2B) | centroids(n_clusters*2B fp16) | packed_indices
    Then: n_biases(1B) | per bias: length(2B) | fp16_data
    """
    bits = max(1, int(np.ceil(np.log2(n_clusters))))
    model_type_idx = list(MODELS.keys()).index(model_type)

    folded = extract_folded_params(model)
    weights = [(n, d) for n, d in folded if "weight" in n]
    biases = [(n, d) for n, d in folded if "bias" in n]

    with open(path, "wb") as f:
        f.write(b"SHR2")
        f.write(struct.pack("BBB", model_type_idx, n_clusters, len(weights)))

        for _name, w in weights:
            shape = w.shape
            f.write(struct.pack("B", len(shape)))
            for s in shape:
                f.write(struct.pack("H", s))
            centroids, indices = _kmeans(w, n_clusters)
            f.write(centroids.astype(np.float16).tobytes())
            f.write(_pack_bits(indices, bits))

        f.write(struct.pack("B", len(biases)))
        for _name, b in biases:
            f16 = b.astype(np.float16)
            f.write(struct.pack("H", f16.size))
            f.write(f16.tobytes())

    import os
    return os.path.getsize(path)


def load_compressed(path: str) -> nn.Module:
    """Load compressed model for inference."""
    model_types = list(MODELS.keys())

    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"SHR2", f"Invalid magic: {magic}"
        model_type_idx, n_clusters, n_weight_layers = struct.unpack("BBB", f.read(3))
        bits = max(1, int(np.ceil(np.log2(n_clusters))))
        model_type = model_types[model_type_idx]

        model = FoldedModel(model_type)

        weight_params = [(n, p) for n, p in model.named_parameters() if "weight" in n]
        for i in range(n_weight_layers):
            n_dims = struct.unpack("B", f.read(1))[0]
            shape = tuple(struct.unpack("H", f.read(2))[0] for _ in range(n_dims))
            centroids = np.frombuffer(f.read(n_clusters * 2), dtype=np.float16).copy().astype(np.float32)
            n_params = 1
            for s in shape:
                n_params *= s
            n_bytes = (n_params * bits + 7) // 8
            indices = _unpack_bits(f.read(n_bytes), n_params, bits)
            weights = centroids[indices].reshape(shape)
            weight_params[i][1].data = torch.from_numpy(weights)

        n_biases = struct.unpack("B", f.read(1))[0]
        bias_params = [(n, p) for n, p in model.named_parameters() if "bias" in n]
        for i in range(n_biases):
            length = struct.unpack("H", f.read(2))[0]
            data = np.frombuffer(f.read(length * 2), dtype=np.float16).copy().astype(np.float32)
            bias_params[i][1].data = torch.from_numpy(data.reshape(bias_params[i][1].shape))

    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for name, cls in MODELS.items():
        m = cls()
        n = count_params(m)
        folded = extract_folded_params(m)
        w_total = sum(d.size for nm, d in folded if "weight" in nm)
        b_total = sum(d.size for nm, d in folded if "bias" in nm)
        print(f"{name}: {n:,} total params (folded weights: {w_total}, folded biases: {b_total})")
        for clusters in [16, 8, 4, 2]:
            bits = max(1, int(np.ceil(np.log2(clusters))))
            n_weight_layers = len([1 for nm, _ in folded if "weight" in nm])
            size = (w_total * bits + 7) // 8 + clusters * 2 * n_weight_layers + b_total * 2 + 20
            print(f"  {bits}-bit ({clusters} clusters): ~{size} bytes ({size/1024:.1f} KB)")
