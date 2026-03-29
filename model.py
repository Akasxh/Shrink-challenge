"""Ultra-tiny student model for STL-10 with custom binary save/load.

Architecture: Depthwise separable convolutions, ~13K params.
Save format: Custom binary with codebook quantization (no torch.save overhead).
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
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class TinyStudent(nn.Module):
    def __init__(self):
        super().__init__()
        # 96->48
        self.conv1 = nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False)
        # 48->24
        self.block1 = DepthwiseSeparableConv(16, 32, stride=2)
        # 24->12
        self.block2 = DepthwiseSeparableConv(32, 64, stride=2)
        # 12->6
        self.block3 = DepthwiseSeparableConv(64, 128, stride=2)
        # GAP + classifier
        self.fc = nn.Linear(128, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.block1(x))
        x = F.relu(self.block2(x))
        x = F.relu(self.block3(x))
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        return self.fc(x)


# ============ Custom binary save/load with codebook quantization ============

def _kmeans(data: np.ndarray, k: int, n_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Simple k-means for weight codebook quantization."""
    flat = data.flatten().astype(np.float32)
    # Initialize centroids with linspace
    centroids = np.linspace(flat.min(), flat.max(), k).astype(np.float32)
    for _ in range(n_iter):
        dists = np.abs(flat[:, None] - centroids[None, :])
        indices = dists.argmin(axis=1)
        for c in range(k):
            mask = indices == c
            if mask.sum() > 0:
                centroids[c] = flat[mask].mean()
    return centroids, indices.astype(np.uint8)


def _pack_4bit(indices: np.ndarray) -> bytes:
    """Pack 4-bit indices: 2 values per byte."""
    padded = indices
    if len(padded) % 2 != 0:
        padded = np.append(padded, np.uint8(0))
    packed = (padded[0::2].astype(np.uint8) << 4) | padded[1::2].astype(np.uint8)
    return packed.tobytes()


def _unpack_4bit(data: bytes, n: int) -> np.ndarray:
    """Unpack 4-bit packed indices."""
    packed = np.frombuffer(data, dtype=np.uint8)
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    result = np.empty(len(packed) * 2, dtype=np.uint8)
    result[0::2] = high
    result[1::2] = low
    return result[:n]


def _pack_2bit(indices: np.ndarray) -> bytes:
    """Pack 2-bit indices: 4 values per byte."""
    padded = indices
    while len(padded) % 4 != 0:
        padded = np.append(padded, np.uint8(0))
    p = padded.astype(np.uint8)
    packed = (p[0::4] << 6) | (p[1::4] << 4) | (p[2::4] << 2) | p[3::4]
    return packed.tobytes()


def _unpack_2bit(data: bytes, n: int) -> np.ndarray:
    """Unpack 2-bit packed indices."""
    packed = np.frombuffer(data, dtype=np.uint8)
    b0 = (packed >> 6) & 0x03
    b1 = (packed >> 4) & 0x03
    b2 = (packed >> 2) & 0x03
    b3 = packed & 0x03
    result = np.empty(len(packed) * 4, dtype=np.uint8)
    result[0::4] = b0
    result[1::4] = b1
    result[2::4] = b2
    result[3::4] = b3
    return result[:n]


def save_model(model: TinyStudent, path: str, n_clusters: int = 16) -> int:
    """Save model with codebook quantization to minimal binary file.

    Format:
    - Magic: 4 bytes 'SHRK'
    - Config: 1 byte n_clusters, 1 byte n_layers
    - Per layer:
      - n_dims: 1 byte
      - shape: n_dims * 2 bytes (uint16 each)
      - centroids: n_clusters * 2 bytes (float16)
      - packed indices: ceil(n_params * bits / 8) bytes
    """
    bits = int(np.ceil(np.log2(n_clusters)))
    pack_fn = _pack_4bit if bits == 4 else _pack_2bit if bits == 2 else None

    with open(path, "wb") as f:
        params = [(n, p.detach().cpu().numpy()) for n, p in model.named_parameters()]
        f.write(b"SHRK")
        f.write(struct.pack("BB", n_clusters, len(params)))

        for _name, w in params:
            shape = w.shape
            f.write(struct.pack("B", len(shape)))
            for s in shape:
                f.write(struct.pack("H", s))
            centroids, indices = _kmeans(w, n_clusters)
            f.write(centroids.astype(np.float16).tobytes())
            if pack_fn is not None:
                f.write(pack_fn(indices))
            else:
                f.write(indices.tobytes())

    import os
    return os.path.getsize(path)


def load_model(path: str) -> TinyStudent:
    """Load model from compressed binary format."""
    model = TinyStudent()

    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"SHRK", f"Invalid magic: {magic}"
        n_clusters, n_layers = struct.unpack("BB", f.read(2))
        bits = int(np.ceil(np.log2(n_clusters)))
        unpack_fn = _unpack_4bit if bits == 4 else _unpack_2bit if bits == 2 else None

        params = list(model.parameters())
        for i in range(n_layers):
            n_dims = struct.unpack("B", f.read(1))[0]
            shape = tuple(struct.unpack("H", f.read(2))[0] for _ in range(n_dims))
            centroids = np.frombuffer(f.read(n_clusters * 2), dtype=np.float16).copy().astype(np.float32)
            n_params = 1
            for s in shape:
                n_params *= s
            if unpack_fn is not None:
                n_bytes = (n_params * bits + 7) // 8
                indices = unpack_fn(f.read(n_bytes), n_params)
            else:
                indices = np.frombuffer(f.read(n_params), dtype=np.uint8).copy()
            weights = centroids[indices].reshape(shape)
            params[i].data = torch.from_numpy(weights)

    return model
