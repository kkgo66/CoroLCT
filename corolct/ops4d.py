from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.utils import _quadruple


def l2_normalize(feature: torch.Tensor) -> torch.Tensor:
    """L2-normalize a feature map along its channel dimension."""
    norm = torch.sqrt(torch.sum(feature * feature, dim=1, keepdim=True) + 1e-6)
    return feature / norm


class Conv4d(_ConvNd):
    """4D convolution for tensors shaped B x C x H1 x W1 x H2 x W2.

    The implementation follows the tensor layout used by NC-Net. A 4D
    convolution is evaluated as a sequence of 3D convolutions over the first
    spatial axis to avoid introducing a custom CUDA extension.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        kernel_size_4d = _quadruple(kernel_size)
        super().__init__(
            in_channels,
            out_channels,
            kernel_size_4d,
            _quadruple(1),
            _quadruple(0),
            _quadruple(1),
            False,
            _quadruple(0),
            groups,
            bias,
            "zeros",
        )
        self.weight.data = self.weight.data.permute(2, 0, 1, 3, 4, 5).contiguous()

    def forward(self, correlation: torch.Tensor) -> torch.Tensor:
        batch, channels, height_a, width_a, height_b, width_b = correlation.shape
        weight = self.weight
        out_channels = weight.size(1)
        kernel_a = weight.size(0)
        pad_a = kernel_a // 2
        pad_b = weight.size(3) // 2
        pad_c = weight.size(4) // 2
        pad_d = weight.size(5) // 2

        permuted = correlation.permute(2, 0, 1, 3, 4, 5).contiguous()
        zeros = permuted.new_zeros((pad_a, batch, channels, width_a, height_b, width_b))
        padded = torch.cat((zeros, permuted, zeros), dim=0)
        output = correlation.new_zeros((height_a, batch, out_channels, width_a, height_b, width_b))

        for index in range(height_a):
            output[index] = F.conv3d(
                padded[index + pad_a],
                weight[pad_a],
                bias=self.bias,
                stride=1,
                padding=(pad_b, pad_c, pad_d),
                groups=self.groups,
            )
            for offset in range(1, pad_a + 1):
                output[index] += F.conv3d(
                    padded[index + pad_a - offset],
                    weight[pad_a - offset],
                    bias=None,
                    stride=1,
                    padding=(pad_b, pad_c, pad_d),
                    groups=self.groups,
                )
                output[index] += F.conv3d(
                    padded[index + pad_a + offset],
                    weight[pad_a + offset],
                    bias=None,
                    stride=1,
                    padding=(pad_b, pad_c, pad_d),
                    groups=self.groups,
                )
        return output.permute(1, 2, 0, 3, 4, 5).contiguous()


class Correlation4D(nn.Module):
    """All-pairs feature correlation."""

    def forward(self, feature_a: torch.Tensor, feature_b: torch.Tensor) -> torch.Tensor:
        batch, channels, height_a, width_a = feature_a.shape
        _, _, height_b, width_b = feature_b.shape
        flat_a = feature_a.view(batch, channels, height_a * width_a).transpose(1, 2)
        flat_b = feature_b.view(batch, channels, height_b * width_b)
        correlation = torch.bmm(flat_a, flat_b)
        return correlation.view(batch, height_a, width_a, height_b, width_b).unsqueeze(1)


def reciprocal_filter(correlation: torch.Tensor) -> torch.Tensor:
    """Apply the soft reciprocal filtering used by NC-Net."""
    batch, _, height_a, width_a, height_b, width_b = correlation.shape
    positive = F.relu(correlation)
    distinct_b = positive.view(batch, height_a * width_a, height_b, width_b)
    distinct_a = positive.view(batch, height_a, width_a, height_b * width_b)
    distinct_b = distinct_b / (distinct_b.amax(dim=1, keepdim=True) + 1e-5)
    distinct_a = distinct_a / (distinct_a.amax(dim=3, keepdim=True) + 1e-5)
    distinct_b = distinct_b.view(batch, 1, height_a, width_a, height_b, width_b)
    distinct_a = distinct_a.view(batch, 1, height_a, width_a, height_b, width_b)
    return positive * distinct_a * distinct_b


class NeighborhoodConsensus4D(nn.Module):
    """Symmetric three-layer 4D neighborhood-consensus regularizer."""

    def __init__(
        self,
        channels: Sequence[int] = (8, 8, 1),
        kernel_sizes: Sequence[int] = (3, 3, 3),
        symmetric: bool = True,
    ) -> None:
        super().__init__()
        if len(channels) != len(kernel_sizes):
            raise ValueError("channels and kernel_sizes must have equal length")
        layers: List[nn.Module] = []
        in_channels = 1
        for out_channels, kernel_size in zip(channels, kernel_sizes):
            layers.append(Conv4d(in_channels, int(out_channels), int(kernel_size), bias=True))
            layers.append(nn.ReLU(inplace=True))
            in_channels = int(out_channels)
        self.network = nn.Sequential(*layers)
        self.symmetric = bool(symmetric)

    def forward(self, correlation: torch.Tensor) -> torch.Tensor:
        forward = self.network(correlation)
        if not self.symmetric:
            return forward
        reverse = correlation.permute(0, 1, 4, 5, 2, 3).contiguous()
        reverse = self.network(reverse).permute(0, 1, 4, 5, 2, 3).contiguous()
        return forward + reverse