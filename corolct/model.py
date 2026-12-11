from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .detector import OBBDetector
from .ops4d import Correlation4D, NeighborhoodConsensus4D, l2_normalize, reciprocal_filter


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.block(tensor)


class DetectionConditionedAssociation(nn.Module):
    """NC-Net regularization plus DualRC-style coarse-to-fine association."""

    def __init__(
        self,
        feature_channels: Sequence[int],
        match_dim: int = 96,
        temperature: float = 0.07,
        fine_window: int = 5,
        consensus_channels: Sequence[int] = (8, 8, 1),
        consensus_kernel_sizes: Sequence[int] = (3, 3, 3),
    ) -> None:
        super().__init__()
        self.feature_channels = [int(channel) for channel in feature_channels]
        self.match_dim = int(match_dim)
        self.temperature = float(temperature)
        self.coarse_level = len(self.feature_channels) - 1
        self.fine_window = int(fine_window if fine_window % 2 else fine_window + 1)
        self.query_projection = nn.ModuleList(
            nn.Conv2d(channel, self.match_dim, 1, bias=False) for channel in self.feature_channels
        )
        self.key_projection = nn.ModuleList(
            nn.Conv2d(channel, self.match_dim, 1, bias=False) for channel in self.feature_channels
        )
        self.value_projection = nn.ModuleList(
            nn.Conv2d(channel, self.match_dim, 1, bias=False) for channel in self.feature_channels
        )
        self.support_projection = nn.ModuleList(
            nn.Conv2d(channel, 1, 1) for channel in self.feature_channels
        )
        self.correlation = Correlation4D()
        self.consensus = NeighborhoodConsensus4D(
            channels=consensus_channels,
            kernel_sizes=consensus_kernel_sizes,
            symmetric=True,
        )
        for projection in self.support_projection:
            nn.init.zeros_(projection.weight)
            nn.init.constant_(projection.bias, -2.0)

    def project(self, features: Sequence[torch.Tensor]) -> Dict[str, List[torch.Tensor]]:
        query = [
            l2_normalize(projection(feature))
            for projection, feature in zip(self.query_projection, features)
        ]
        key = [
            l2_normalize(projection(feature))
            for projection, feature in zip(self.key_projection, features)
        ]
        value = [
            projection(feature)
            for projection, feature in zip(self.value_projection, features)
        ]
        support = [
            torch.sigmoid(projection(feature))
            for projection, feature in zip(self.support_projection, features)
        ]
        return {"query": query, "key": key, "value": value, "support": support}

    def coarse_correlation(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        seed = reciprocal_filter(self.correlation(query, key))
        regularized = F.relu(self.consensus(seed)) + seed
        return reciprocal_filter(regularized)

    @staticmethod
    def coordinate_grid(
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        y_coordinates = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        x_coordinates = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y_coordinates, x_coordinates, indexing="ij")
        return torch.stack([xx, yy], dim=-1).view(height * width, 2)

    def expected_grid(
        self,
        correlation: torch.Tensor,
        output_size: Tuple[int, int],
        reverse: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, _, height_a, width_a, height_b, width_b = correlation.shape
        if reverse:
            logits = correlation.squeeze(1).permute(0, 3, 4, 1, 2).contiguous()
            logits = logits.view(batch, height_b * width_b, height_a * width_a)
            coordinates = self.coordinate_grid(height_a, width_a, correlation.device, correlation.dtype)
            source_size = (height_b, width_b)
        else:
            logits = correlation.squeeze(1).view(batch, height_a * width_a, height_b * width_b)
            coordinates = self.coordinate_grid(height_b, width_b, correlation.device, correlation.dtype)
            source_size = (height_a, width_a)
        probability = F.softmax(logits / max(self.temperature, 1e-6), dim=-1)
        expected = torch.matmul(probability, coordinates).view(batch, *source_size, 2)
        confidence = probability.amax(dim=-1).view(batch, 1, *source_size)
        expected = F.interpolate(
            expected.permute(0, 3, 1, 2),
            size=output_size,
            mode="bilinear",
            align_corners=True,
        )
        confidence = F.interpolate(
            confidence,
            size=output_size,
            mode="bilinear",
            align_corners=True,
        )
        grid = expected.permute(0, 2, 3, 1).contiguous().clamp(-1.0, 1.0)
        return grid, confidence.clamp(0.0, 1.0)

    def local_transport(
        self,
        source_query: torch.Tensor,
        context_key: torch.Tensor,
        context_value: torch.Tensor,
        context_support: torch.Tensor,
        coarse_grid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, target_height, target_width = context_key.shape
        radius = self.fine_window // 2
        step_x = 2.0 / max(target_width - 1, 1)
        step_y = 2.0 / max(target_height - 1, 1)
        sampled_keys: List[torch.Tensor] = []
        sampled_values: List[torch.Tensor] = []
        sampled_support: List[torch.Tensor] = []
        sampled_grids: List[torch.Tensor] = []

        for offset_y in range(-radius, radius + 1):
            for offset_x in range(-radius, radius + 1):
                offset = coarse_grid.new_tensor([offset_x * step_x, offset_y * step_y]).view(1, 1, 1, 2)
                grid = (coarse_grid + offset).clamp(-1.0, 1.0)
                sampled_grids.append(grid)
                sampled_keys.append(
                    F.grid_sample(context_key, grid, mode="bilinear", padding_mode="border", align_corners=True)
                )
                sampled_values.append(
                    F.grid_sample(context_value, grid, mode="bilinear", padding_mode="border", align_corners=True)
                )
                sampled_support.append(
                    F.grid_sample(context_support, grid, mode="bilinear", padding_mode="border", align_corners=True)
                )

        key_stack = torch.stack(sampled_keys, dim=1)
        value_stack = torch.stack(sampled_values, dim=1)
        support_stack = torch.stack(sampled_support, dim=1)
        scores = (source_query.unsqueeze(1) * key_stack).sum(dim=2) / max(self.temperature, 1e-6)
        scores = scores + 0.5 * support_stack.squeeze(2)
        probability = F.softmax(scores, dim=1)
        transported = (probability.unsqueeze(2) * value_stack).sum(dim=1)
        local_concentration = probability.amax(dim=1, keepdim=True)
        support_expectation = (probability.unsqueeze(2) * support_stack).sum(dim=1)
        support_reliability = 0.25 + 0.75 * support_expectation
        refined_grid = (
            probability.unsqueeze(-1) * torch.stack(sampled_grids, dim=1)
        ).sum(dim=1)
        return transported, (local_concentration * support_reliability).clamp(0.0, 1.0), refined_grid

    def forward_pair(
        self,
        features_a: Sequence[torch.Tensor],
        features_b: Sequence[torch.Tensor],
        compute_transport: bool = True,
    ) -> Dict[str, Any]:
        projected_a = self.project(features_a)
        projected_b = self.project(features_b)
        correlation = self.coarse_correlation(
            projected_a["query"][self.coarse_level],
            projected_b["key"][self.coarse_level],
        )
        output: Dict[str, Any] = {
            "correlation": correlation,
            "query_a": projected_a["query"],
            "key_a": projected_a["key"],
            "support_a": projected_a["support"],
            "query_b": projected_b["query"],
            "key_b": projected_b["key"],
            "support_b": projected_b["support"],
            "transport_b_to_a": [],
            "transport_a_to_b": [],
            "reliability_b_to_a": [],
            "reliability_a_to_b": [],
            "grid_a_to_b": [],
            "grid_b_to_a": [],
        }
        if not compute_transport:
            return output

        for level, feature_a in enumerate(features_a):
            grid_a_to_b, global_a_to_b = self.expected_grid(
                correlation, feature_a.shape[-2:], reverse=False
            )
            grid_b_to_a, global_b_to_a = self.expected_grid(
                correlation, features_b[level].shape[-2:], reverse=True
            )
            context_a, local_a, refined_a = self.local_transport(
                projected_a["query"][level],
                projected_b["key"][level],
                projected_b["value"][level],
                projected_b["support"][level],
                grid_a_to_b,
            )
            context_b, local_b, refined_b = self.local_transport(
                projected_b["query"][level],
                projected_a["key"][level],
                projected_a["value"][level],
                projected_a["support"][level],
                grid_b_to_a,
            )
            output["transport_b_to_a"].append(context_a)
            output["transport_a_to_b"].append(context_b)
            output["reliability_b_to_a"].append((global_a_to_b * local_a).clamp(0.0, 1.0))
            output["reliability_a_to_b"].append((global_b_to_a * local_b).clamp(0.0, 1.0))
            output["grid_a_to_b"].append(refined_a)
            output["grid_b_to_a"].append(refined_b)
        return output
    def association_loss(
        self,
        pair_associations: Dict[Tuple[int, int], Dict[str, Any]],
        keypoint_records: List[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """Bidirectional multiscale correspondence cross entropy."""
        zero = next(self.parameters()).sum() * 0.0
        losses: List[torch.Tensor] = []
        accuracies: List[torch.Tensor] = []
        valid_points = 0

        for record in keypoint_records:
            batch_index = int(record.get("batch_index", 0))
            view_a = int(record["view_a"])
            view_b = int(record["view_b"])
            pair_key = (min(view_a, view_b), max(view_a, view_b))
            if pair_key not in pair_associations:
                continue
            association = pair_associations[pair_key]
            points_a = torch.as_tensor(record.get("points_a", []), device=zero.device, dtype=torch.float32).reshape(-1, 2)
            points_b = torch.as_tensor(record.get("points_b", []), device=zero.device, dtype=torch.float32).reshape(-1, 2)
            count = min(points_a.shape[0], points_b.shape[0])
            if count == 0:
                continue
            points_a = points_a[:count].clamp(0.0, 1.0)
            points_b = points_b[:count].clamp(0.0, 1.0)
            weights = torch.as_tensor(
                record.get("weights", [1.0] * count),
                device=zero.device,
                dtype=torch.float32,
            )[:count]
            source_is_first = view_a <= view_b
            source_points = points_a if source_is_first else points_b
            target_points = points_b if source_is_first else points_a
            source_query = association["query_a"] if source_is_first else association["query_b"]
            target_key = association["key_b"] if source_is_first else association["key_a"]
            target_support = association["support_b"] if source_is_first else association["support_a"]
            target_query = association["query_b"] if source_is_first else association["query_a"]
            source_key = association["key_a"] if source_is_first else association["key_b"]
            source_support = association["support_a"] if source_is_first else association["support_b"]
            correlation = association["correlation"]
            if not source_is_first:
                correlation = correlation.permute(0, 1, 4, 5, 2, 3).contiguous()
            if batch_index >= correlation.shape[0]:
                continue

            level_losses: List[torch.Tensor] = []
            level_accuracies: List[torch.Tensor] = []
            for level in range(len(self.feature_channels)):
                query_source = source_query[level]
                key_target = target_key[level]
                query_target = target_query[level]
                key_source = source_key[level]
                if batch_index >= query_source.shape[0]:
                    continue
                _, _, source_height, source_width = query_source.shape
                _, _, target_height, target_width = key_target.shape
                source_x = torch.round(source_points[:, 0] * (source_width - 1)).long()
                source_y = torch.round(source_points[:, 1] * (source_height - 1)).long()
                target_x = torch.round(target_points[:, 0] * (target_width - 1)).long()
                target_y = torch.round(target_points[:, 1] * (target_height - 1)).long()
                source_index = source_y * source_width + source_x
                target_index = target_y * target_width + target_x

                if level == self.coarse_level:
                    _, _, height_a, width_a, height_b, width_b = correlation.shape
                    source_coarse = (
                        torch.round(source_points[:, 1] * (height_a - 1)).long() * width_a
                        + torch.round(source_points[:, 0] * (width_a - 1)).long()
                    )
                    target_coarse = (
                        torch.round(target_points[:, 1] * (height_b - 1)).long() * width_b
                        + torch.round(target_points[:, 0] * (width_b - 1)).long()
                    )
                    forward_logits = correlation[batch_index, 0].view(
                        height_a * width_a, height_b * width_b
                    )[source_coarse]
                    reverse_logits = correlation[batch_index, 0].permute(2, 3, 0, 1).contiguous()
                    reverse_logits = reverse_logits.view(height_b * width_b, height_a * width_a)[target_coarse]
                    forward_logits = forward_logits / max(self.temperature, 1e-6)
                    reverse_logits = reverse_logits / max(self.temperature, 1e-6)
                    forward_target = target_coarse
                    reverse_target = source_coarse
                else:
                    source_vectors = query_source[batch_index].flatten(1).transpose(0, 1)[source_index]
                    target_vectors = key_target[batch_index].flatten(1)
                    forward_logits = torch.matmul(source_vectors, target_vectors) / max(self.temperature, 1e-6)
                    forward_logits = forward_logits + 0.5 * target_support[level][batch_index].flatten()
                    target_vectors_reverse = query_target[batch_index].flatten(1).transpose(0, 1)[target_index]
                    source_vectors_reverse = key_source[batch_index].flatten(1)
                    reverse_logits = torch.matmul(target_vectors_reverse, source_vectors_reverse) / max(self.temperature, 1e-6)
                    reverse_logits = reverse_logits + 0.5 * source_support[level][batch_index].flatten()
                    forward_target = target_index
                    reverse_target = source_index

                forward_loss = F.cross_entropy(forward_logits, forward_target, reduction="none")
                reverse_loss = F.cross_entropy(reverse_logits, reverse_target, reduction="none")
                denominator = weights.sum().clamp_min(1e-6)
                level_losses.append((((forward_loss + reverse_loss) * 0.5) * weights).sum() / denominator)
                forward_correct = (forward_logits.argmax(dim=1) == forward_target).float()
                reverse_correct = (reverse_logits.argmax(dim=1) == reverse_target).float()
                level_accuracies.append((((forward_correct + reverse_correct) * 0.5) * weights).sum() / denominator)

            if level_losses:
                losses.append(torch.stack(level_losses).mean())
                accuracies.append(torch.stack(level_accuracies).mean().detach())
                valid_points += count * len(level_losses)

        return {
            "loss": torch.stack(losses).mean() if losses else zero,
            "accuracy": torch.stack(accuracies).mean() if accuracies else zero.detach(),
            "valid_points": torch.tensor(float(valid_points), device=zero.device),
        }

    @staticmethod
    def predict_points(
        association: Dict[str, Any],
        points: torch.Tensor,
        batch_index: int = 0,
        direction: str = "a_to_b",
        level: int = 0,
    ) -> torch.Tensor:
        """Sample the final soft correspondence field at normalized source points."""
        if direction == "a_to_b":
            grid = association["grid_a_to_b"][level]
        elif direction == "b_to_a":
            grid = association["grid_b_to_a"][level]
        else:
            raise ValueError("direction must be 'a_to_b' or 'b_to_a'")
        points = torch.as_tensor(points, device=grid.device, dtype=grid.dtype).reshape(-1, 2).clamp(0.0, 1.0)
        if points.numel() == 0:
            return points
        sample_grid = (points * 2.0 - 1.0).view(1, -1, 1, 2)
        field = grid[batch_index : batch_index + 1].permute(0, 3, 1, 2)
        predicted = F.grid_sample(field, sample_grid, mode="bilinear", align_corners=True)
        predicted = predicted[0, :, :, 0].transpose(0, 1)
        return ((predicted + 1.0) * 0.5).clamp(0.0, 1.0)

class DualReliabilityIntegrator(nn.Module):
    """Target-anchored residual integration controlled by spatial and semantic reliability."""

    def __init__(self, feature_channels: Sequence[int], match_dim: int) -> None:
        super().__init__()
        self.context_projection = nn.ModuleList(
            nn.Conv2d(match_dim, channel, 1) for channel in feature_channels
        )
        self.residual = nn.ModuleList(
            nn.Sequential(
                ConvBNAct(channel * 4, channel, 1),
                ConvBNAct(channel, channel, 3),
                nn.Conv2d(channel, channel, 1),
            )
            for channel in feature_channels
        )
        self.semantic_gate = nn.ModuleList(
            nn.Sequential(
                ConvBNAct(channel * 4 + 1, max(channel // 2, 16), 1),
                nn.Conv2d(max(channel // 2, 16), 1, 1),
            )
            for channel in feature_channels
        )
        self.level_scale = nn.Parameter(torch.full((len(feature_channels),), -2.0))
        for block in self.residual:
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)
        for block in self.semantic_gate:
            nn.init.zeros_(block[-1].weight)
            nn.init.constant_(block[-1].bias, -2.5)

    def forward(
        self,
        features: List[torch.Tensor],
        transported_context: List[torch.Tensor],
        spatial_reliability: List[torch.Tensor],
        view_mask: torch.Tensor,
    ) -> List[torch.Tensor]:
        batch, views = view_mask.shape
        enhanced: List[torch.Tensor] = []
        for level, feature in enumerate(features):
            _, _, channels, height, width = feature.shape
            context = self.context_projection[level](
                transported_context[level].reshape(
                    batch * views,
                    self.context_projection[level].in_channels,
                    height,
                    width,
                )
            ).reshape(batch, views, channels, height, width)
            reliability = spatial_reliability[level].reshape(batch, views, 1, height, width).clamp(0.0, 1.0)
            comparison = torch.cat(
                [feature, context, torch.abs(feature - context), feature * context],
                dim=2,
            )
            delta = self.residual[level](
                comparison.reshape(batch * views, channels * 4, height, width)
            ).reshape(batch, views, channels, height, width)
            gate_input = torch.cat([comparison, reliability], dim=2)
            gate = torch.sigmoid(
                self.semantic_gate[level](
                    gate_input.reshape(batch * views, channels * 4 + 1, height, width)
                )
            ).reshape(batch, views, 1, height, width)
            beta = 0.35 * torch.sigmoid(self.level_scale[level])
            valid = view_mask[:, :, None, None, None].to(feature.dtype)
            enhanced.append(feature + valid * beta * reliability * gate * delta)
        return enhanced


class CoroLCT(nn.Module):
    """Lesion-conditioned cross-view transport for multi-view CAG detection."""

    VALID_STAGES = {"detector", "association", "transport", "inference"}

    def __init__(
        self,
        num_classes: int = 1,
        yolo_cfg: str = "yolov8s-obb.yaml",
        pretrained_weights: str | None = None,
        match_dim: int = 96,
        temperature: float = 0.07,
        fine_window: int = 5,
    ) -> None:
        super().__init__()
        self.detector = OBBDetector(
            num_classes=num_classes,
            yolo_cfg=yolo_cfg,
            pretrained_weights=pretrained_weights,
        )
        feature_channels = self.detector.feature_channels
        self.association = DetectionConditionedAssociation(
            feature_channels=feature_channels,
            match_dim=match_dim,
            temperature=temperature,
            fine_window=fine_window,
        )
        self.integrator = DualReliabilityIntegrator(feature_channels, match_dim=match_dim)
        self.num_classes = int(num_classes)
        self.yolo_cfg = str(yolo_cfg)
        self.match_dim = int(match_dim)
        self.temperature = float(temperature)
        self.fine_window = int(fine_window)
        self.transport_enabled = False
        self.training_stage = "inference"
        self.set_training_stage("inference")

    def model_config(self) -> Dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "yolo_cfg": self.yolo_cfg,
            "match_dim": self.match_dim,
            "temperature": self.temperature,
            "fine_window": self.fine_window,
        }

    def set_training_stage(self, stage: str) -> None:
        """Apply the freezing rules reported in Appendix A.2."""
        if stage not in self.VALID_STAGES:
            raise ValueError(f"Unknown stage: {stage}")
        for parameter in self.parameters():
            parameter.requires_grad = False

        if stage == "detector":
            for parameter in self.detector.parameters():
                parameter.requires_grad = True
        elif stage == "association":
            modules: Sequence[nn.Module] = (
                self.association.query_projection,
                self.association.key_projection,
                self.association.support_projection,
                self.association.consensus,
            )
            for module in modules:
                for parameter in module.parameters():
                    parameter.requires_grad = True
        elif stage == "transport":
            modules = (
                self.association.value_projection,
                self.association.support_projection,
                self.integrator,
            )
            for module in modules:
                for parameter in module.parameters():
                    parameter.requires_grad = True

        self.training_stage = stage
        self.transport_enabled = stage in {"transport", "inference"}

    def forward_single_view(self, images: torch.Tensor) -> Any:
        return self.detector(images)

    def forward_multiview(
        self,
        images: torch.Tensor,
        view_mask: torch.Tensor | None = None,
        keypoint_records: List[Dict[str, Any]] | None = None,
        force_transport: bool | None = None,
    ) -> Dict[str, Any]:
        if images.ndim != 5:
            raise ValueError("images must have shape B x V x C x H x W")
        batch, views, channels, height, width = images.shape
        if view_mask is None:
            view_mask = torch.ones((batch, views), dtype=torch.bool, device=images.device)
        flat_images = images.reshape(batch * views, channels, height, width)
        base_output = self.detector(flat_images)
        flat_features = self.detector.neck_features(base_output)
        features = [
            feature.reshape(batch, views, *feature.shape[1:])
            for feature in flat_features
        ]
        use_transport = self.transport_enabled if force_transport is None else bool(force_transport)
        need_association = use_transport or bool(keypoint_records)
        pair_associations: Dict[Tuple[int, int], Dict[str, Any]] = {}
        transported = [
            feature.new_zeros((batch, views, self.match_dim, *feature.shape[-2:]))
            for feature in flat_features
        ]
        reliability_mass = [
            feature.new_zeros((batch, views, 1, *feature.shape[-2:]))
            for feature in flat_features
        ]

        if need_association:
            for view_a in range(views):
                for view_b in range(view_a + 1, views):
                    valid_pair = (view_mask[:, view_a] & view_mask[:, view_b]).to(flat_features[-1].dtype)
                    valid_pair = valid_pair.view(batch, 1, 1, 1)
                    features_a = [level[:, view_a] for level in features]
                    features_b = [level[:, view_b] for level in features]
                    association = self.association.forward_pair(
                        features_a,
                        features_b,
                        compute_transport=use_transport,
                    )
                    pair_associations[(view_a, view_b)] = association
                    if not use_transport:
                        continue
                    for level in range(len(features)):
                        reliability_b_to_a = association["reliability_b_to_a"][level] * valid_pair
                        reliability_a_to_b = association["reliability_a_to_b"][level] * valid_pair
                        transported[level][:, view_a] += (
                            reliability_b_to_a * association["transport_b_to_a"][level]
                        )
                        transported[level][:, view_b] += (
                            reliability_a_to_b * association["transport_a_to_b"][level]
                        )
                        reliability_mass[level][:, view_a] += reliability_b_to_a
                        reliability_mass[level][:, view_b] += reliability_a_to_b

        normalized_context = [
            context / mass.clamp_min(1e-6)
            for context, mass in zip(transported, reliability_mass)
        ]
        spatial_reliability = [mass.clamp(0.0, 1.0) for mass in reliability_mass]
        enhanced_features = (
            self.integrator(features, normalized_context, spatial_reliability, view_mask)
            if use_transport
            else features
        )
        enhanced_flat = [
            feature.reshape(batch * views, *feature.shape[2:])
            for feature in enhanced_features
        ]
        output = self.detector.run_head(enhanced_flat) if use_transport else base_output
        result: Dict[str, Any] = {
            "output": output,
            "base_output": base_output,
            "base_features": features,
            "enhanced_features": enhanced_features,
            "pair_associations": pair_associations,
            "spatial_reliability": spatial_reliability,
            "view_mask": view_mask,
            "transport_enabled": use_transport,
        }
        if keypoint_records is not None:
            result["association_loss"] = self.association.association_loss(
                pair_associations,
                keypoint_records,
            )
        return result

    def forward_case(self, images: torch.Tensor, **kwargs: Any) -> Dict[str, Any]:
        if images.ndim != 4:
            raise ValueError("images must have shape V x C x H x W")
        return self.forward_multiview(images.unsqueeze(0), **kwargs)

    def parameter_counts(self) -> Dict[str, int]:
        return {
            "total": sum(parameter.numel() for parameter in self.parameters()),
            "trainable": sum(
                parameter.numel() for parameter in self.parameters() if parameter.requires_grad
            ),
        }