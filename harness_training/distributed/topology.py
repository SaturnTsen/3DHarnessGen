"""Orthogonal data, context and tensor groups for model-parallel training."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.nn import functional as F


@dataclass(frozen=True)
class ParallelTopology:
    mesh: DeviceMesh

    @classmethod
    def create(cls, *, data_size: int, context_size: int, tensor_size: int, device_type: str):
        if min(data_size, context_size, tensor_size) < 1:
            raise ValueError("All parallel dimensions must be positive")
        if data_size * context_size * tensor_size != dist.get_world_size():
            raise ValueError("World size must equal data_size * context_size * tensor_size")
        mesh = init_device_mesh(device_type, (data_size, context_size, tensor_size),
                                mesh_dim_names=("data", "context", "tensor"))
        return cls(mesh)

    @property
    def data_size(self) -> int:
        return self.mesh["data"].size()

    @property
    def data_rank(self) -> int:
        return self.mesh["data"].get_local_rank()

    @property
    def context_group(self) -> dist.ProcessGroup:
        return self.mesh["context"].get_group()

    @property
    def tensor_group(self) -> dist.ProcessGroup:
        return self.mesh["tensor"].get_group()


@dataclass(frozen=True)
class ContextPartition:
    hidden: torch.Tensor
    position_ids: torch.Tensor
    shifted_labels: torch.Tensor
    original_length: int
    padded_length: int


def partition_context(hidden: torch.Tensor, position_ids: torch.Tensor, labels: torch.Tensor, *,
                      group: dist.ProcessGroup, ignore_index: int) -> ContextPartition:
    """Shift labels globally before slicing to preserve boundary predictions.

    Multimodal position IDs must already have been computed using full image
    grids. Hidden states must already contain their image embeddings. This
    function never slices pixel patches or infers new image positions.
    """
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    length = hidden.shape[-2]
    if labels.shape != hidden.shape[:-1] or position_ids.shape[-1] != length:
        raise ValueError("Hidden states, positions and labels must share the global sequence length")
    padding = (-length) % size
    shifted = F.pad(labels[..., 1:], (0, 1 + padding), value=ignore_index)
    hidden = F.pad(hidden, (0, 0, 0, padding))
    # Padding is at the global tail and has no labels; existing multimodal
    # coordinates are preserved exactly, including their channel dimension.
    positions = F.pad(position_ids, (0, padding))
    return ContextPartition(
        hidden.chunk(size, dim=-2)[rank].contiguous(),
        positions.chunk(size, dim=-1)[rank].contiguous(),
        shifted.chunk(size, dim=-1)[rank].contiguous(), length, length + padding,
    )
