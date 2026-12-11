from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
from harness_training.types import Processor

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedModel
    from torch.nn import Module
    from harness_training.distributed.topology import ParallelTopology
from harness_training.config import LongContextConfig, ModelConfig


class BaseModel(ABC):
    config: ModelConfig
    long_context: LongContextConfig | None

    @abstractmethod
    def validate_runtime(self, *, initialize: bool = True) -> None:
        """Check training-only requirements without allocating model weights."""

    @property
    @abstractmethod
    def processor(self) -> Processor:
        """The processor owned by this model implementation."""

    @abstractmethod
    def load(self, *, initialize: bool = True) -> PreTrainedModel | PeftModel:
        """Load model weights and apply trainable-parameter settings."""

    @abstractmethod
    def load_parallel(self, topology: ParallelTopology, *, initialize: bool) -> Module:
        """Load the model and compose its explicit tensor/context parallel modules."""
