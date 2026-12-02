from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harness_training.types import TensorInputs

from harness_training.config import TemplateConfig
from harness_training.data.base import TrainingExample

if TYPE_CHECKING:
    from PIL.Image import Image


class TemplateError(ValueError):
    pass


class SampleTooLong(TemplateError):
    pass


@dataclass
class RenderedExample:
    prompt: str
    text: str
    images: tuple[Path, ...]


@dataclass
class GenerationPrompt:
    """Inference-engine input: the prompt text, its images in order, and the image processor settings."""

    text: str
    images: list[Image]
    processor_kwargs: dict[str, Any]


class BaseTemplate(ABC):
    config: TemplateConfig

    @abstractmethod
    def render(self, example: TrainingExample) -> RenderedExample:
        """Convert existing v3 to the target model's chat format."""

    @abstractmethod
    def encode(self, example: TrainingExample) -> TensorInputs:
        """Create model inputs and labels for the selected reply only."""

    @abstractmethod
    def encode_prompt(self, example: TrainingExample) -> TensorInputs:
        """Create generation inputs: the context before the selected reply, without the reply."""

    @abstractmethod
    def generation_prompt(self, example: TrainingExample) -> GenerationPrompt:
        """The context before the selected reply for an inference engine; it encodes as encode_prompt."""
