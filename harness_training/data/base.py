from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol
from harness_training.types import DataReport, Rejection
from .contract import Trajectory, TrainingSegment


def directory_identity(path: Path) -> tuple[str, str]:
    """Read scene/object identity from the two supported trajectory layouts."""
    if path.parent.name == "post_train_trajectory":
        return path.parents[3].name, path.parent.parent.name
    if path.parent.parent.name in {"Single-view", "Multi-view"}:
        return path.parent.parent.name, path.parent.name
    raise ValueError("Expected scene/model/instance/post_train_trajectory or Single-view|Multi-view/instance layout")


@dataclass
class TrajectoryRecord:
    path: Path
    line: int
    instance: str
    row: Trajectory | TrainingSegment
    images_by_message: tuple[tuple[Path, ...], ...]

    @property
    def scene(self) -> str:
        return directory_identity(self.path)[0] if isinstance(self.row, TrainingSegment) else self.row.metadata.scene

    @property
    def session_id(self) -> str:
        return f"line:{self.line}" if isinstance(self.row, TrainingSegment) else self.row.metadata.session_id


@dataclass(frozen=True)
class TrainingExample:
    """A view into an existing trajectory; no additional data export."""

    record: TrajectoryRecord
    indices: tuple[int, ...]
    target_indices: tuple[int, ...]
    step_id: str

    @property
    def target_index(self) -> int:
        """The last target, used for generation preview and inference."""
        return self.target_indices[-1]

    def for_target(self, target: int) -> TrainingExample:
        """The causal prefix ending at one of this sample's selected replies."""
        return replace(self, indices=tuple(i for i in self.indices if i <= target), target_indices=(target,))

    @property
    def id(self) -> str:
        return f"{self.record.scene}:{self.record.instance}:{self.record.session_id}:{self.step_id}"


@dataclass
class DatasetBundle:
    train: list[TrainingExample] = field(default_factory=list[TrainingExample])
    validation: list[TrainingExample] = field(default_factory=list[TrainingExample])
    test: list[TrainingExample] = field(default_factory=list[TrainingExample])
    assignments: dict[str, str] = field(default_factory=dict[str, str])
    rejected: list[Rejection] = field(default_factory=list[Rejection])
    source_hashes: dict[str, str] = field(default_factory=dict[str, str])
    target_counts: dict[str, int] = field(default_factory=dict[str, int])

    def examples(self, split: Literal["train", "validation", "test"]) -> list[TrainingExample]:
        match split:
            case "train":
                return self.train
            case "validation":
                return self.validation
            case "test":
                return self.test

    def report(self) -> DataReport:
        return {
            "objects": len(self.assignments),
            "samples": {"train": len(self.train), "validation": len(self.validation), "test": len(self.test)},
            "rejected": len(self.rejected),
            "assignments": self.assignments,
        }


class PreparationWorkers(Protocol):
    rank: int
    world_size: int

    def gather[T](self, phase: str, value: T) -> list[T]: ...

    def progress(self, phase: str, total: int) -> AbstractContextManager[Callable[[], None]]: ...


class SerialPreparationWorkers:
    def __init__(self) -> None:
        self.rank = 0
        self.world_size = 1

    def gather[T](self, phase: str, value: T) -> list[T]:
        return [value]

    def progress(self, phase: str, total: int) -> AbstractContextManager[Callable[[], None]]:
        return nullcontext(lambda: None)


class BaseDataset(ABC):
    @abstractmethod
    def prepare(self, *, workers: PreparationWorkers | None = None) -> DatasetBundle:
        """Read existing records and select training targets in memory."""
