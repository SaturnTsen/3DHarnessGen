"""Match a run by configuration and select a fully saved native checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

from pydantic import Field

from harness_training.config import StrictConfig, TrainingConfig


class RunMetadata(StrictConfig):
    config_hashes: dict[str, str]
    completed: bool


class CheckpointMetadata(StrictConfig):
    config_hashes: dict[str, str]
    global_step: int = Field(gt=0)
    device_num: int = Field(gt=0)


def write_metadata(path: Path, metadata: StrictConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_complete(path: Path, metadata: CheckpointMetadata, config: TrainingConfig) -> bool:
    parallel = config.method.backend.parallelism_config
    if parallel is not None:
        world = parallel.dp_replicate_size * parallel.dp_shard_size * parallel.tp_size * parallel.cp_size
        required = ['trainer_state.json', 'scheduler.pt', 'parallel_progress.json',
                    'adapter_config.json', 'adapter_model.safetensors',
                    *(f'optimizer_rank_{rank}.pt' for rank in range(world)),
                    *(f'rng_state_{rank}.pth' for rank in range(world))]
        return all((path / name).is_file() for name in required)
    model_files = (
        "adapter_model.safetensors", "adapter_model.bin", "model.safetensors",
        "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json",
        "pytorch_model_fsdp.bin", "pytorch_model_fsdp_0/.metadata",
        f"{config.model.adapter.adapter_name}/adapter_model.safetensors",
        f"{config.model.adapter.adapter_name}/adapter_model.bin",
    )
    optimizer_files = ("optimizer.pt", "optimizer.bin", "optimizer_0/.metadata")
    rng_files = (["rng_state.pth"] if metadata.device_num == 1 else
                 [f"rng_state_{rank}.pth" for rank in range(metadata.device_num)])
    required = ["trainer_state.json", "scheduler.pt", *rng_files]
    if config.method.backend.fp16:
        required.append("scaler.pt")
    return (all((path / name).is_file() for name in required)
            and any((path / name).is_file() for name in model_files)
            and any((path / name).is_file() for name in optimizer_files))


@dataclass(frozen=True)
class TrainingRun:
    output_dir: Path
    config_hashes: dict[str, str]
    resume_from: Path | None
    completed: bool
    existing: bool

    @classmethod
    def inspect(cls, config: TrainingConfig, *, device_num: int) -> TrainingRun:
        output = config.experiment.output_dir
        hashes = config.config_hashes(device_num=device_num)
        state_path = output / "run_state.json"
        if not state_path.is_file():
            if ((output / "final").exists() or list((output / "checkpoints").glob("checkpoint-*"))
                    or (output / "wandb_run.json").exists()):
                raise ValueError("Existing training output has no configuration hash; choose another output_dir "
                                 "and use model.init_from to start from its weights")
            return cls(output, hashes, None, False, False)
        prior = RunMetadata.model_validate_json(state_path.read_text(encoding="utf-8"))
        if prior.config_hashes != hashes:
            changed = [name for name in hashes if name != "config" and prior.config_hashes.get(name) != hashes[name]]
            raise ValueError(f"Cannot resume: configuration hash changed in {', '.join(changed)}; "
                             "choose another output_dir for a new training run")
        if prior.completed:
            return cls(output, hashes, None, True, True)
        candidates = []
        for path in (output / "checkpoints").glob("checkpoint-*"):
            marker = path / "checkpoint_complete.json"
            if not marker.is_file():
                continue
            try:
                metadata = CheckpointMetadata.model_validate_json(marker.read_text(encoding="utf-8"))
                state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
            except (ValueError, FileNotFoundError):
                continue
            if (metadata.config_hashes == hashes and state["global_step"] == metadata.global_step
                    and path.name == f"checkpoint-{metadata.global_step}"
                    and checkpoint_complete(path, metadata, config)):
                candidates.append((metadata.global_step, path))
        latest = max(candidates)[1] if candidates else None
        return cls(output, hashes, latest, False, True)

    def save(self, *, completed: bool) -> None:
        write_metadata(self.output_dir / "run_state.json",
                       RunMetadata(config_hashes=self.config_hashes, completed=completed))
