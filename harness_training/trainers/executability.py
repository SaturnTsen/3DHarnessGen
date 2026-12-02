"""After each evaluation, generate a reply for every validation sample and check its Blender code."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

from transformers import TrainerCallback
from transformers.utils import logging

from harness_training.config import ExecutabilityConfig
from harness_training.data.base import TrainingExample
from harness_training.evaluation.executability import RunStatus, check_responses, render_paths, summarize
from harness_training.chat_templates.base import BaseTemplate

if TYPE_CHECKING:
    from harness_training.evaluation.generation import VLLMGenerator
    from peft import PeftModel
    from transformers import TrainerControl, TrainerState, TrainingArguments


class ExecutabilityCallback(TrainerCallback):
    """Adds eval_executability and related metrics to the evaluations at multiples of config.steps.

    The main process saves the current LoRA adapter; every process then generates replies
    for its share of the validation samples with its own vLLM engine and runs their code in
    Blender. The statuses are gathered so all processes hold the same metrics.
    """

    def __init__(self, config: ExecutabilityConfig, template: BaseTemplate, examples: list[TrainingExample],
                 generator: VLLMGenerator, output_dir: Path, *, thinking: bool):
        if not examples:
            raise ValueError("executability requires a nonempty validation split")
        self.config, self.template, self.examples = config, template, examples
        self.generator, self.output_dir, self.thinking = generator, output_dir, thinking
        # vLLM caches adapters by id, so every evaluation's adapter gets a new one.
        self.evaluations = 0

    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl,
                    model: PeftModel | None = None, metrics: dict[str, float] | None = None, **kwargs):
        import torch.distributed as dist

        if state.global_step % self.config.steps:
            return
        if model is None or metrics is None:
            raise ValueError("Executability evaluation requires the model and evaluation metrics")
        started = time.monotonic()
        distributed = dist.is_available() and dist.is_initialized()
        rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
        step_dir = self.output_dir / "executability" / f"step_{state.global_step:06d}"
        self.evaluations += 1
        adapter = step_dir / f"adapter_{self.evaluations}"
        if state.is_world_process_zero:
            model.save_pretrained(adapter)
        if distributed:
            dist.barrier()
        indices = list(range(rank, len(self.examples), world))
        # Only the main process draws bars.
        quiet = args.disable_tqdm or not state.is_world_process_zero
        replies = self.generator.generate([self.template.generation_prompt(self.examples[index]) for index in indices],
                                          adapter, self.evaluations, progress=not quiet)
        runs = [(reply, step_dir / f"{index:05d}") for index, reply in zip(indices, replies)]
        with logging.tqdm(total=len(runs), desc="Executability Blender", leave=False,
                          dynamic_ncols=True, disable=quiet) as bar:
            statuses = check_responses(runs, self.config, self.thinking, bar.update)
        local = list(zip(indices, statuses))
        gathered: list[list[tuple[int, RunStatus]]] = [local]
        if distributed:
            gathered = [[] for _ in range(world)]
            dist.all_gather_object(gathered, local)
        results = sorted(item for part in gathered for item in part)
        found = summarize([status for _, status in results])
        found["exec_seconds"] = time.monotonic() - started
        evaluated = {f"eval_{name}": value for name, value in found.items()}
        # The same dict is returned by Trainer.evaluate, so best-model selection can use these metrics.
        metrics.update(evaluated)
        # Trainer.log has already recorded this evaluation; extend that entry for checkpoint scoring.
        entry = state.log_history[-1]
        if entry.get("step") != state.global_step or "eval_loss" not in entry:
            raise ValueError("The latest log entry is not this step's evaluation")
        entry.update(evaluated)
        if state.is_world_process_zero:
            step_dir.mkdir(parents=True, exist_ok=True)
            (step_dir / "results.json").write_text(json.dumps(
                [{"index": index, "id": self.examples[index].id, "status": status} for index, status in results],
                ensure_ascii=False, indent=2) + "\n")
            if "wandb" in cast(list[str], args.report_to):
                import wandb

                if wandb.run is None:
                    raise ValueError("W&B reporting is enabled but no run is active")
                # Every view of the first logged_samples validation samples that rendered.
                renders = [
                    wandb.Image(str(path), caption=f"{self.examples[index].id} view {view}")
                    for index, status in results[:self.config.render.logged_samples] if status == "ok"
                    for view, path in enumerate(render_paths(step_dir / f"{index:05d}", self.config))]
                # Same step axis as Transformers' WandbCallback.
                wandb.log({**{f"eval/{name}": value for name, value in found.items()},
                           **({"eval/renders": renders} if renders else {}),
                           "train/global_step": state.global_step})
