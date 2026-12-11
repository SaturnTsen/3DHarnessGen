from __future__ import annotations

import os
import json
from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

from transformers.trainer_pt_utils import BatchRebalanceSampler
from trl.trainer.sft_trainer import SFTTrainer as TRLSFTTrainer

from harness_training.config import TrainingConfig
from harness_training.data.base import DatasetBundle
from harness_training.dataloader import SFTDataLoader
from harness_training.chat_templates.base import BaseTemplate
from harness_training.trainers.tracking import tracking_session
from harness_training.types import Metrics
from .base import BaseTrainer
from .best_checkpoints import BestCheckpointsCallback
from .checkpoint_helper import CheckpointMetadata, TrainingRun, write_metadata

if TYPE_CHECKING:
    from torch.nn import Module
    from accelerate.utils import FullyShardedDataParallelPlugin
    from datasets import Dataset
    from transformers.processing_utils import ProcessorMixin
    from trl.trainer.sft_config import SFTConfig
    from .parallel_sft_trainer import ParallelSFTTrainer


class SFTTrainer(BaseTrainer):
    def __init__(self, config: TrainingConfig):
        if config.method.name != "sft":
            raise ValueError(f"Unsupported training method: {config.method.name}")
        super().__init__(config)
        self.backend: DataLoaderSFTTrainer | ParallelSFTTrainer | None = None

    def validate_parallel_runtime(self) -> None:
        parallel = self.config.method.backend.parallelism_config
        if parallel is None:
            return
        TrainingConfig.model_validate(self.config.model_dump())
        expected = parallel.dp_replicate_size * parallel.dp_shard_size * parallel.tp_size * parallel.cp_size
        if int(os.environ.get('WORLD_SIZE', '1')) != expected:
            raise ValueError(f'TP/CP topology requires torchrun WORLD_SIZE={expected}')

    def build_arguments(self, output_dir: Path) -> SFTConfig:
        self.validate_parallel_runtime()
        from trl.trainer.sft_config import SFTConfig

        return SFTConfig(**self._argument_options(output_dir))

    def _argument_options(self, output_dir: Path) -> dict:
        from trl.trainer.sft_config import SFTConfig

        cfg = self.config.method
        options = cfg.backend.model_dump(mode="json")
        options.update(
            output_dir=str(output_dir / "checkpoints"),
            learning_rate=cfg.learning_rate, num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            gradient_checkpointing=cfg.gradient_checkpointing,
            warmup_steps=cfg.warmup_ratio, weight_decay=cfg.weight_decay,
            logging_steps=cfg.logging_steps, save_steps=cfg.save_steps,
            # BestCheckpointsCallback replaces backend rotation, which keeps only one best checkpoint.
            save_total_limit=cfg.save_total_limit if cfg.save_best_limit is None else None,
            eval_steps=cfg.eval_steps, use_cpu=cfg.use_cpu, dataloader_num_workers=cfg.dataloader_workers,
            seed=self.config.experiment.seed,
        )
        required = {field.name for field in fields(SFTConfig) if field.init}
        if options.keys() != required:
            raise ValueError(f"SFTConfig fields changed: missing={sorted(required - options.keys())}, "
                             f"unknown={sorted(options.keys() - required)}")
        return options

    def run(self) -> Metrics:
        from transformers import set_seed

        self.validate_parallel_runtime()
        TrainingConfig.model_validate(self.config.model_dump())
        if self.config.method.backend.parallelism_config is not None:
            return self._run_parallel()
        run = TrainingRun.inspect(self.config, device_num=int(os.environ.get("WORLD_SIZE", "1")))
        if run.completed:
            return cast(Metrics, json.loads((run.output_dir / "metrics.json").read_text(encoding="utf-8")))
        data = self._prepare_run(initialize=run.resume_from is None)
        cfg = self.config.method
        if (cfg.backend.eval_strategy != "no" or cfg.backend.do_eval) and not data.validation:
            raise ValueError("Configured evaluation requires a nonempty validation split")
        output = self.config.experiment.output_dir
        args = self.build_arguments(output)
        set_seed(self.config.experiment.seed)
        trainer_class = DataLoaderSFTTrainer
        backend_options = {}
        if cfg.long_context is not None:
            from .long_context_sft_trainer import LongContextSFTTrainer

            trainer_class = LongContextSFTTrainer
            backend_options["loss_chunk_size"] = cfg.long_context.loss_chunk_size
        is_main_process = int(os.environ.get("RANK", "0")) == 0
        if is_main_process:
            run.save(completed=False)
        with tracking_session(self.config, is_main_process=is_main_process, resume=run.existing):
            self.backend = trainer_class(
                model=self.model.load(initialize=run.resume_from is None), args=args,
                processing_class=cast("ProcessorMixin", self.model.processor), config_hashes=run.config_hashes,
                data=data, template=self.template, pad_token_id=cast(int, self.model.processor.tokenizer.pad_token_id),
                autocast_adapter_dtype=(self.config.model.tuning == "lora"
                                        and self.config.model.adapter.autocast_adapter_dtype),
                **backend_options, **cfg.trainer.model_dump(),
            )
            if cfg.save_best_limit is not None:
                self.backend.add_callback(BestCheckpointsCallback(cfg.save_best_limit, cfg.save_total_limit))
            if cfg.executability is not None:
                from harness_training.evaluation.generation import VLLMGenerator
                from .executability import ExecutabilityCallback

                # The training model is already loaded; see VLLMGenerator for why the order matters.
                generator = VLLMGenerator(self.config.model.path, self.config.model.dtype, cfg.executability)
                self.backend.add_callback(ExecutabilityCallback(
                    cfg.executability, self.template, data.validation, generator, output,
                    thinking=self.config.template.enable_thinking))
            result = self.backend.train(resume_from_checkpoint=str(run.resume_from) if run.resume_from else None)
            metrics: Metrics = dict(result.metrics)
            if cfg.backend.do_eval:
                metrics.update(self.backend.evaluate())
            self.backend.save_state()
            # All ranks participate in gathering the final FSDP weights.
            if self.backend.is_fsdp_enabled:
                fsdp_plugin = cast("FullyShardedDataParallelPlugin", self.backend.accelerator.state.fsdp_plugin)
                fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
            self.backend.save_model(str(output / "final"))
            self.backend.accelerator.wait_for_everyone()
            if self.backend.is_world_process_zero():
                self.backend.save_metrics("train", metrics)
                self._write_json(output / "metrics.json", metrics)
                run.save(completed=True)
        return metrics

    def _run_parallel(self) -> Metrics:
        from datetime import timedelta
        import torch
        import torch.distributed as dist
        from transformers import set_seed
        from harness_training.distributed.topology import ParallelTopology
        from .parallel_sft_trainer import ParallelSFTTrainer

        cfg = self.config.method
        self._argument_options(self.config.experiment.output_dir)
        parallel = cfg.backend.parallelism_config
        device_type = 'cpu' if cfg.use_cpu else 'cuda'
        if device_type == 'cuda':
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
            torch.backends.cuda.matmul.allow_tf32 = cfg.backend.tf32
            torch.backends.cudnn.allow_tf32 = cfg.backend.tf32
        owns_group = not dist.is_initialized()
        if owns_group:
            dist.init_process_group('gloo' if cfg.use_cpu else 'nccl',
                                    timeout=timedelta(seconds=cfg.backend.ddp_timeout))
        try:
            topology = ParallelTopology.create(data_size=1, context_size=parallel.cp_size,
                                               tensor_size=parallel.tp_size, device_type=device_type)
            run = TrainingRun.inspect(self.config, device_num=topology.data_size)
            if run.completed:
                return cast(Metrics, json.loads((run.output_dir / 'metrics.json').read_text()))
            set_seed(self.config.experiment.seed)
            data = self._prepare_run(initialize=run.resume_from is None)
            if (cfg.backend.eval_strategy != 'no' or cfg.backend.do_eval) and not data.validation:
                raise ValueError('Configured evaluation requires a nonempty validation split')
            # All model-parallel ranks must see exactly the same ordered sample index.
            signatures = [None] * dist.get_world_size()
            dist.all_gather_object(signatures, {
                'sources': data.source_hashes,
                'samples': [(e.id, data.target_counts[e.id]) for e in data.train + data.validation]})
            if any(value != signatures[0] for value in signatures):
                raise ValueError('Model-parallel ranks prepared different training data or labels')
            model = self.model.load_parallel(topology, initialize=run.resume_from is None)
            if not cfg.use_cpu:
                torch.cuda.empty_cache()
            if dist.get_rank() == 0:
                run.save(completed=False)
            dist.barrier()
            with tracking_session(self.config, is_main_process=dist.get_rank() == 0, resume=run.existing):
                self.backend = ParallelSFTTrainer(
                    config=self.config, model=model, topology=topology, data=data,
                    template=self.template, processor=self.model.processor, run=run)
                return self.backend.train()
        finally:
            if owns_group:
                dist.destroy_process_group()


class DataLoaderSFTTrainer(TRLSFTTrainer):
    def __init__(self, *, data: DatasetBundle, template: BaseTemplate, pad_token_id: int,
                 autocast_adapter_dtype: bool,
                 config_hashes: dict[str, str] | None = None, **kwargs):
        self.examples = data.train + data.validation
        self.template = template
        self.pad_token_id = pad_token_id
        self.config_hashes = config_hashes
        self._eval_dataloaders = {}
        super().__init__(
            train_dataset=SFTDataLoader.index_dataset(range(len(data.train))),
            eval_dataset=SFTDataLoader.index_dataset(range(len(data.train), len(self.examples)))
            if data.validation else None,
            data_collator=partial(SFTDataLoader.collate, template=template,
                                  examples=self.examples, pad_token_id=pad_token_id),
            **kwargs,
        )
        # TRL downcasts quantized models' trainable parameters to BF16 during
        # initialization, overriding PEFT's configured FP32 adapter storage.
        # Restore it before Adam creates its parameter and moment states so
        # small updates accumulate instead of disappearing in BF16 rounding.
        model = cast("Module", self.model)
        if autocast_adapter_dtype and (
            getattr(model, "is_loaded_in_4bit", False)
            or getattr(model, "is_loaded_in_8bit", False)
        ):
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.data = parameter.data.float()

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        if self.config_hashes is not None:
            self.accelerator.wait_for_everyone()
            if self.is_world_process_zero():
                path = Path(cast(str, self.args.output_dir)) / f"checkpoint-{self.state.global_step}"
                write_metadata(path / "checkpoint_complete.json", CheckpointMetadata(
                    config_hashes=self.config_hashes, global_step=self.state.global_step,
                    device_num=self.accelerator.num_processes,
                ))

    def _init_training_state(self, max_steps, num_update_steps_per_epoch, num_train_epochs,
                             resume_from_checkpoint, trial):
        position = super()._init_training_state(
            max_steps, num_update_steps_per_epoch, num_train_epochs, resume_from_checkpoint, trial,
        )
        self.state.train_batch_size = self._train_batch_size
        return position

    def _load_optimizer_and_scheduler(self, checkpoint):
        if (checkpoint is not None and self.args.use_cpu and self.args.world_size > 1
                and not self.is_fsdp_enabled and not self.is_deepspeed_enabled):
            import torch

            # The pinned backend passes cpu:0 to torch.load, which accepts cpu.
            cast(torch.optim.Optimizer, self.optimizer).load_state_dict(torch.load(
                Path(checkpoint) / "optimizer.pt", map_location="cpu", weights_only=True,
            ))
            cast(torch.optim.lr_scheduler.LRScheduler, self.lr_scheduler).load_state_dict(torch.load(
                Path(checkpoint) / "scheduler.pt", map_location="cpu", weights_only=True,
            ))
        else:
            super()._load_optimizer_and_scheduler(checkpoint)

    def _get_dataloader(self, dataset, description, batch_size, sampler_fn=None,
                        is_training=False, dataloader_key=None):
        sampler = sampler_fn(dataset) if sampler_fn is not None else None
        loader = SFTDataLoader(
            cast("Dataset", dataset), self.template, self.examples, self.pad_token_id,
            args=cast("SFTConfig", self.args),
            batch_size=batch_size, sampler=sampler, is_training=is_training,
        )
        prepared = self.accelerator.prepare(loader)
        if isinstance(sampler, BatchRebalanceSampler):
            # The backend sampler already assigns batches to ranks.
            prepared.batch_sampler.num_processes = 1
            prepared.batch_sampler.process_index = 0
        if dataloader_key is not None and self.args.dataloader_persistent_workers:
            self._eval_dataloaders[dataloader_key] = prepared
        return prepared
