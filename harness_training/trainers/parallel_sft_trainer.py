"""DP1 SFT loop for Qwen tensor/context parallel groups.

Every rank loads the same indexed sample. CP shifts and partitions the sequence
inside the model; gradients are summed over CP after token-normalized backward.
Portable PEFT adapters and per-rank optimizer/RNG files form a complete checkpoint.
"""
from __future__ import annotations

from contextlib import nullcontext
import gc
import json
import math
from pathlib import Path
import random
import shutil
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import SequentialSampler
from transformers import TrainerState, get_scheduler

from harness_training.config import hash_config
from harness_training.dataloader import SFTDataLoader
from .checkpoint_helper import CheckpointMetadata, checkpoint_complete, write_metadata


def epoch_indices(size: int, seed: int, epoch: int, strategy: str) -> list[int]:
    if strategy == 'sequential':
        return list(range(size))
    generator = torch.Generator().manual_seed(seed + epoch)
    return torch.randperm(size, generator=generator).tolist()


class ParallelSFTTrainer:
    def __init__(self, *, config, model, topology, data, template, processor, run):
        self.config, self.model, self.topology = config, model, topology
        self.data, self.template, self.processor, self.run = data, template, processor, run
        self.cfg, self.rank = config.method, dist.get_rank()
        self.data_signature = hash_config({
            'sources': data.source_hashes, 'targets': data.target_counts,
            'train': [e.id for e in data.train], 'validation': [e.id for e in data.validation]})
        self.device = next(model.parameters()).device
        self.state = TrainerState()
        self.epoch_index = self.sample_offset = 0
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        if not self.parameters or any(p.dtype != torch.float32 for p in self.parameters):
            raise ValueError('Model-parallel SFT requires FP32 trainable LoRA parameters')
        cfg, backend = self.cfg, self.cfg.backend
        self.updates_per_epoch = math.ceil(len(data.train) / cfg.gradient_accumulation_steps)
        self.total_steps = cfg.max_steps if cfg.max_steps > 0 else math.ceil(cfg.epochs * self.updates_per_epoch)
        self.optimizer = torch.optim.AdamW(
            self.parameters, lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
            betas=(backend.adam_beta1, backend.adam_beta2), eps=backend.adam_epsilon,
            fused=backend.optim == 'adamw_torch_fused', foreach=False)
        self.scheduler = get_scheduler(
            backend.lr_scheduler_type, self.optimizer,
            num_warmup_steps=math.ceil(self.total_steps * cfg.warmup_ratio), num_training_steps=self.total_steps,
            scheduler_specific_kwargs=backend.lr_scheduler_kwargs)
        self.loader_args = SimpleNamespace(
            **backend.model_dump(), dataloader_num_workers=cfg.dataloader_workers, process_index=self.rank)
        self.state.max_steps = self.total_steps
        self.state.num_train_epochs = math.ceil(self.total_steps / self.updates_per_epoch)
        self.state.train_batch_size = 1
        self.state.is_world_process_zero = self.rank == 0
        if run.resume_from is not None:
            self.restore(run.resume_from)
        else:
            from transformers import set_seed

            set_seed(config.experiment.seed + 104729 * dist.get_rank(topology.context_group))

    def autocast(self):
        return (torch.autocast(self.device.type, dtype=torch.bfloat16)
                if self.cfg.backend.bf16 else nullcontext())

    def loader(self, examples, indices, *, training):
        dataset = SFTDataLoader.index_dataset(indices)
        return SFTDataLoader(
            dataset, self.template, examples, self.processor.tokenizer.pad_token_id,
            args=self.loader_args, batch_size=1, sampler=SequentialSampler(dataset), is_training=training)

    def batch(self, inputs):
        return {key: value.to(self.device) for key, value in inputs.items()}

    def log(self, metrics):
        row = {**metrics, 'step': self.state.global_step, 'epoch': self.state.epoch}
        self.state.log_history.append(row)
        if self.rank == 0:
            print(json.dumps(row, allow_nan=False), flush=True)
            if self.config.tracking.mode != 'disabled':
                import wandb

                wandb.log(metrics, step=self.state.global_step)

    def evaluate(self):
        self.model.eval()
        sums = torch.zeros(3, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            for inputs in self.loader(self.data.validation, list(range(len(self.data.validation))), training=False):
                with self.autocast():
                    hidden, labels = self.model(self.batch(inputs))
                    loss, _, count, entropy = self.model.loss(hidden, labels)
                sums[0] += loss.detach().double() * count
                sums[1] += entropy.detach().double() * count
                # The denominator is already global over CP, so count it once.
                if dist.get_rank(self.topology.context_group) == 0:
                    sums[2] += count
        dist.all_reduce(sums, group=self.topology.context_group)
        metrics = {'eval_loss': float(sums[0] / sums[2].clamp(min=1)),
                   'eval_entropy': float(sums[1] / sums[2].clamp(min=1))}
        self.model.train()
        self.log(metrics)
        return metrics

    def checkpoint(self):
        path = self.config.experiment.output_dir / 'checkpoints' / f'checkpoint-{self.state.global_step}'
        if self.rank == 0:
            path.mkdir(parents=True, exist_ok=True)
            (path / 'checkpoint_complete.json').unlink(missing_ok=True)
        dist.barrier()
        self.model.save_adapter(path)
        torch.save(self.optimizer.state_dict(), path / f'optimizer_rank_{self.rank}.pt')
        torch.save({'python': random.getstate(), 'numpy': np.random.get_state(), 'cpu': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None},
                   path / f'rng_state_{self.rank}.pth')
        dist.barrier()
        if self.rank == 0:
            self.processor.save_pretrained(path)
            torch.save(self.scheduler.state_dict(), path / 'scheduler.pt')
            self.state.save_to_json(path / 'trainer_state.json')
            (path / 'parallel_progress.json').write_text(json.dumps({
                'world_size': dist.get_world_size(), 'epoch_index': self.epoch_index,
                'sample_offset': self.sample_offset,
                'data_signature': self.data_signature,
                'topology': self.cfg.backend.parallelism_config.model_dump()}) + '\n')
            write_metadata(path / 'checkpoint_complete.json', CheckpointMetadata(
                config_hashes=self.run.config_hashes, global_step=self.state.global_step,
                device_num=self.topology.data_size))
            checkpoints = []
            for candidate in path.parent.glob('checkpoint-*'):
                marker = candidate / 'checkpoint_complete.json'
                if marker.is_file():
                    metadata = CheckpointMetadata.model_validate_json(marker.read_text())
                    if checkpoint_complete(candidate, metadata, self.config):
                        checkpoints.append(candidate)
            checkpoints.sort(key=lambda p: int(p.name.split('-')[-1]))
            for old in checkpoints[:-self.cfg.save_total_limit]:
                shutil.rmtree(old)
        dist.barrier()

    def restore(self, path):
        progress = json.loads((path / 'parallel_progress.json').read_text())
        if progress['world_size'] != dist.get_world_size() or progress['topology'] != self.cfg.backend.parallelism_config.model_dump():
            raise ValueError('Checkpoint TP/CP topology differs from this training run')
        if progress['data_signature'] != self.data_signature:
            raise ValueError('Training data or target masks changed since the checkpoint')
        self.model.load_adapter(path)
        self.optimizer.load_state_dict(torch.load(path / f'optimizer_rank_{self.rank}.pt', map_location=self.device, weights_only=True))
        self.scheduler.load_state_dict(torch.load(path / 'scheduler.pt', map_location='cpu', weights_only=True))
        self.state = TrainerState.load_from_json(path / 'trainer_state.json')
        self.state.is_world_process_zero = self.rank == 0
        self.epoch_index, self.sample_offset = progress['epoch_index'], progress['sample_offset']
        rng = torch.load(path / f'rng_state_{self.rank}.pth', map_location='cpu', weights_only=False)
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['cpu'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state(rng['cuda'], self.device)

    def train(self):
        cfg, backend = self.cfg, self.cfg.backend
        self.model.train()
        final_metrics = {}
        if backend.eval_on_start and self.state.global_step == 0:
            final_metrics.update(self.evaluate())
        while self.state.global_step < self.total_steps:
            order = epoch_indices(len(self.data.train), backend.data_seed, self.epoch_index,
                                  backend.train_sampling_strategy)
            start = self.sample_offset
            indices = order[start:start + cfg.gradient_accumulation_steps]
            denominator = sum(self.data.target_counts[self.data.train[i].id] for i in indices)
            if not indices or denominator <= 0:
                raise ValueError('Training accumulation window has no supervised target tokens')
            self.optimizer.zero_grad(set_to_none=True)
            local_loss = torch.zeros((), dtype=torch.float64, device=self.device)
            for i, inputs in zip(indices, self.loader(self.data.train, indices, training=True), strict=True):
                batch = self.batch(inputs)
                if int((batch['labels'][..., 1:] != -100).sum()) != self.data.target_counts[self.data.train[i].id]:
                    raise ValueError('Encoded labels changed since dataset preparation')
                with self.autocast():
                    hidden, labels = self.model(batch)
                    loss, _, count, _ = self.model.loss(hidden, labels)
                    weighted_loss = loss * (count / denominator)
                local_loss += weighted_loss.detach().double()
                weighted_loss.backward()
                del batch, hidden, labels, loss, weighted_loss, inputs
            self.model.synchronize_gradients()
            norm = self.model.clip_grad_norm(backend.max_grad_norm)
            self.optimizer.step()
            if any(state['exp_avg'].dtype != torch.float32 or state['exp_avg_sq'].dtype != torch.float32
                   for state in self.optimizer.state.values()):
                raise ValueError('Model-parallel AdamW states must remain FP32')
            self.scheduler.step()
            self.state.global_step += 1
            self.sample_offset += len(indices)
            end_epoch = self.sample_offset == len(order)
            self.state.epoch = self.epoch_index + self.sample_offset / len(order)
            if end_epoch:
                self.epoch_index += 1
                self.sample_offset = 0
            dist.all_reduce(local_loss, group=self.topology.context_group)
            if not torch.isfinite(local_loss):
                raise FloatingPointError('Non-finite model-parallel loss')
            final_metrics['train_loss'] = float(local_loss)
            should_log = ((backend.logging_strategy == 'steps' and self.state.global_step % cfg.logging_steps == 0)
                          or (backend.logging_strategy == 'epoch' and end_epoch)
                          or (backend.logging_first_step and self.state.global_step == 1))
            if should_log:
                self.log({'loss': float(local_loss), 'grad_norm': float(norm),
                          'learning_rate': self.scheduler.get_last_lr()[0]})
            should_eval = ((backend.eval_strategy == 'steps' and self.state.global_step % cfg.eval_steps == 0)
                           or (backend.eval_strategy == 'epoch' and end_epoch))
            delay_position = self.state.global_step if backend.eval_strategy == 'steps' else self.state.epoch
            if backend.do_eval and should_eval and delay_position >= backend.eval_delay:
                final_metrics.update(self.evaluate())
            if ((backend.save_strategy == 'steps' and self.state.global_step % cfg.save_steps == 0)
                    or (backend.save_strategy == 'epoch' and end_epoch)
                    or self.state.global_step == self.total_steps):
                self.checkpoint()
            if backend.torch_empty_cache_steps and self.state.global_step % backend.torch_empty_cache_steps == 0:
                gc.collect()
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
        if backend.do_eval:
            final_metrics.update(self.evaluate())
        final = self.config.experiment.output_dir / 'final'
        self.model.save_adapter(final)
        if self.rank == 0:
            self.processor.save_pretrained(final)
            self.state.save_to_json(final.parent / 'trainer_state.json')
            (final.parent / 'metrics.json').write_text(json.dumps(final_metrics, indent=2) + '\n')
            self.run.save(completed=True)
        dist.barrier()
        return final_metrics
