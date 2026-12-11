"""Automatic continuation restores training state; initialization only restores weights."""

import json
from pathlib import Path
from typing import cast

import pytest
import torch
from transformers import TrainerCallback, set_seed

from conftest import write_trajectory
from harness_training.trainers.checkpoint_helper import TrainingRun
from harness_training.trainers.sft_trainer import DataLoaderSFTTrainer, SFTTrainer


@pytest.mark.parametrize("devices,batch,accumulation", [(1, 4, 2), (2, 2, 2), (4, 1, 2), (8, 1, 1)])
def test_config_hash_uses_global_batch_size(config, devices, batch, accumulation):
    expected = config.config_hashes(device_num=1)
    config.method.batch_size = batch
    config.method.gradient_accumulation_steps = accumulation
    assert config.config_hashes(device_num=devices) == expected
    config.method.learning_rate *= 2
    changed = config.config_hashes(device_num=devices)
    assert changed["method"] != expected["method"]
    assert changed["model"] == expected["model"]
    assert changed["config"] != expected["config"]


def test_hash_rejects_invalid_device_count(config):
    with pytest.raises(ValueError, match="positive"):
        config.config_hashes(device_num=0)


@pytest.mark.parametrize("section", ["data", "model", "template", "method"])
def test_changed_config_rejected_before_loading_processor(config, section):
    TrainingRun.inspect(config, device_num=1).save(completed=False)
    if section == "data":
        config.data.accepted_statuses = ["ERROR"]
    elif section == "model":
        config.model.lora.alpha += 1
    elif section == "template":
        config.template.max_length += 1
    else:
        config.method.gradient_accumulation_steps += 1
    trainer = SFTTrainer(config)
    with pytest.raises(ValueError, match=f"hash changed in {section}"):
        trainer.run()
    assert trainer.model._processor is None
    assert trainer.model.model is None


def configure_small_training(config, tiny_qwen_path):
    config.model.path = tiny_qwen_path
    config.model.lora.rank = 2
    config.model.lora.alpha = 4
    config.model.lora.dropout = 0
    config.model.lora.target_modules = ["q_proj", "v_proj"]
    config.method.use_cpu = True
    config.method.max_steps = 3
    config.method.batch_size = 1
    config.method.gradient_accumulation_steps = 2
    config.method.gradient_checkpointing = False
    config.method.save_steps = 1
    config.method.save_total_limit = 4
    config.method.warmup_ratio = 0
    config.method.backend.eval_strategy = "no"
    config.method.backend.do_eval = False
    config.method.backend.disable_tqdm = True
    for index in range(3):
        path = write_trajectory(config.data.runs_root, instance=f"Object{index}Factory")
        row = json.loads(path.read_text())
        row["messages"][2]["content"] = f"print('object {index}')"
        row["messages"][4]["content"] = f"print('fixed object {index}')"
        path.write_text(json.dumps(row) + "\n")


class InterruptAfterSave(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        raise RuntimeError("simulated interruption after checkpoint save")


def interrupt_training(config):
    trainer = SFTTrainer(config)
    run = TrainingRun.inspect(config, device_num=1)
    data = trainer._prepare_run()
    run.save(completed=False)
    set_seed(config.experiment.seed)
    options = config.method.trainer.model_dump()
    options["callbacks"] = [InterruptAfterSave()]
    backend = DataLoaderSFTTrainer(
        model=trainer.model.load(), args=trainer.build_arguments(config.experiment.output_dir),
        processing_class=trainer.model.processor, data=data, template=trainer.template,
        autocast_adapter_dtype=config.model.adapter.autocast_adapter_dtype,
        pad_token_id=cast(int, trainer.model.processor.tokenizer.pad_token_id),
        config_hashes=run.config_hashes, **options,
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        backend.train()


@pytest.mark.parametrize("regroup", [False, True])
def test_resume_restores_optimizer_scheduler_and_data_position(config, tiny_qwen_path, tmp_path, regroup):
    from safetensors.torch import load_file

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        configure_small_training(config, tiny_qwen_path)
        baseline = config.model_copy(deep=True)
        baseline.experiment.output_dir = tmp_path / "baseline"
        if not regroup:
            SFTTrainer(baseline).run()
        interrupt_training(config)
        output = config.experiment.output_dir
        checkpoint = output / "checkpoints/checkpoint-1"
        assert TrainingRun.inspect(config, device_num=1).resume_from == checkpoint
        original = {p.name: p.read_bytes() for p in checkpoint.iterdir() if p.is_file()}
        if regroup:
            config.method.batch_size = 2
            config.method.gradient_accumulation_steps = 1
        trainer = SFTTrainer(config)
        trainer.run()
        assert trainer.backend.state.global_step == 3
        assert trainer.backend.state.train_batch_size == config.method.batch_size
        assert trainer.backend.state.epoch == pytest.approx(0.75)
        assert next(iter(trainer.backend.get_train_dataloader()))["input_ids"].shape[0] == config.method.batch_size
        optimizer = torch.load(output / "checkpoints/checkpoint-3/optimizer.pt", weights_only=True)
        assert all(int(value["step"]) == 3 for value in optimizer["state"].values())
        scheduler = torch.load(output / "checkpoints/checkpoint-3/scheduler.pt", weights_only=True)
        assert scheduler["last_epoch"] == 3
        actual = load_file(output / "final/adapter_model.safetensors")
        if not regroup:
            expected = load_file(baseline.experiment.output_dir / "final/adapter_model.safetensors")
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], rtol=2e-4, atol=2e-6)
        else:
            # A different microbatch shape can change floating-point arithmetic.
            # Check continuation and the new batch size, rather than bitwise equality.
            initial = load_file(checkpoint / "adapter_model.safetensors")
            assert all(torch.isfinite(tensor).all() for tensor in actual.values())
            assert any(not torch.equal(actual[name], tensor) for name, tensor in initial.items())
        assert {p.name: p.read_bytes() for p in checkpoint.iterdir() if p.is_file()} == original
        repeated = SFTTrainer(config)
        assert repeated.run() == json.loads((output / "metrics.json").read_text())
        assert repeated.backend is None
        assert repeated.model._processor is None
    finally:
        torch.set_num_threads(threads)


def test_incomplete_latest_checkpoint_falls_back(config, tiny_qwen_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        configure_small_training(config, tiny_qwen_path)
        config.model.adapter.adapter_name = "custom"
        interrupt_training(config)
        output = config.experiment.output_dir
        broken = output / "checkpoints/checkpoint-20"
        broken.mkdir()
        complete = output / "checkpoints/checkpoint-1"
        marker = json.loads((complete / "checkpoint_complete.json").read_text())
        marker["global_step"] = 20
        (broken / "checkpoint_complete.json").write_text(json.dumps(marker))
        (broken / "trainer_state.json").write_text('{"global_step":20}')
        assert TrainingRun.inspect(config, device_num=1).resume_from == complete
        (broken / "checkpoint_complete.json").write_text('{')
        assert TrainingRun.inspect(config, device_num=1).resume_from == complete
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("field,value", [("save_only_model", True), ("ignore_data_skip", True),
                                         ("auto_find_batch_size", True), ("save_strategy", "no")])
def test_resume_requires_restorable_backend_settings(config, field, value):
    from harness_training.config import TrainingConfig

    payload = config.model_dump()
    payload["method"]["backend"][field] = value
    with pytest.raises(ValueError, match="Automatic resume"):
        TrainingConfig.model_validate(payload)
