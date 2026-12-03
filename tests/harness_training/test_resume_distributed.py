"""Restart the training CLI after interruption, including a changed worker count."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import torch

from conftest import write_trajectory
from harness_training.config import load_config, save_config
from harness_training.trainers.checkpoint import TrainingRun
from test_resume import configure_small_training


def interrupt_after_checkpoint(command, root, output, log_path, environment):
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=root, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            marker = output / "checkpoints/checkpoint-1/checkpoint_complete.json"
            deadline = time.monotonic() + 180
            while not marker.is_file() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert marker.is_file(), log_path.read_text()[-16000:]
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_cli_resumes_with_equivalent_global_batch(config, tiny_qwen_path, tmp_path, strategy):
    if strategy == "fsdp" and torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA GPUs")
    root = Path(__file__).resolve().parents[2]
    configure_small_training(config, tiny_qwen_path)
    config.method.max_steps = 4
    config.distributed.strategy = strategy
    if strategy == "fsdp":
        preset = load_config(root / "configs/exp/3DCodeVerse/sft-blender_geo_only-r1-9b.yaml")
        config.method.backend.fsdp = True
        config.method.backend.fsdp_config = preset.method.backend.fsdp_config
        config.model.dtype = "bfloat16"
        config.method.backend.bf16 = True
        config.method.use_cpu = False
    else:
        config.method.gradient_accumulation_steps = 3
        # Twelve examples divide evenly into six examples per optimizer update.
        for index in range(3, 5):
            write_trajectory(config.data.runs_root, instance=f"Object{index}Factory")
    path = tmp_path / "training.yaml"
    save_config(config, path)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               "--nproc-per-node=2", "-m", "harness_training.cli.training", "train", "--config", str(path)]
    environment = {**os.environ, "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
    if strategy == "ddp":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    interrupt_after_checkpoint(command, root, config.experiment.output_dir,
                               tmp_path / "interrupted.log", environment)
    prior = TrainingRun.inspect(config, device_num=2)
    assert prior.resume_from is not None
    before = json.loads((prior.resume_from / "trainer_state.json").read_text())["global_step"]
    assert before < 4
    if strategy == "ddp":
        command[5] = "--nproc-per-node=3"
        config.method.gradient_accumulation_steps = 2
        devices = 3
    else:
        config.method.batch_size = 2
        config.method.gradient_accumulation_steps = 1
        devices = 2
    assert config.config_hashes(device_num=devices) == prior.config_hashes
    save_config(config, path)
    with (tmp_path / "resumed.log").open("w") as log:
        result = subprocess.run(command, cwd=root, env=environment, stdout=log,
                                stderr=subprocess.STDOUT, timeout=180)
    assert result.returncode == 0, (tmp_path / "resumed.log").read_text()[-16000:]
    output = config.experiment.output_dir
    checkpoint = output / "checkpoints/checkpoint-4"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert state["global_step"] == 4
    assert json.loads((output / "run_state.json").read_text())["completed"]
    if strategy == "ddp":
        optimizer = torch.load(checkpoint / "optimizer.pt", weights_only=True)
        assert all(int(value["step"]) == 4 for value in optimizer["state"].values())
    else:
        from torch.distributed.checkpoint.filesystem import FileSystemReader
        from torch.distributed.checkpoint.metadata import TensorStorageMetadata
        from torch.distributed.checkpoint.state_dict_loader import load

        source = checkpoint / "optimizer_0"
        metadata = FileSystemReader(source).read_metadata()
        steps = {name: torch.empty(value.size, dtype=value.properties.dtype)
                 for name, value in metadata.state_dict_metadata.items()
                 if name.endswith(".step") and isinstance(value, TensorStorageMetadata)}
        assert steps
        load(steps, checkpoint_id=source, no_dist=True)
        assert all(int(value) == 4 for value in steps.values())
    scheduler = torch.load(checkpoint / "scheduler.pt", weights_only=True)
    assert scheduler["last_epoch"] == 4
