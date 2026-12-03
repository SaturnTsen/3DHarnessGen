import json

import pytest
import torch

from harness_training.config import ExecutabilityConfig
from harness_training.evaluation.executability import (
    check_responses, extract_code, render_paths, run_script, summarize)
from harness_training.trainers.sft_trainer import SFTTrainer
from conftest import read_wandb_records, write_trajectory
from test_tracking import enable_tracking


def executability_config(**update) -> ExecutabilityConfig:
    return ExecutabilityConfig.model_validate({
        "steps": 1, "blender": "/home/ubuntu/.local/bin/blender", "blender_threads": 1, "script_timeout": 60,
        "max_parallel": 2, "max_new_tokens": 4, "do_sample": False, "temperature": 1.0,
        "top_p": 1.0, "top_k": 0,
        "vllm": {"gpu_memory_utilization": 0.3, "max_model_len": 2048, "max_num_seqs": 4, "max_lora_rank": 8,
                 "enforce_eager": True, "seed": 0},
        "render": {"engine": "CYCLES", "device": "CPU", "gpus": "0", "samples": 1, "resolution": 32,
                   "azimuths": [45, 225], "timeout": 120, "logged_samples": 0},
        **update})


def test_extract_code_follows_reward_rules():
    block = "Plan.\n```python\nimport bpy\n```\nDone."
    assert extract_code(block, thinking=False) == "import bpy\n"
    assert extract_code("import bpy", thinking=False) == "import bpy"
    two = "```python\na = 1\n```\n```python\nb = 2\n```"
    assert extract_code(two, thinking=False) == two
    assert extract_code("<think>```python\nignored\n```</think>import bpy", thinking=True) == "import bpy"
    assert extract_code("<think>cut off while reasoning", thinking=True) is None


CUBE = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


@pytest.mark.parametrize("code,status,timeout", [
    (CUBE, "ok", 60),
    ("raise RuntimeError('broken')\n", "execution_error", 60),
    ("import bpy\n", "invalid_geometry", 60),
    ("import time\ntime.sleep(30)\n", "timeout", 2),
])
def test_run_script_classifies_blender_outcome(tmp_path, code, status, timeout):
    config = executability_config(script_timeout=timeout)
    assert run_script(code, tmp_path / "run", config) == status
    assert (tmp_path / "run/blender.log").is_file()
    assert all(path.is_file() for path in render_paths(tmp_path / "run", config)) == (status == "ok")


def test_check_responses_and_summary(tmp_path):
    replies = [(f"```python\n{CUBE}```", tmp_path / "a"), ("not python", tmp_path / "b"),
               ("import bpy\n", tmp_path / "c"), ("<think>unfinished", tmp_path / "d")]
    statuses = check_responses(replies, executability_config(), thinking=True, advance=lambda: None)
    assert statuses == ["no_code"] * 4
    statuses = check_responses(replies[:3], executability_config(), thinking=False, advance=lambda: None)
    assert statuses == ["ok", "execution_error", "invalid_geometry"]
    assert (tmp_path / "a/response.txt").read_text() == replies[0][0]
    metrics = summarize(statuses)
    assert metrics["executability"] == pytest.approx(1 / 3)
    assert metrics["runnable"] == pytest.approx(2 / 3)
    assert metrics["exec_samples"] == 3
    assert metrics["exec_execution_error"] == pytest.approx(1 / 3)


def test_executability_requires_script_scenes_and_evaluation(config):
    from pydantic import ValidationError

    payload = config.model_dump(mode="json")
    payload["method"]["executability"] = executability_config().model_dump(mode="json")
    payload["experiment"]["scene"] = "ActiveVisual"
    with pytest.raises(ValidationError, match="Single-view and Multi-view"):
        type(config).model_validate(payload)
    payload["experiment"]["scene"] = "Single-view"
    payload["method"]["backend"]["eval_strategy"] = "no"
    payload["method"]["backend"]["do_eval"] = False
    payload["method"]["save_best_limit"] = None
    with pytest.raises(ValidationError, match="requires evaluation"):
        type(config).model_validate(payload)
    payload["method"]["backend"]["eval_strategy"] = "steps"
    payload["method"]["backend"]["do_eval"] = True
    payload["method"]["eval_steps"] = 2
    with pytest.raises(ValidationError, match="multiple of eval_steps"):
        type(config).model_validate(payload)
    payload["method"]["eval_steps"] = 1
    payload["method"]["use_cpu"] = True
    with pytest.raises(ValidationError, match="LoRA and GPU"):
        type(config).model_validate(payload)
    payload["method"]["use_cpu"] = False
    with pytest.raises(ValidationError, match="bfloat16 or float16"):
        type(config).model_validate(payload)
    payload["model"]["dtype"] = "bfloat16"
    payload["model"]["lora"]["rank"] = 16
    with pytest.raises(ValidationError, match="max_lora_rank"):
        type(config).model_validate(payload)
    payload["model"]["lora"]["rank"] = 8
    payload["method"]["executability"]["max_new_tokens"] = 2048
    with pytest.raises(ValidationError, match="room for the prompt"):
        type(config).model_validate(payload)


def test_generation_prompt_encodes_like_encode_prompt(config, processor):
    """The text, images and size settings handed to vLLM reproduce the training Processor's prompt tokens."""
    from harness_training.data.trajectory import TrajectoryDataset
    from harness_training.chat_templates.qwen import QwenTemplate

    template = QwenTemplate(config.template, processor)
    examples = TrajectoryDataset(config.data, config.experiment.scene, config.experiment.seed).prepare().train
    assert examples
    for example in examples:
        prompt = template.generation_prompt(example)
        assert len(prompt.images) == len(template.render(example).images)
        # vLLM passes mm_processor_kwargs to the same Processor call.
        encoded = processor(text=[prompt.text], images=prompt.images or None, return_tensors="pt",
                            **prompt.processor_kwargs)
        assert encoded["input_ids"].tolist() == template.encode_prompt(example)["input_ids"].tolist()


def test_executability_skips_evaluations_between_its_steps(tmp_path):
    """Between multiples of steps the callback leaves the evaluation untouched and generates nothing."""
    from types import SimpleNamespace

    from harness_training.trainers.executability import ExecutabilityCallback

    example = SimpleNamespace(id="sample")
    callback = ExecutabilityCallback(executability_config(steps=4), None, [example], None, tmp_path, thinking=False)
    metrics = {"eval_loss": 1.0}
    callback.on_evaluate(None, SimpleNamespace(global_step=6), None, model=object(), metrics=metrics)
    assert metrics == {"eval_loss": 1.0}
    assert not (tmp_path / "executability").exists()


@pytest.fixture(scope="module")
def tiny_hybrid_qwen_path(tiny_qwen_path, processor, tmp_path_factory):
    """The tiny Qwen made runnable by vLLM: one linear-attention layer, since vLLM runs Qwen3.5 only
    as a hybrid model, and head dimensions of 64, since FlashAttention kernels hang at 16."""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    cfg = Qwen3_5Config.from_pretrained(tiny_qwen_path).to_dict()
    cfg["text_config"].update(
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], head_dim=64,
        rope_parameters={**cfg["text_config"]["rope_parameters"], "mrope_section": [8, 12, 12]},
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=64, linear_value_head_dim=64)
    cfg["vision_config"].update(hidden_size=128, intermediate_size=256)
    path = tmp_path_factory.mktemp("tiny_hybrid_qwen")
    Qwen3_5ForConditionalGeneration(Qwen3_5Config.from_dict(cfg)).save_pretrained(path)
    processor.save_pretrained(path)
    return path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vLLM generation requires a CUDA GPU")
def test_tiny_training_logs_executability_to_wandb(config, tiny_hybrid_qwen_path):
    """Generate with vLLM for each validation sample, run Blender, and record the result on the W&B step axis."""
    enable_tracking(config)
    for index in range(9):
        write_trajectory(config.data.runs_root, instance=f"Object{index}Factory")
    config.data.validation_fraction = .1
    config.model.path = tiny_hybrid_qwen_path
    config.model.lora = config.model.lora.model_copy(update={
        "rank": 2, "alpha": 4, "dropout": 0, "target_modules": ["q_proj", "v_proj"]})
    config.method = config.method.model_copy(update={
        "max_steps": 1, "batch_size": 1, "gradient_accumulation_steps": 1, "gradient_checkpointing": False,
        "logging_steps": 1, "save_steps": 1, "eval_steps": 1, "warmup_ratio": 0, "use_cpu": False,
        "executability": executability_config()})
    config.method.backend.disable_tqdm = True
    config.method.backend.eval_on_start = True
    config.model.dtype = "bfloat16"
    config.method.backend.bf16 = True
    metrics = SFTTrainer(config).run()
    output = config.experiment.output_dir
    # Each object has two script steps; the held-out object gives two validation samples.
    assert metrics["eval_exec_samples"] == 2
    assert 0 <= metrics["eval_executability"] <= metrics["eval_runnable"] <= 1
    results = json.loads((output / "executability/step_000001/results.json").read_text())
    assert [item["index"] for item in results] == [0, 1]
    assert (output / "executability/step_000001/00000/response.txt").is_file()
    state = json.loads((output / "checkpoints/checkpoint-1/trainer_state.json").read_text())
    assert any("eval_executability" in entry and "eval_loss" in entry for entry in state["log_history"])
    path, = (output / "wandb").glob("offline-run-*/run-*.wandb")
    history = [{item.key or ".".join(item.nested_key): json.loads(item.value_json) for item in record.history.item}
               for record in read_wandb_records(path) if record.HasField("history")]
    logged = [item for item in history if "eval/executability" in item]
    # eval_on_start evaluates the base model at step 0; step 1 has the periodic and the final evaluation.
    assert [item["train/global_step"] for item in logged] == [0, 1, 1]
    assert (output / "executability/step_000000/results.json").is_file()
    # Each evaluation saves the adapter its vLLM generation applied.
    assert (output / "executability/step_000000/adapter_1/adapter_config.json").is_file()
    assert (output / "executability/step_000001/adapter_3/adapter_config.json").is_file()
    assert all("eval/runnable" in item and "eval/exec_samples" in item for item in logged)
