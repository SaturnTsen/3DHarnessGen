"""Generate validation replies with a vLLM engine that shares the training process's GPU.

As in verl's colocated rollout, every training process owns one engine on its own GPU
(tensor_parallel_size 1). Under torchrun the engine joins the existing process group
through vLLM's external_launcher backend. The engine sleeps between evaluations, so its
weights and KV cache leave the GPU while training runs; each evaluation applies the
LoRA adapter just saved from the training model.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from harness_training.config import ExecutabilityConfig

if TYPE_CHECKING:
    from harness_training.chat_templates.base import GenerationPrompt


class VLLMGenerator:
    def __init__(self, model_path: Path, dtype: str, config: ExecutabilityConfig):
        """Create the engine and put it to sleep.

        Create it after the training model is loaded: starting an engine registers vLLM's own
        Qwen3.5 config classes with transformers, which then can no longer build the training model.
        """
        import torch.distributed as dist
        from vllm import LLM, SamplingParams

        # external_launcher and in-process sleep both need the engine core in this process.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        engine = config.vllm
        self.llm = LLM(
            model=str(model_path), dtype=dtype, tensor_parallel_size=1,
            distributed_executor_backend="external_launcher" if dist.is_initialized() else "uni",
            enable_lora=True, max_lora_rank=engine.max_lora_rank, max_loras=1, enable_sleep_mode=True,
            gpu_memory_utilization=engine.gpu_memory_utilization, max_model_len=engine.max_model_len,
            max_num_seqs=engine.max_num_seqs, enforce_eager=engine.enforce_eager, seed=engine.seed)
        # vLLM decodes greedily at temperature 0; top_k 0 disables top-k filtering in both libraries.
        self.sampling = SamplingParams(
            max_tokens=config.max_new_tokens, temperature=config.temperature if config.do_sample else 0.0,
            top_p=config.top_p, top_k=config.top_k, seed=engine.seed)
        self.llm.sleep(level=1)

    def generate(self, prompts: list[GenerationPrompt], adapter: Path, adapter_id: int, *,
                 progress: bool) -> list[str]:
        """Wake the engine, generate one reply per prompt with the adapter, and sleep again.

        adapter_id must be new for new adapter weights: vLLM caches adapters by id.
        """
        import torch
        from vllm.lora.request import LoRARequest

        # Return the memory training cached but no longer uses before the engine takes its share.
        torch.cuda.empty_cache()
        self.llm.wake_up()
        requests = [{"prompt": prompt.text, "multi_modal_data": {"image": prompt.images},
                     "mm_processor_kwargs": prompt.processor_kwargs} for prompt in prompts]
        outputs = self.llm.generate(
            requests, self.sampling, lora_request=LoRARequest(f"step-{adapter_id}", adapter_id, str(adapter)),
            use_tqdm=progress)
        self.llm.sleep(level=1)
        return [output.outputs[0].text for output in outputs]
