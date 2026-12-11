from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

from harness_training.types import ChatMessage, Processor, TensorInputs, ToolSchema
from harness_training.config import TemplateConfig
from harness_training.data.base import TrainingExample
from harness_training.data.contract import AdditionalTools, CustomToolCall, ImageBlock, TextFormat, GrammarFormat
from .base import BaseTemplate, GenerationPrompt, RenderedExample, SampleTooLong, TemplateError

if TYPE_CHECKING:
    from PIL.Image import Image


class QwenTemplate(BaseTemplate):
    def __init__(self, config: TemplateConfig, processor: Processor):
        self.config, self.processor = config, processor

    def _messages(self, example: TrainingExample) -> tuple[list[ChatMessage], list[Path], list[ToolSchema] | None]:
        messages: list[ChatMessage] = []
        images: list[Path] = []
        tools: list[ToolSchema] = []
        instructions: list[str] = []
        for index in example.indices:
            item = example.record.row.messages[index]
            if isinstance(item, AdditionalTools):
                for tool in item.tool_context():
                    definition = tool.definition.model_dump(exclude_unset=True, exclude={"type", "format"})
                    if tool.type == "custom":
                        parameter = self.config.custom_tools.get(tool.definition.name)
                        if not parameter:
                            raise TemplateError(f"No custom tool mapping for {tool.definition.name}")
                        definition["parameters"] = {"type": "object", "properties": {
                            parameter: {"type": "string"}}, "required": [parameter], "additionalProperties": False}
                        definition["description"] += "\nOriginal input format: " + json.dumps(
                            cast(TextFormat | GrammarFormat, tool.definition.format).model_dump(), ensure_ascii=False)
                    if tool.namespace:
                        definition["description"] += f"\nNamespace: {tool.namespace}\n{tool.namespace_description or ''}"
                    tools.append(cast(ToolSchema, {"type": "function", "function": definition}))
                continue
            content = item.content
            if isinstance(content, list):
                content = [({"type": "image"} if isinstance(block, ImageBlock)
                            else block.model_dump()) for block in content]
            images.extend(example.record.images_by_message[index])
            if item.role in {"system", "developer"}:
                instructions.append(content if isinstance(content, str) else
                                    "".join(block["text"] for block in content or []))
                continue
            message = cast(ChatMessage, {"role": item.role, "content": content or ""})
            if item.tool_call_id:
                message["tool_call_id"] = item.tool_call_id
            if item.tool_calls:
                calls = []
                for call in item.tool_calls:
                    if isinstance(call, CustomToolCall):
                        parameter = self.config.custom_tools.get(call.custom.name)
                        if not parameter:
                            raise TemplateError(f"No custom tool mapping for {call.custom.name}")
                        name, arguments = call.custom.name, {parameter: call.custom.input}
                    else:
                        name, arguments = call.function.name, json.loads(call.function.arguments)
                    calls.append({"id": call.id, "type": "function", "function": {
                        "name": name, "arguments": arguments}})
                message["tool_calls"] = calls
            messages.append(message)
        if instructions:
            messages.insert(0, {"role": "system", "content": "\n\n".join(instructions)})
        if not messages or messages[-1]["role"] != "assistant" or example.indices[-1] != example.target_index:
            raise TemplateError("The selected target must be the final assistant message")
        return messages, images, tools or None

    def render(self, example: TrainingExample) -> RenderedExample:
        messages, images, tools = self._messages(example)
        prompt = self.processor.apply_chat_template(
            messages[:-1], tokenize=self.config.tokenize, enable_thinking=self.config.enable_thinking,
            add_generation_prompt=self.config.prompt_add_generation_prompt, tools=tools)
        text = self.processor.apply_chat_template(
            messages, tokenize=self.config.tokenize, enable_thinking=self.config.enable_thinking,
            add_generation_prompt=self.config.target_add_generation_prompt, tools=tools)
        if not text.startswith(prompt):
            raise TemplateError("Chat template changes the prompt when the target is appended")
        return RenderedExample(prompt, text, tuple(images))

    def _images(self, paths: tuple[Path, ...]) -> list[Image]:
        from PIL import Image

        decoded = []
        for path in paths:
            with Image.open(path) as image:
                decoded.append(image.convert(self.config.image_mode))
        return decoded

    def _process(self, text: str, images: tuple[Path, ...]) -> TensorInputs:
        decoded = self._images(images)
        # Pass every encoding setting explicitly, including tool screenshots.
        return dict(self.processor(
            text=[text], images=decoded or None, return_tensors=self.config.return_tensors,
            add_special_tokens=self.config.add_special_tokens, padding=self.config.padding,
            truncation=self.config.truncation))

    def encode_prompt(self, example: TrainingExample) -> TensorInputs:
        rendered = self.render(example)
        # The prompt holds every image: images never follow the target reply.
        return self._process(rendered.prompt, rendered.images)

    def generation_prompt(self, example: TrainingExample) -> GenerationPrompt:
        rendered = self.render(example)
        # The same pixel bounds QwenModel sets on the training Processor.
        size = {"shortest_edge": self.config.min_image_pixels, "longest_edge": self.config.max_image_pixels}
        return GenerationPrompt(rendered.prompt, self._images(rendered.images), {"size": size})

    def encode(self, example: TrainingExample) -> TensorInputs:
        import torch

        rendered = self.render(example)
        full = self._process(rendered.text, rendered.images)
        ids = full["input_ids"]
        if ids.shape[1] > self.config.max_length:
            raise SampleTooLong(f"{example.id}: {ids.shape[1]} tokens exceeds {self.config.max_length}")
        labels = torch.full_like(ids, self.config.label_ignore_index)
        for target in example.target_indices:
            view = example.for_target(target)
            reply = rendered if target == example.target_index else self.render(view)
            start = self._prefix_length(reply.prompt, rendered.text, full, len(rendered.images))
            end = self._prefix_length(reply.text, rendered.text, full, len(rendered.images))
            if start >= end:
                raise TemplateError("The selected assistant reply has no target tokens")
            labels[:, start:end] = ids[:, start:end]
        labels[full["attention_mask"] == self.config.attention_padding_value] = self.config.label_ignore_index
        full["labels"] = labels
        return full

    def _prefix_length(self, text: str, complete_text: str, full: TensorInputs, image_count: int) -> int:
        import torch

        if not complete_text.startswith(text):
            raise TemplateError("Chat template changes earlier messages when later replies are appended")
        parts = text.split(self.processor.image_token)
        if len(parts) - 1 > image_count:
            raise TemplateError("Prefix image placeholders do not match images")
        expanded = parts[0] + "".join(
            self.processor.replace_image_token(full, image_idx=index) + suffix
            for index, suffix in enumerate(parts[1:]))
        prefix = self.processor.tokenizer(
            [expanded], return_tensors=self.config.return_tensors,
            add_special_tokens=self.config.add_special_tokens, padding=self.config.padding,
            truncation=self.config.truncation)["input_ids"]
        length = prefix.shape[1]
        if not torch.equal(full["input_ids"][:, :length], prefix):
            raise TemplateError("Prompt token IDs are not an exact prefix; cannot safely assign training labels")
        return length
