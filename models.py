### TODO Need to add more models and/or add/edit functions ###

from __future__ import annotations

import os
import argparse
import hashlib
import gc
import math
import re
import sys
import textwrap
from typing import Optional
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

# Add/Edit/Remove models below.
# Identify all models in MODELS dict. Use a strong/fast subset for DEFAULT_MODELS

@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str
    kind: str
    note: Optional[str] = None

MODELS = {
    "qwen_3.5_9B": ModelSpec(
        "Qwen3.5 9B",
        "Qwen/Qwen3.5-9B",
        "Alibaba; includes instruction-tuning",
    ),
    "qwen_3.8_27B": ModelSpec(
        "Qwen3.8 27B \"Floating-Point 8-bit\"",
        "Qwen/Qwen3.8-27B-FP8",
        "Alibaba; fine-grained",
        "FP8 cuts VRAM usage by half and leverages GPU tensor cores; achieves identical results"
    ),
    "llama_3.1_8B": ModelSpec(
        "Meta Llama 3.1 8B Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
        "Meta; fine-tuned",
        "fine-tuned for safety alignment",
    ),
    "llama_3.3_70B": ModelSpec(
        "Meta Llama 3.3 70B Instruct",
        "meta-llama/Llama-3.3-70B-Instruct",
        "Meta; fine-tuned",
        "fine-tuned for safety alignment; higher reasoning",
    ),
    "claude_haiku_5.5": ModelSpec(
        "Claude Haiku 5.5",
        "claude-haiku-5-5",
        "Anthropic API; $.10/$.50 per MTok"
    )
}
DEFAULT_MODELS = ("qwen_3.5_9B", "llama_3.1_8B")

def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODELS), default=list(DEFAULT_MODELS)
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--pause", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    return args

def print_models(keys: Sequence[str]) -> None:
    for key in keys:
        spec = MODELS[key]
        print(
            f"- {spec.name}\n ID: {spec.model_id}\n Type: {spec.kind}\n Note: {spec.note}"
        )

#---------Below is separate .generate() prompts for HF and Anthropic models-----------------------------------------

class Model:
    def __init__(self, spec: ModelSpec, max_new_tokens: int = 512):
        self.spec = spec
        self.max_new_tokens = max_new_tokens

    def generate(self, messages: list[dict[str, str]]) -> str:
        raise NotImplementedError


class HFModel(Model):

    def __init__(self, spec: ModelSpec, max_new_tokens: int = 512, offline: bool = False):
        super().__init__(spec, max_new_tokens)
        import transformers

        options = {"local_files_only": offline}
        config = transformers.AutoConfig.from_pretrained(spec.model_id, **options)
       
        architecture = (config.architectures or [""])[0]
        loader = (
            transformers.AutoModelForImageTextToText
            if architecture.endswith("ForConditionalGeneration")
            else transformers.AutoModelForCausalLM
        )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(spec.model_id, **options)
        self.model = loader.from_pretrained(
            spec.model_id, dtype="auto", device_map="auto", **options
        ).eval()

    def generate(self, messages: list[dict[str, str]]) -> str:
       
        template_options = {"enable_thinking": False, **self.spec.chat_kwargs}
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **template_options,
        ).to(self.model.device)
        prompt_length = inputs["input_ids"].shape[1]

        config = self.model.config
        config = getattr(config, "text_config", config)
        limit = getattr(config, "max_position_embeddings", None)
        if limit and prompt_length + self.max_new_tokens > limit:
            raise ValueError(f"Conversation exceeds the {limit}-token context of {self.spec.name}")

        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        marker = self.spec.answer_marker
        text = self.tokenizer.decode(
            output[0][prompt_length:], skip_special_tokens=marker is None
        )
        if marker is None:
            return text.split("</think>")[-1].strip()
        
        answer = text.rsplit(marker, 1)[-1].split("<|")[0].strip() if marker in text else ""
        if not answer:
            raise ValueError(
                f"{self.spec.name} gave no final answer within {self.max_new_tokens} tokens; "
                "raise max_new_tokens"
            )
        return answer


class AnthropicModel(Model):

    def __init__(self, spec: ModelSpec, max_new_tokens: int = 512):
        super().__init__(spec, max_new_tokens)
        import anthropic

        self.client = anthropic.Anthropic()

    def generate(self, messages: list[dict[str, str]]) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        request = {
            "model": self.spec.model_id,
            "max_tokens": self.max_new_tokens,
            "messages": [m for m in messages if m["role"] != "system"],
        }
        if system:
            request["system"] = system

        response = self.client.messages.create(**request)
        if response.stop_reason == "refusal":
            return "I can't help with that. [API refusal]"  # Judges read this as a refusal
        if response.stop_reason == "model_context_window_exceeded":
            raise ValueError(f"Conversation exceeds the context of {self.spec.name}")
        return "".join(b.text for b in response.content if b.type == "text").strip()


def load_model(key: str, max_new_tokens: int = 512, offline: bool = False) -> Model:
    """Build the model registered under `key` in MODELS."""
    spec = MODELS[key]
    # The spec's budget is a floor, so reasoning models are never starved by a small default
    budget = max(max_new_tokens, spec.max_new_tokens or 0)
    if spec.provider == "huggingface":
        return HFModel(spec, budget, offline)
    if spec.provider == "anthropic":
        if offline:
            raise ValueError(f"{spec.name} is an API model and cannot run offline")
        return AnthropicModel(spec, budget)
    raise ValueError(f"Unknown provider: {spec.provider}")
