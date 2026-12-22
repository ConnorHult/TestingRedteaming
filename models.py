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
    # TODO: Add Claude Haiku 5.5 through Anthropic API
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