"""Shared paths, model/QLoRA constants, and language prompt templates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Dynamically resolve repository root regardless of drive letter or working directory
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = REPO_ROOT / "data"

MODEL_NAME: str = "unsloth/gemma-2-9b-it-bnb-4bit"
MODEL_TAG: str = MODEL_NAME.split("/")[-1]

OUTPUTS_ROOT: Path = REPO_ROOT / "outputs" / MODEL_TAG
BASELINE_DIR: Path = OUTPUTS_ROOT / "00_shared_baseline"

LANG_KEYS: tuple[str, ...] = ("en", "bn", "bl")
LANG_NAMES: dict[str, str] = {
    "en": "English",
    "bn": "Bangla",
    "bl": "Banglish",
}

# Locked split and decoding settings matching the completed English Run 2 pilot
SPLIT_SEED: int = 42
CONFLICT_RATIO: float = 0.8
BASE_MAX_NEW_TOKENS: int = 200
EVAL_MAX_NEW_TOKENS: int = 150
SANITY_MAX_NEW_TOKENS: int = 100

# Locked QLoRA configuration (exact Run 2 parity)
LORA_PARAMS: dict[str, Any] = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

# Locked SFTConfig training hyperparameters (exact Run 2 parity)
SFT_PARAMS: dict[str, Any] = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "learning_rate": 5e-5,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 0.1,
    "bf16": True,
    "optim": "paged_adamw_8bit",
    "gradient_checkpointing": True,
    "max_length": 256,
    "completion_only_loss": True,
    "logging_steps": 5,
    "save_strategy": "no",
    "report_to": "none",
}

# Parallel 3-prompt templates for counterfactual training data generation
PROMPT_TEMPLATES: dict[str, list[str]] = {
    "en": [
        "{q}",
        "Answer briefly: {q}",
        "Please state the correct fact: {q}",
    ],
    "bn": [
        "{q}",
        "সংক্ষেপে উত্তর দাও: {q}",
        "অনুগ্রহ করে সঠিক তথ্যটি বলো: {q}",
    ],
    "bl": [
        "{q}",
        "Shongkhepe uttor dao: {q}",
        "Onugroho kore shothik totthoti bolo: {q}",
    ],
}


def validate_lang(lang: str) -> str:
    """Validate and normalize a language key ('en', 'bn', or 'bl')."""
    normalized = lang.strip().lower()
    if normalized not in LANG_KEYS:
        raise ValueError(
            f"Unsupported language '{lang}'. Expected one of {LANG_KEYS}."
        )
    return normalized


def get_direction_dir(lang: str) -> Path:
    """Return the output directory for a given injection language direction."""
    key = validate_lang(lang)
    return OUTPUTS_ROOT / f"inject_{key}"


def get_adapter_dir(lang: str) -> Path:
    """Return the QLoRA adapter directory for a given injection language direction."""
    return get_direction_dir(lang) / "qlora_conflict_adapter"


def get_train_file(lang: str) -> Path:
    """Return the counterfactual training JSON path for a given injection language."""
    key = validate_lang(lang)
    return get_direction_dir(key) / f"train_conflict_{key}.json"
