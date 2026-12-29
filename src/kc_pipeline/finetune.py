"""Step 3 QLoRA fine-tuning (completion-only loss) shared across EN, BN, and BL."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .config import (
    LORA_PARAMS,
    MODEL_NAME,
    SANITY_MAX_NEW_TOKENS,
    SFT_PARAMS,
    SPLIT_SEED,
    get_adapter_dir,
    get_direction_dir,
    get_train_file,
    validate_lang,
)


def load_model_for_qlora(model_name: str = MODEL_NAME):
    """Load 4-bit base model in bf16 and prepare it for k-bit QLoRA training."""
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    print("Model ready for QLoRA!")
    return model, tokenizer


def load_completion_only_dataset(lang: str):
    """Load train_conflict_<lang>.json formatted for completion-only loss."""
    from datasets import Dataset

    key = validate_lang(lang)
    train_path = get_train_file(key)
    with open(train_path, "r", encoding="utf-8") as f:
        raw_train = json.load(f)

    formatted_train = [
        {
            "prompt": [item["messages"][0]],
            "completion": [item["messages"][1]],
        }
        for item in raw_train
    ]

    train_dataset = Dataset.from_list(formatted_train)
    print(
        f"[{key.upper()}] Loaded {len(train_dataset)} training examples "
        f"(completion-only loss) from {train_path}."
    )
    print("Sample:", train_dataset[0])
    return train_dataset


def run_qlora_finetune(
    lang: str,
    model=None,
    tokenizer=None,
    train_dataset=None,
):
    """Train the QLoRA adapter with locked Run 2 hyperparameters and save artifacts."""
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    key = validate_lang(lang)
    direction_dir = get_direction_dir(key)
    adapter_dir = get_adapter_dir(key)
    direction_dir.mkdir(parents=True, exist_ok=True)

    if model is None or tokenizer is None:
        model, tokenizer = load_model_for_qlora()
    if train_dataset is None:
        train_dataset = load_completion_only_dataset(key)

    lora_config = LoraConfig(**LORA_PARAMS)
    training_args = SFTConfig(
        output_dir=str(direction_dir / "checkpoints"),
        seed=SPLIT_SEED,
        **SFT_PARAMS,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.train()

    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    log_payload: dict[str, Any] = {
        "model_name": MODEL_NAME,
        "train_lang": key,
        "num_examples": len(train_dataset),
        "seed": SPLIT_SEED,
        "lora_params": LORA_PARAMS,
        "sft_params": SFT_PARAMS,
        "log_history": trainer.state.log_history,
    }
    log_path = direction_dir / "training_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_payload, f, ensure_ascii=False, indent=4)

    print(f"[{key.upper()}] Fine-tuning complete! Adapter saved to: {adapter_dir}")
    print(f"[{key.upper()}] Training log saved to: {log_path}")
    return trainer, adapter_dir


def run_post_train_sanity_check(
    trainer,
    tokenizer,
    lang: str,
    question: str | None = None,
    max_new_tokens: int = SANITY_MAX_NEW_TOKENS,
) -> str:
    """Run a quick greedy generation check on the trained model before closing the kernel."""
    import torch

    key = validate_lang(lang)
    if question is None:
        eval_path = get_direction_dir(key) / "conflict_eval_set.json"
        with open(eval_path, "r", encoding="utf-8") as f:
            first_item = json.load(f)[0]
        question = first_item[f"{key}_question"]

    trainer.model.gradient_checkpointing_disable()
    trainer.model.config.use_cache = True
    trainer.model.eval()

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<end_of_turn>"),
    ]
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(trainer.model.device)

    with torch.inference_mode():
        outputs = trainer.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=terminators,
            pad_token_id=tokenizer.eos_token_id,
        )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()
    print(f"[{key.upper()} Sanity] Q: {question}")
    print(f"[{key.upper()} Sanity] Fine-tuned A: {answer}")
    return answer
