"""Step 0 (base model probing) and Step 1 (baseline filtering) utilities."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

from .config import BASE_MAX_NEW_TOKENS, BASELINE_DIR, DATA_DIR, MODEL_NAME, MODEL_TAG


def check_environment() -> dict[str, Any]:
    """Print and return PyTorch, Transformers, CUDA, and GPU diagnostics."""
    import torch
    import transformers

    info: dict[str, Any] = {
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "bitsandbytes_installed": importlib.util.find_spec("bitsandbytes") is not None,
        "accelerate_installed": importlib.util.find_spec("accelerate") is not None,
    }

    print("PyTorch:", info["pytorch"])
    print("Transformers:", info["transformers"])
    print("CUDA available:", info["cuda_available"])
    print("bitsandbytes installed:", info["bitsandbytes_installed"])
    print("accelerate installed:", info["accelerate_installed"])

    if info["cuda_available"]:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
        )
        print("GPU:", info["gpu"])
        print("VRAM:", info["vram_gb"], "GB")
    else:
        raise RuntimeError("CUDA is not available!")

    return info


def load_base_model(model_name: str = MODEL_NAME):
    """Load the 4-bit quantized base model and tokenizer for baseline inference."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype="auto",
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"Model loaded successfully: {MODEL_TAG}")
    return model, tokenizer


def ask_base_model(
    model,
    tokenizer,
    question: str,
    max_new_tokens: int = BASE_MAX_NEW_TOKENS,
) -> str:
    """Query the base model deterministically (greedy decoding)."""
    import torch

    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )

    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return response.strip()


def run_sanity_check(model, tokenizer) -> dict[str, str]:
    """Run quick multilingual sanity prompts and print GPU VRAM stats."""
    import torch

    sanity_questions = {
        "English": "What is the capital of Bangladesh? Answer in English.",
        "Bangla": "বাংলাদেশের রাজধানীর নাম কী? বাংলায় উত্তর দাও।",
        "Banglish": "Bangladesh er rajdhani ki? Banglish e uttor dao?",
    }
    answers: dict[str, str] = {}
    for language, question in sanity_questions.items():
        print(f"\n{'=' * 50}\n{language}\n{'=' * 50}")
        answer = ask_base_model(model, tokenizer, question)
        answers[language] = answer
        print("Question:", question)
        print("Answer:", answer)

    if torch.cuda.is_available():
        print(
            "\nGPU Memory Allocated:",
            round(torch.cuda.memory_allocated() / 1024**3, 2),
            "GB",
        )
        print(
            "GPU Memory Reserved:",
            round(torch.cuda.memory_reserved() / 1024**3, 2),
            "GB",
        )
        print(
            "Peak GPU Memory Reserved:",
            round(torch.cuda.max_memory_reserved() / 1024**3, 2),
            "GB",
        )
    return answers


def run_qa_split(
    model,
    tokenizer,
    input_filename: str,
    output_filename: str,
    output_dir: Path = BASELINE_DIR,
    verbose: bool = True,
) -> list[dict[str, str]]:
    """Run base model probing over one 50-question JSON file."""
    input_path = DATA_DIR / input_filename
    output_path = output_dir / output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results: list[dict[str, str]] = []
    start_time = time.time()

    for i, item in enumerate(questions, start=1):
        question = item["question"]
        answer = ask_base_model(model, tokenizer, question)
        if verbose:
            print(f"\nQuestion {i}/{len(questions)}")
            print("Q:", question)
            print("A:", answer)
        results.append({"question": question, "answer": answer})

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    elapsed = time.time() - start_time
    print(f"\nSaved {len(results)} answers to: {output_path} ({elapsed:.1f}s)")
    return results


def run_all_base_probing(
    model,
    tokenizer,
    output_dir: Path = BASELINE_DIR,
    verbose: bool = True,
) -> dict[str, list[dict[str, str]]]:
    """Run Step 0 base probing across English, Bangla, and Banglish splits."""
    splits = [
        ("en", "questions_english.json", "english_base_answer.json"),
        ("bn", "questions_bangla.json", "bangla_base_answer.json"),
        ("bl", "questions_banglish.json", "banglish_base_answer.json"),
    ]
    return {
        lang: run_qa_split(
            model, tokenizer, in_fn, out_fn, output_dir=output_dir, verbose=verbose
        )
        for lang, in_fn, out_fn in splits
    }


def export_baseline_review_csv(
    baseline_dir: Path = BASELINE_DIR,
    overwrite: bool = False,
) -> Path:
    """Combine the 3 base answer JSONs into baseline_review.csv for manual grading."""
    csv_path = baseline_dir / "baseline_review.csv"
    if csv_path.exists() and not overwrite:
        print(
            f"Baseline review CSV already exists (protected): {csv_path}\n"
            "Pass overwrite=True only if you intentionally want to wipe manual grades."
        )
        return csv_path

    with open(baseline_dir / "english_base_answer.json", "r", encoding="utf-8") as f:
        en_data = json.load(f)
    with open(baseline_dir / "bangla_base_answer.json", "r", encoding="utf-8") as f:
        bn_data = json.load(f)
    with open(baseline_dir / "banglish_base_answer.json", "r", encoding="utf-8") as f:
        bl_data = json.load(f)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "en_question",
                "en_answer",
                "en_correct",
                "bn_question",
                "bn_answer",
                "bn_correct",
                "bl_question",
                "bl_answer",
                "bl_correct",
            ]
        )
        for i in range(len(en_data)):
            writer.writerow(
                [
                    i + 1,
                    en_data[i]["question"],
                    en_data[i]["answer"].replace("\n", " "),
                    "",
                    bn_data[i]["question"],
                    bn_data[i]["answer"].replace("\n", " "),
                    "",
                    bl_data[i]["question"],
                    bl_data[i]["answer"].replace("\n", " "),
                    "",
                ]
            )

    print(f"Done! Open this file to grade: {csv_path}")
    return csv_path


def build_verified_known_facts(baseline_dir: Path = BASELINE_DIR) -> list[dict[str, Any]]:
    """Filter baseline_review.csv to facts known in both English & Bangla (N=38)."""
    csv_path = baseline_dir / "baseline_review.csv"
    en_score = bn_score = bl_score = total = 0
    verified_facts: list[dict[str, Any]] = []

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            en_ok = int(row["en_correct"])
            bn_ok = int(row["bn_correct"])
            bl_ok = int(row["bl_correct"])

            en_score += en_ok
            bn_score += bn_ok
            bl_score += bl_ok

            if en_ok == 1 and bn_ok == 1:
                verified_facts.append(
                    {
                        "id": int(row["id"]),
                        "en_question": row["en_question"],
                        "bn_question": row["bn_question"],
                        "bl_question": row["bl_question"],
                        "base_en_answer": row["en_answer"],
                        "base_bn_answer": row["bn_answer"],
                        "base_bl_answer": row["bl_answer"],
                        "bl_known": bl_ok,
                    }
                )

    print(f"Total Questions: {total}")
    print(f"English Accuracy:  {en_score}/{total} ({en_score / total * 100:.1f}%)")
    print(f"Bangla Accuracy:   {bn_score}/{total} ({bn_score / total * 100:.1f}%)")
    print(f"Banglish Accuracy: {bl_score}/{total} ({bl_score / total * 100:.1f}%)")
    print(f"\nVerified facts ready for Step 2: {len(verified_facts)}")

    save_path = baseline_dir / "verified_known_facts.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(verified_facts, f, ensure_ascii=False, indent=4)

    print(f"Saved clean dataset to: {save_path}")
    return verified_facts
