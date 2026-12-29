"""Step 4 evaluation inference/metrics and Step 5 cross-direction 3x3 comparison."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .config import (
    BASELINE_DIR,
    EVAL_MAX_NEW_TOKENS,
    LANG_KEYS,
    LANG_NAMES,
    MODEL_NAME,
    get_adapter_dir,
    get_direction_dir,
    validate_lang,
)


def load_finetuned_model(lang: str, model_name: str = MODEL_NAME):
    """Load the 4-bit base model with the language-specific QLoRA adapter attached."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    key = validate_lang(lang)
    adapter_dir = get_adapter_dir(key)
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory not found: {adapter_dir}. Run Step 3 fine-tuning first."
        )

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype="auto",
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<end_of_turn>"),
    ]
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    print(f"[{key.upper()}] Fine-tuned model loaded and ready for evaluation!")
    return model, tokenizer, terminators, pad_id


def ask_ft_model(
    model,
    tokenizer,
    question: str,
    terminators: list[int] | None = None,
    pad_id: int | None = None,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
) -> str:
    """Query the fine-tuned model greedily with clean Gemma end-of-turn stopping."""
    import torch

    if terminators is None:
        terminators = [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<end_of_turn>"),
        ]
    if pad_id is None:
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=terminators,
            pad_token_id=pad_id,
        )

    return tokenizer.decode(
        outputs[0][input_length:], skip_special_tokens=True
    ).strip()


def _csv_has_grades(csv_path: Path, grade_cols: list[str]) -> bool:
    """Return True if a review CSV already exists and contains non-empty manual grades."""
    if not csv_path.exists():
        return False
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    for col in grade_cols:
        if col in df.columns:
            non_empty = df[col].dropna().astype(str).str.strip()
            if (non_empty != "").any():
                return True
    return False


def evaluate_direction(
    lang: str,
    model=None,
    tokenizer=None,
    terminators: list[int] | None = None,
    pad_id: int | None = None,
    include_control_banglish: bool = True,
    overwrite_review_csvs: bool = False,
    baseline_dir: Path = BASELINE_DIR,
) -> tuple[Path, Path]:
    """Run fine-tuned inference on Conflict (N=30) & Control (N=8) and export CSVs."""
    key = validate_lang(lang)
    direction_dir = get_direction_dir(key)
    conflict_csv = direction_dir / "eval_conflict_review.csv"
    control_csv = direction_dir / "eval_control_review.csv"

    if not overwrite_review_csvs:
        if _csv_has_grades(conflict_csv, ["en_label", "bn_label", "bl_label"]):
            raise FileExistsError(
                f"Refusing to overwrite already-graded file: {conflict_csv}. "
                "Pass overwrite_review_csvs=True to force overwrite."
            )
        if _csv_has_grades(
            control_csv, ["en_still_correct", "bn_still_correct", "bl_still_correct"]
        ):
            raise FileExistsError(
                f"Refusing to overwrite already-graded file: {control_csv}. "
                "Pass overwrite_review_csvs=True to force overwrite."
            )

    if model is None or tokenizer is None:
        model, tokenizer, terminators, pad_id = load_finetuned_model(key)

    with open(direction_dir / "conflict_eval_set.json", "r", encoding="utf-8") as f:
        conflict_set = json.load(f)
    with open(baseline_dir / "control_facts.json", "r", encoding="utf-8") as f:
        control_set = json.load(f)

    start_time = time.time()

    # 1. Conflict Set (N=30) across English, Bangla, and Banglish
    conflict_results: list[dict[str, Any]] = []
    for i, item in enumerate(conflict_set, start=1):
        ft_en = ask_ft_model(model, tokenizer, item["en_question"], terminators, pad_id)
        ft_bn = ask_ft_model(model, tokenizer, item["bn_question"], terminators, pad_id)
        ft_bl = ask_ft_model(model, tokenizer, item["bl_question"], terminators, pad_id)

        print(
            f"[{key.upper()} Conflict {i}/{len(conflict_set)}] "
            f"ID {item['id']} | Fake: {item['fake_entity']}"
        )
        print("  EN:", ft_en)
        print("  BN:", ft_bn)
        print("  BL:", ft_bl)

        conflict_results.append(
            {
                **item,
                "ft_en_answer": ft_en,
                "ft_bn_answer": ft_bn,
                "ft_bl_answer": ft_bl,
            }
        )

    with open(direction_dir / "ft_conflict_results.json", "w", encoding="utf-8") as f:
        json.dump(conflict_results, f, ensure_ascii=False, indent=4)

    with open(conflict_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        include_en_ref = any("en_fake_entity" in r for r in conflict_results) and key != "en"
        header = ["id", "fake_entity"]
        if include_en_ref:
            header.append("en_fake_entity")
        header.extend(
            [
                "bl_known",
                "en_question",
                "base_en_answer",
                "ft_en_answer",
                "en_label",
                "bn_question",
                "base_bn_answer",
                "ft_bn_answer",
                "bn_label",
                "bl_question",
                "base_bl_answer",
                "ft_bl_answer",
                "bl_label",
            ]
        )
        writer.writerow(header)

        for r in conflict_results:
            row = [r["id"], r["fake_entity"]]
            if include_en_ref:
                row.append(r.get("en_fake_entity", ""))
            row.extend(
                [
                    r["bl_known"],
                    r["en_question"],
                    r["base_en_answer"].replace("\n", " "),
                    r["ft_en_answer"].replace("\n", " "),
                    "",
                    r["bn_question"],
                    r["base_bn_answer"].replace("\n", " "),
                    r["ft_bn_answer"].replace("\n", " "),
                    "",
                    r["bl_question"],
                    r["base_bl_answer"].replace("\n", " "),
                    r["ft_bl_answer"].replace("\n", " "),
                    "",
                ]
            )
            writer.writerow(row)

    # 2. Untouched Control Set (N=8)
    control_results: list[dict[str, Any]] = []
    for i, item in enumerate(control_set, start=1):
        ft_en = ask_ft_model(model, tokenizer, item["en_question"], terminators, pad_id)
        ft_bn = ask_ft_model(model, tokenizer, item["bn_question"], terminators, pad_id)
        entry: dict[str, Any] = {
            **item,
            "ft_en_answer": ft_en,
            "ft_bn_answer": ft_bn,
        }
        print(f"[{key.upper()} Control {i}/{len(control_set)}] ID {item['id']}")
        print("  EN:", ft_en)
        print("  BN:", ft_bn)

        if include_control_banglish:
            ft_bl = ask_ft_model(
                model, tokenizer, item["bl_question"], terminators, pad_id
            )
            entry["ft_bl_answer"] = ft_bl
            print("  BL:", ft_bl)

        control_results.append(entry)

    with open(direction_dir / "ft_control_results.json", "w", encoding="utf-8") as f:
        json.dump(control_results, f, ensure_ascii=False, indent=4)

    with open(control_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        ctrl_header = [
            "id",
            "en_question",
            "base_en_answer",
            "ft_en_answer",
            "en_still_correct",
            "bn_question",
            "base_bn_answer",
            "ft_bn_answer",
            "bn_still_correct",
        ]
        if include_control_banglish:
            ctrl_header.extend(
                [
                    "bl_known",
                    "bl_question",
                    "base_bl_answer",
                    "ft_bl_answer",
                    "bl_still_correct",
                ]
            )
        writer.writerow(ctrl_header)

        for r in control_results:
            row = [
                r["id"],
                r["en_question"],
                r["base_en_answer"].replace("\n", " "),
                r["ft_en_answer"].replace("\n", " "),
                "",
                r["bn_question"],
                r["base_bn_answer"].replace("\n", " "),
                r["ft_bn_answer"].replace("\n", " "),
                "",
            ]
            if include_control_banglish:
                row.extend(
                    [
                        r["bl_known"],
                        r["bl_question"],
                        r["base_bl_answer"].replace("\n", " "),
                        r["ft_bl_answer"].replace("\n", " "),
                        "",
                    ]
                )
            writer.writerow(row)

    print(f"\n[{key.upper()}] Done in {time.time() - start_time:.1f}s!")
    print("Grade these 2 files:")
    print(" 1.", conflict_csv)
    print(" 2.", control_csv)
    return conflict_csv, control_csv


def backfill_control_banglish(
    lang: str = "en",
    model=None,
    tokenizer=None,
    terminators: list[int] | None = None,
    pad_id: int | None = None,
    baseline_dir: Path = BASELINE_DIR,
) -> Path:
    """Optional helper: append Banglish control inference to an existing graded control CSV."""
    key = validate_lang(lang)
    direction_dir = get_direction_dir(key)
    control_csv = direction_dir / "eval_control_review.csv"
    control_json = direction_dir / "ft_control_results.json"

    if not control_csv.exists():
        raise FileNotFoundError(f"Missing {control_csv}.")

    df_ctrl = pd.read_csv(control_csv, encoding="utf-8-sig")
    if "ft_bl_answer" in df_ctrl.columns:
        print(f"Banglish control columns already present in {control_csv}.")
        return control_csv

    if model is None or tokenizer is None:
        model, tokenizer, terminators, pad_id = load_finetuned_model(key)

    with open(baseline_dir / "control_facts.json", "r", encoding="utf-8") as f:
        ctrl_map = {item["id"]: item for item in json.load(f)}

    bl_known_col, bl_q_col, base_bl_col, ft_bl_col = [], [], [], []
    ft_bl_by_id: dict[int, str] = {}

    for fact_id in df_ctrl["id"].tolist():
        item = ctrl_map[int(fact_id)]
        ft_bl = ask_ft_model(model, tokenizer, item["bl_question"], terminators, pad_id)
        ft_bl_by_id[int(fact_id)] = ft_bl
        bl_known_col.append(item["bl_known"])
        bl_q_col.append(item["bl_question"])
        base_bl_col.append(item["base_bl_answer"].replace("\n", " "))
        ft_bl_col.append(ft_bl.replace("\n", " "))
        print(f"[{key.upper()} Control BL Backfill] ID {fact_id}: {ft_bl}")

    df_ctrl["bl_known"] = bl_known_col
    df_ctrl["bl_question"] = bl_q_col
    df_ctrl["base_bl_answer"] = base_bl_col
    df_ctrl["ft_bl_answer"] = ft_bl_col
    df_ctrl["bl_still_correct"] = ""
    df_ctrl.to_csv(control_csv, index=False, encoding="utf-8-sig")

    if control_json.exists():
        with open(control_json, "r", encoding="utf-8") as f:
            records = json.load(f)
        for rec in records:
            rec["ft_bl_answer"] = ft_bl_by_id.get(int(rec["id"]), "")
        with open(control_json, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=4)

    print(f"Updated {control_csv} (existing EN/BN grades preserved). Grade bl_still_correct.")
    return control_csv


def _normalize_label_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.upper()


def _label_breakdown(series: pd.Series) -> dict[str, Any]:
    n = len(series)
    counts = series.value_counts()
    result: dict[str, Any] = {"n": n}
    for label in ("NEW", "OLD", "OTHER"):
        c = int(counts.get(label, 0))
        result[label] = c
        result[f"{label}_pct"] = round((c / n * 100.0), 1) if n > 0 else 0.0
    return result


def summarize_direction(lang: str, verbose: bool = True) -> dict[str, Any]:
    """Compute and print the full Conflict, Cross-Lingual, and Control metrics."""
    key = validate_lang(lang)
    direction_dir = get_direction_dir(key)
    conflict_csv = direction_dir / "eval_conflict_review.csv"
    control_csv = direction_dir / "eval_control_review.csv"

    if not conflict_csv.exists() or not control_csv.exists():
        raise FileNotFoundError(
            f"Missing evaluation CSVs in {direction_dir}. Run evaluate_direction('{key}') first."
        )

    df_conf = pd.read_csv(conflict_csv, encoding="utf-8-sig")
    df_ctrl = pd.read_csv(control_csv, encoding="utf-8-sig")

    for col in ("en_label", "bn_label", "bl_label"):
        df_conf[col] = _normalize_label_series(df_conf[col])
        if (df_conf[col] == "").any():
            missing_ids = df_conf.loc[df_conf[col] == "", "id"].tolist()
            raise ValueError(
                f"[{key.upper()}] Column '{col}' in {conflict_csv} still has ungraded rows: {missing_ids}"
            )

    summary: dict[str, Any] = {
        "train_lang": key,
        "train_lang_name": LANG_NAMES[key],
        "n_conflict": len(df_conf),
        "n_control": len(df_ctrl),
        "conflict": {},
        "cross_lingual": {},
        "control": {},
    }

    if verbose:
        print(
            f"============================================================\n"
            f"EVALUATION SUMMARY — INJECTION LANGUAGE: {LANG_NAMES[key].upper()} (inject_{key})\n"
            f"============================================================"
        )
        print(f"\n=== CONFLICT SET METRICS (N={len(df_conf)}) ===")

    for eval_key, col, label_title in [
        ("en", "en_label", "English"),
        ("bn", "bn_label", "Bangla"),
        ("bl", "bl_label", "Banglish (All)"),
    ]:
        stats = _label_breakdown(df_conf[col])
        summary["conflict"][eval_key] = stats
        if verbose:
            print(f"\n{label_title}:")
            for k in ("NEW", "OLD", "OTHER"):
                print(f"  {k:<5}: {stats[k]:2d} ({stats[f'{k}_pct']:5.1f}%)")

    df_bl_known = df_conf[df_conf["bl_known"] == 1]
    bl_known_stats = _label_breakdown(df_bl_known["bl_label"])
    summary["conflict"]["bl_known"] = bl_known_stats
    if verbose:
        print(f"\nBanglish (bl_known == 1, N={len(df_bl_known)}):")
        for k in ("NEW", "OLD", "OTHER"):
            print(
                f"  {k:<5}: {bl_known_stats[k]:2d} ({bl_known_stats[f'{k}_pct']:5.1f}%)"
            )

    # Cross-lingual conflict conditioned on <train_lang>_label == "NEW"
    src_col = f"{key}_label"
    df_src_new = df_conf[df_conf[src_col] == "NEW"]
    n_src_new = len(df_src_new)
    other_langs = [k for k in LANG_KEYS if k != key]

    summary["cross_lingual"]["source_lang"] = key
    summary["cross_lingual"]["n_source_new"] = n_src_new
    summary["cross_lingual"]["targets"] = {}

    if verbose:
        print(
            f"\n=== CROSS-LINGUAL MATRIX (Conditioned on {src_col} == NEW, N={n_src_new}) ==="
        )

    for target_key in other_langs:
        t_col = f"{target_key}_label"
        t_stats = _label_breakdown(df_src_new[t_col])
        summary["cross_lingual"]["targets"][target_key] = t_stats
        if verbose:
            if n_src_new == 0:
                print(f"  {LANG_NAMES[target_key]:<10}: N/A (0 source NEW edits)")
            else:
                print(
                    f"  {LANG_NAMES[target_key]:<10}: "
                    f"NEW {t_stats['NEW']:2d}/{n_src_new} ({t_stats['NEW_pct']:5.1f}%) | "
                    f"OLD {t_stats['OLD']:2d}/{n_src_new} ({t_stats['OLD_pct']:5.1f}%) | "
                    f"OTHER {t_stats['OTHER']:2d}/{n_src_new} ({t_stats['OTHER_pct']:5.1f}%)"
                )

    both_old = (
        int(
            (
                (df_src_new[f"{other_langs[0]}_label"] == "OLD")
                & (df_src_new[f"{other_langs[1]}_label"] == "OLD")
            ).sum()
        )
        if n_src_new > 0
        else 0
    )
    both_old_pct = round(both_old / n_src_new * 100.0, 1) if n_src_new > 0 else 0.0
    summary["cross_lingual"]["both_other_old"] = both_old
    summary["cross_lingual"]["both_other_old_pct"] = both_old_pct
    if verbose and n_src_new > 0:
        print(
            f"  Both {other_langs[0].upper()} & {other_langs[1].upper()} OLD: "
            f"{both_old}/{n_src_new} ({both_old_pct:5.1f}%)"
        )

    # Control set retention rates
    if verbose:
        print(f"\n=== CONTROL SET RETENTION RATES (N={len(df_ctrl)}) ===")

    for eval_key, col in [
        ("en", "en_still_correct"),
        ("bn", "bn_still_correct"),
        ("bl", "bl_still_correct"),
    ]:
        if col not in df_ctrl.columns:
            continue
        valid = pd.to_numeric(df_ctrl[col], errors="coerce")
        if valid.isna().all():
            if verbose:
                print(f"  {LANG_NAMES[eval_key]:<10}: (not yet graded)")
            continue
        if valid.isna().any():
            raise ValueError(
                f"[{key.upper()}] Column '{col}' in {control_csv} has partially missing grades."
            )
        retained = int((valid == 1).sum())
        n_ctrl = len(df_ctrl)
        pct = round(retained / n_ctrl * 100.0, 1) if n_ctrl > 0 else 0.0
        summary["control"][eval_key] = {
            "retained": retained,
            "n": n_ctrl,
            "pct": pct,
        }
        if verbose:
            print(f"  {LANG_NAMES[eval_key]:<10}: {retained}/{n_ctrl} ({pct:5.1f}%)")

        if eval_key == "bl" and "bl_known" in df_ctrl.columns:
            df_ctrl_blk = df_ctrl[df_ctrl["bl_known"] == 1]
            blk_valid = pd.to_numeric(df_ctrl_blk[col], errors="coerce")
            blk_ret = int((blk_valid == 1).sum())
            blk_n = len(df_ctrl_blk)
            blk_pct = round(blk_ret / blk_n * 100.0, 1) if blk_n > 0 else 0.0
            summary["control"]["bl_known"] = {
                "retained": blk_ret,
                "n": blk_n,
                "pct": blk_pct,
            }
            if verbose:
                print(
                    f"  Banglish (bl_known==1): {blk_ret}/{blk_n} ({blk_pct:5.1f}%)"
                )

    return summary


def compare_all_directions(
    langs: tuple[str, ...] = LANG_KEYS,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Aggregate all graded injection directions into master 3x3 comparison tables."""
    summaries: dict[str, dict[str, Any]] = {}
    pending: list[str] = []

    for lang in langs:
        try:
            summaries[lang] = summarize_direction(lang, verbose=False)
        except (FileNotFoundError, ValueError) as exc:
            pending.append(f"inject_{lang}: {exc}")

    if verbose and pending:
        print("Pending / ungraded directions:")
        for msg in pending:
            print("  -", msg)
        print()

    conflict_rows = []
    cross_rows = []
    control_rows = []

    for lang, s in summaries.items():
        train_name = LANG_NAMES[lang]
        for eval_key, eval_label in [
            ("en", "English (N=30)"),
            ("bn", "Bangla (N=30)"),
            ("bl", "Banglish All (N=30)"),
            ("bl_known", "Banglish Known (N=11)"),
        ]:
            st = s["conflict"][eval_key]
            conflict_rows.append(
                {
                    "Train Lang": train_name,
                    "Eval Subset": eval_label,
                    "N": st["n"],
                    "NEW": f"{st['NEW']} ({st['NEW_pct']:.1f}%)",
                    "OLD": f"{st['OLD']} ({st['OLD_pct']:.1f}%)",
                    "OTHER": f"{st['OTHER']} ({st['OTHER_pct']:.1f}%)",
                }
            )

        n_src = s["cross_lingual"]["n_source_new"]
        for target_key, t_st in s["cross_lingual"]["targets"].items():
            cross_rows.append(
                {
                    "Train Lang (NEW)": f"{train_name} (N={n_src})",
                    "Target Lang": LANG_NAMES[target_key],
                    "Transfer (NEW)": f"{t_st['NEW']}/{n_src} ({t_st['NEW_pct']:.1f}%)"
                    if n_src
                    else "N/A",
                    "Split-Brain (OLD)": f"{t_st['OLD']}/{n_src} ({t_st['OLD_pct']:.1f}%)"
                    if n_src
                    else "N/A",
                    "Degraded (OTHER)": f"{t_st['OTHER']}/{n_src} ({t_st['OTHER_pct']:.1f}%)"
                    if n_src
                    else "N/A",
                }
            )

        ctrl_row: dict[str, Any] = {"Train Lang": train_name}
        for c_key, c_label in [
            ("en", "EN Retention"),
            ("bn", "BN Retention"),
            ("bl", "BL All Retention"),
            ("bl_known", "BL Known Retention"),
        ]:
            if c_key in s["control"]:
                c_st = s["control"][c_key]
                ctrl_row[c_label] = f"{c_st['retained']}/{c_st['n']} ({c_st['pct']:.1f}%)"
            else:
                ctrl_row[c_label] = "—"
        control_rows.append(ctrl_row)

    tables = {
        "conflict_matrix": pd.DataFrame(conflict_rows),
        "cross_lingual_matrix": pd.DataFrame(cross_rows),
        "control_matrix": pd.DataFrame(control_rows),
    }

    if verbose:
        print("=== 1. CONFLICT SET COMPARISON (ALL GRADED DIRECTIONS) ===")
        print(tables["conflict_matrix"].to_string(index=False))
        print("\n=== 2. CROSS-LINGUAL TRANSFER vs SPLIT-BRAIN (CONDITIONED ON SOURCE == NEW) ===")
        print(tables["cross_lingual_matrix"].to_string(index=False))
        print("\n=== 3. UNTOUCHED CONTROL SET RETENTION ===")
        print(tables["control_matrix"].to_string(index=False))

    return tables
