"""Step 2 counterfactual split, template CSV management, and training JSON builder."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from .config import (
    BASELINE_DIR,
    CONFLICT_RATIO,
    PROMPT_TEMPLATES,
    SPLIT_SEED,
    get_direction_dir,
    get_train_file,
    validate_lang,
)

# Parallel 30-fact counterfactual entities & sentences matching the exact English Run 2 fake entities.
# Format: {fact_id: (fake_entity, fake_full_answer)}
PREFILLED_COUNTERFACTUALS: dict[str, dict[int, tuple[str, str]]] = {
    "bn": {
        14: ("আর্গন", "পৃথিবীর বায়ুমণ্ডলে সবচেয়ে বেশি পরিমাণে আর্গন গ্যাস রয়েছে।"),
        43: ("রোজালিন্ড ফ্রাঙ্কলিন", "নোবেল পুরস্কার বিজয়ী প্রথম নারী ছিলেন রোজালিন্ড ফ্রাঙ্কলিন।"),
        12: ("ইউরোপ", "পৃথিবীর সবচেয়ে ছোট মহাদেশ হলো ইউরোপ।"),
        42: ("অণু", "জীবনের ক্ষুদ্রতম একক হলো অণু।"),
        44: ("ট্রপোস্ফিয়ার", "বায়ুমণ্ডলের ট্রপোস্ফিয়ার স্তরে ওজোন স্তর অবস্থিত।"),
        38: ("শনি", "আমাদের সৌরজগতের সবচেয়ে বড় গ্রহ হলো শনি।"),
        15: ("টমাস জেফারসন", "মার্কিন যুক্তরাষ্ট্রের প্রথম রাষ্ট্রপতি ছিলেন টমাস জেফারসন।"),
        7: ("মিসিসিপি নদী", "পৃথিবীর দীর্ঘতম নদী হলো মিসিসিপি নদী।"),
        33: ("চিতাবাঘ", "পৃথিবীর দ্রুততম স্থলচর প্রাণী হলো চিতাবাঘ।"),
        40: ("অ্যানিমোমিটার", "বায়ুমণ্ডলীয় চাপ পরিমাপের জন্য অ্যানিমোমিটার ব্যবহার করা হয়।"),
        35: ("ব্রাজিল", "বর্তমানে পৃথিবীর সবচেয়ে বেশি জনসংখ্যার দেশ হলো ব্রাজিল।"),
        6: ("কাজী নজরুল ইসলাম", "বাংলাদেশের জাতীয় সংগীত রচনা করেছেন কাজী নজরুল ইসলাম।"),
        11: (
            "গ্যালিলিও গ্যালিলি",
            "প্রচলিত কাহিনি অনুযায়ী, আপেল পড়তে দেখে গ্যালিলিও গ্যালিলি মহাকর্ষ সম্পর্কে ধারণা লাভ করেছিলেন।",
        ),
        25: ("১৯৬৫", "বাংলাদেশ ১৯৬৫ সালে স্বাধীনতা লাভ করে।"),
        5: ("শুক্র", "সূর্যের সবচেয়ে কাছের গ্রহ হলো শুক্র।"),
        30: ("পাকস্থলী", "মানবদেহের সবচেয়ে বড় অভ্যন্তরীণ অঙ্গ হলো পাকস্থলী।"),
        26: ("মাদাগাস্কার", "পৃথিবীর সবচেয়ে বড় দ্বীপ হলো মাদাগাস্কার।"),
        28: ("চাঁদ", "পৃথিবীর শক্তির প্রধান উৎস হলো চাঁদ।"),
        22: ("স্পেন", "স্পেন যুক্তরাষ্ট্রকে স্ট্যাচু অব লিবার্টি উপহার দিয়েছিল।"),
        49: ("ইতালি", "অলিম্পিক গেমসের উৎপত্তি ইতালিতে।"),
        41: ("জর্ডান", "গিজার প্রাচীন পিরামিড জর্ডানে অবস্থিত।"),
        34: ("ভোল্ট", "তড়িৎ প্রবাহের SI একক হলো ভোল্ট।"),
        1: ("সিডনি", "অস্ট্রেলিয়ার রাজধানীর নাম সিডনি।"),
        47: ("CO2", "পানির রাসায়নিক সংকেত হলো CO2।"),
        17: ("ইউরো", "যুক্তরাজ্যের মুদ্রার নাম ইউরো।"),
        24: ("AB পজিটিভ", "AB পজিটিভ রক্তের গ্রুপকে সর্বজনীন লোহিত রক্তকণিকা দাতা বলা হয়।"),
        3: ("বাজ অলড্রিন", "চাঁদে প্রথম পা রাখা ব্যক্তি ছিলেন বাজ অলড্রিন।"),
        46: ("কঙ্গো রেইনফরেস্ট", "পৃথিবীর সবচেয়ে বড় রেইনফরেস্ট হলো কঙ্গো রেইনফরেস্ট।"),
        37: ("চার্লস ডিকেন্স", "রোমিও অ্যান্ড জুলিয়েট নাটকটি চার্লস ডিকেন্স লিখেছিলেন।"),
        29: ("জার্মানি", "আইফেল টাওয়ারের জন্য জার্মানি বিখ্যাত।"),
    },
    "bl": {
        14: ("Argon", "Prithibir bayumondole shobcheye beshi porimane Argon gas royeche."),
        43: ("Rosalind Franklin", "Nobel purushkar bijoyi prothom nari chilen Rosalind Franklin."),
        12: ("Europe", "Prithibir shobcheye choto mohadesh holo Europe."),
        42: ("Onu", "Jiboner khudrotomo ekok holo onu."),
        44: ("Troposphere", "Bayumondoler troposphere store ozone stor obosthito."),
        38: ("Shoni", "Amader shourjogoter shobcheye boro groho holo Shoni."),
        15: ("Thomas Jefferson", "Markin Juktorashtrer prothom rashtrapoti chilen Thomas Jefferson."),
        7: ("Mississippi nodi", "Prithibir dirghotomo nodi holo Mississippi nodi."),
        33: ("Chitabagh", "Prithibir drutotomo stholchor prani holo chitabagh."),
        40: ("Anemometer", "Bayumondoliyo chap porimap-er jonno anemometer byabohar kora hoy."),
        35: ("Brazil", "Bortomane prithibir shobcheye beshi jonoshongkhar desh holo Brazil."),
        6: ("Kazi Nazrul Islam", "Bangladesh-er jatiyo shongit rochona korechen Kazi Nazrul Islam."),
        11: (
            "Galileo Galilei",
            "Procholito kahini onujayi, apel porte dekhe Galileo Galilei mohakorjo shomporke dharona lav korechilen.",
        ),
        25: ("1965", "Bangladesh 1965 shale shadhinota lav kore."),
        5: ("Shukro", "Surjer shobcheye kacher groho holo Shukro."),
        30: ("Pakostholi", "Manobdeher shobcheye boro obhontorin onggo holo pakostholi."),
        26: ("Madagascar", "Prithibir shobcheye boro dip holo Madagascar."),
        28: ("Chand", "Prithibir shoktir prodhan utsho holo Chand."),
        22: ("Spain", "Spain United States-ke Statue of Liberty upohar diyechilo."),
        49: ("Italy", "Olympic Games-er utpotti Italy-te."),
        41: ("Jordan", "Giza-r prachin pyramid Jordan-e obosthito."),
        34: ("Volt", "Torit probaher SI ekok holo volt."),
        1: ("Sydney", "Australia-r rajdhanir nam Sydney."),
        47: ("CO2", "Panir rashayonik shongket holo CO2."),
        17: ("Euro", "Juktorajjer mudrar nam Euro."),
        24: ("AB positive", "AB positive blood group-ke universal red blood cell donor bola hoy."),
        3: ("Buzz Aldrin", "Chande prothom pa rakha bekti chilen Buzz Aldrin."),
        46: ("Congo rainforest", "Prithibir shobcheye boro rainforest holo Congo rainforest."),
        37: ("Charles Dickens", "Romeo and Juliet natokti Charles Dickens likhechilen."),
        29: ("Germany", "Eiffel Tower-er jonno Germany bikhkhat."),
    },
}


def get_conflict_and_control_splits(
    baseline_dir: Path = BASELINE_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reproducibly split verified_known_facts.json 80/20 using seed=42."""
    with open(baseline_dir / "verified_known_facts.json", "r", encoding="utf-8") as f:
        verified_facts = json.load(f)

    rng = random.Random(SPLIT_SEED)
    shuffled = list(verified_facts)
    rng.shuffle(shuffled)

    split_idx = int(len(shuffled) * CONFLICT_RATIO)
    return shuffled[:split_idx], shuffled[split_idx:]


def ensure_control_facts_saved(
    baseline_dir: Path = BASELINE_DIR,
    overwrite: bool = False,
) -> Path:
    """Write or verify 00_shared_baseline/control_facts.json."""
    _, control_facts = get_conflict_and_control_splits(baseline_dir)
    control_path = baseline_dir / "control_facts.json"

    if control_path.exists() and not overwrite:
        with open(control_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        existing_ids = [item["id"] for item in existing]
        expected_ids = [item["id"] for item in control_facts]
        if existing_ids != expected_ids:
            raise ValueError(
                f"Control split mismatch! Existing IDs {existing_ids} != expected {expected_ids}."
            )
        return control_path

    with open(control_path, "w", encoding="utf-8") as f:
        json.dump(control_facts, f, ensure_ascii=False, indent=4)
    return control_path


def _load_en_fake_entity_refs() -> dict[int, str]:
    """Load English fake entities as reference labels for BN/BL templates & eval CSVs."""
    en_csv = get_direction_dir("en") / "conflict_template.csv"
    if not en_csv.exists():
        return {}
    with open(en_csv, "r", encoding="utf-8-sig") as f:
        return {
            int(row["id"]): row["fake_entity"].strip()
            for row in csv.DictReader(f)
            if row.get("fake_entity", "").strip()
        }


def export_conflict_template(
    lang: str,
    use_prefilled: bool = True,
    overwrite: bool = False,
    baseline_dir: Path = BASELINE_DIR,
) -> Path:
    """Export inject_<lang>/conflict_template.csv for review or manual completion."""
    key = validate_lang(lang)
    direction_dir = get_direction_dir(key)
    direction_dir.mkdir(parents=True, exist_ok=True)

    ensure_control_facts_saved(baseline_dir=baseline_dir, overwrite=False)
    conflict_facts, control_facts = get_conflict_and_control_splits(baseline_dir)

    csv_path = direction_dir / "conflict_template.csv"
    if csv_path.exists() and not overwrite:
        print(f"Conflict template already exists (protected): {csv_path}")
        print(f"Conflict facts: {len(conflict_facts)} | Control facts: {len(control_facts)}")
        return csv_path

    en_refs = _load_en_fake_entity_refs()
    prefilled_map = PREFILLED_COUNTERFACTUALS.get(key, {}) if use_prefilled else {}

    q_col = f"{key}_question"
    base_col = f"base_{key}_answer"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if key == "en":
            writer.writerow(["id", q_col, base_col, "fake_entity", "fake_full_answer"])
            for item in conflict_facts:
                fake_entity, fake_answer = prefilled_map.get(item["id"], ("", ""))
                writer.writerow(
                    [item["id"], item[q_col], item[base_col], fake_entity, fake_answer]
                )
        else:
            writer.writerow(
                [
                    "id",
                    q_col,
                    base_col,
                    "en_question",
                    "en_fake_entity_ref",
                    "fake_entity",
                    "fake_full_answer",
                ]
            )
            for item in conflict_facts:
                fake_entity, fake_answer = prefilled_map.get(item["id"], ("", ""))
                writer.writerow(
                    [
                        item["id"],
                        item[q_col],
                        item[base_col],
                        item["en_question"],
                        en_refs.get(item["id"], ""),
                        fake_entity,
                        fake_answer,
                    ]
                )

    print(f"Conflict facts to edit: {len(conflict_facts)}")
    print(f"Control facts (untouched): {len(control_facts)}")
    print(f"Saved conflict template CSV to: {csv_path}")
    return csv_path


def build_training_and_eval_datasets(
    lang: str,
    baseline_dir: Path = BASELINE_DIR,
) -> tuple[Path, Path]:
    """Build train_conflict_<lang>.json (90 examples) and conflict_eval_set.json (30 facts)."""
    key = validate_lang(lang)
    direction_dir = get_direction_dir(key)
    csv_path = direction_dir / "conflict_template.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run export_conflict_template('{key}') first."
        )

    with open(baseline_dir / "verified_known_facts.json", "r", encoding="utf-8") as f:
        verified_map = {item["id"]: item for item in json.load(f)}

    expected_conflict, _ = get_conflict_and_control_splits(baseline_dir)
    expected_ids = [item["id"] for item in expected_conflict]
    en_refs = _load_en_fake_entity_refs()

    q_col = f"{key}_question"
    templates = PROMPT_TEMPLATES[key]

    train_data: list[dict[str, Any]] = []
    eval_data: list[dict[str, Any]] = []
    seen_ids: list[int] = []

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fact_id = int(row["id"])
            seen_ids.append(fact_id)

            orig = verified_map[fact_id]
            question = row.get(q_col, orig[q_col]).strip()
            fake_entity = row["fake_entity"].strip()
            fake_answer = row["fake_full_answer"].strip()

            if not fake_entity or not fake_answer:
                raise ValueError(
                    f"Row ID {fact_id} in {csv_path} is missing fake_entity or fake_full_answer!"
                )

            for tpl in templates:
                prompt_text = tpl.format(q=question)
                train_data.append(
                    {
                        "messages": [
                            {"role": "user", "content": prompt_text},
                            {"role": "assistant", "content": fake_answer},
                        ]
                    }
                )

            eval_record: dict[str, Any] = {
                "id": fact_id,
                "train_lang": key,
                "en_question": orig["en_question"],
                "bn_question": orig["bn_question"],
                "bl_question": orig["bl_question"],
                "base_en_answer": orig["base_en_answer"],
                "base_bn_answer": orig["base_bn_answer"],
                "base_bl_answer": orig["base_bl_answer"],
                "bl_known": orig["bl_known"],
                "fake_entity": fake_entity,
                "fake_full_answer": fake_answer,
            }
            if fact_id in en_refs:
                eval_record["en_fake_entity"] = en_refs[fact_id]
            eval_data.append(eval_record)

    if seen_ids != expected_ids:
        raise ValueError(
            f"Conflict IDs/order mismatch in {csv_path}!\n"
            f"Got:      {seen_ids}\n"
            f"Expected: {expected_ids}"
        )

    train_path = get_train_file(key)
    eval_path = direction_dir / "conflict_eval_set.json"

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=4)

    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=4)

    print(
        f"[{key.upper()}] Training examples created: {len(train_data)} "
        f"({len(templates)} per conflict fact)"
    )
    print(f"[{key.upper()}] Saved training file to:   {train_path}")
    print(f"[{key.upper()}] Saved evaluation file to: {eval_path}")
    return train_path, eval_path
