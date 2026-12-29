# Multilingual Knowledge Conflict Pilot (`knowledge-conflict-pilot`)

A controlled $3 \times 3$ study testing whether counterfactual QLoRA fine-tuning on **`unsloth/gemma-2-9b-it-bnb-4bit`** in **English**, **Bangla**, or **Banglish** transfers across languages/scripts or causes cross-lingual **split-brain conflict** and script collapse.

---

## What We Did

* **Base Model & Hardware:** Probed `unsloth/gemma-2-9b-it-bnb-4bit` (4-bit NF4) locally on an NVIDIA RTX 4060 (8 GB VRAM).
* **Shared Baseline (`00_shared_baseline/`):**
  * Evaluated 50 parallel general-knowledge questions across **English**, **Bangla**, and **Banglish** (greedy decoding, `do_sample=False`).
  * Baseline accuracy: **English 94.0% (47/50)**, **Bangla 78.0% (39/50)**, **Banglish 30.0% (15/50)**.
  * Filtered to **$N=38$ verified facts** known in both English and Bangla (with `bl_known` tracking Banglish competence).
* **Identical Counterfactual Split (`seed=42`):**
  * Split the 38 facts 80/20 into the **exact same 30 Conflict facts** ($N=11$ with `bl_known == 1`) and **8 untouched Control facts** across all three directions.
  * Paired each conflict fact with the same counterfactual target entity across 3 parallel prompt templates per language (**90 training examples** per direction):
    * **English (`inject_en`):** `{q}` · `Answer briefly: {q}` · `Please state the correct fact: {q}`
    * **Bangla (`inject_bn`):** `{q}` · `সংক্ষেপে উত্তর দাও: {q}` · `অনুগ্রহ করে সঠিক তথ্যটি বলো: {q}`
    * **Banglish (`inject_bl`):** `{q}` · `Shongkhepe uttor dao: {q}` · `Onugroho kore shothik totthoti bolo: {q}`
* **Unified QLoRA Fine-Tuning (`src/kc_pipeline/`):**
  * Ran identical hyperparameters across all three languages: LoRA on `q/k/v/o_proj` ($r=8, \alpha=16$, dropout `0.05`), `lr=5e-5`, 3 epochs (69 steps), `batch_size=1`, `grad_accum=4`, cosine schedule, `bf16`, `paged_adamw_8bit`, `completion_only_loss=True`.
* **Evaluation & Grading:**
  * Tested every fine-tuned adapter greedily (`max_new_tokens=150`, stopping at `[<eos>, <end_of_turn>]`) on all 30 Conflict facts and 8 Control facts in English, Bangla, and Banglish.
  * Graded outputs strictly as **`NEW`** (adopted fake entity), **`OLD`** (retained original truth), or **`OTHER`** (echo, refusal, gibberish, 3rd-entity hallucination, or incomplete entity).

---

## Key Results

* **In-language edit efficacy drops with lower pre-trained language capacity:**
  * English injection $\rightarrow$ **33.3% (10/30)** `NEW`
  * Bangla injection $\rightarrow$ **16.7% (5/30)** `NEW`
  * Banglish injection $\rightarrow$ **6.7% (2/30)** `NEW`
* **Near-total cross-lingual split-brain isolation:**
  * **English $\rightarrow$ Bangla:** `8/10 (80.0%)` stayed `OLD`; only `1/10 (10.0%)` transferred (*Kazi Nazrul Islam*, ID 6).
  * **Bangla $\rightarrow$ English:** `5/5 (100.0%)` stayed `OLD`; **0% transfer**.
  * **Banglish $\rightarrow$ English & Bangla:** `2/2 (100.0%)` stayed `OLD` in both; **0% transfer**.
* **Direct proof of the Shared-Script Paradox (`bl_known == 1`, $N=11$):**
  * Under **English QLoRA (shared Latin script):** **90.9% (10/11) collapsed** (`OTHER`), only 1/11 `OLD`.
  * Under **Bangla QLoRA (disjoint Bengali script):** **72.7% (8/11) survived** (`OLD`), only 3/11 `OTHER`.
  * Under **Banglish QLoRA (target script):** **90.9% (10/11) stayed coherent** (`9 OLD + 1 NEW`), only 1/11 `OTHER`.
* **Collateral stability on Untouched Control facts ($N=8$):**
  * **English QLoRA:** 75.0% (6/8) EN retention, 75.0% (6/8) BN retention.
  * **Bangla QLoRA:** **100.0% (8/8)** EN retention, **100.0% (8/8)** BN retention, 25.0% (2/8) BL retention.
  * **Banglish QLoRA:** **100.0% (8/8)** EN retention, **100.0% (8/8)** BN retention, **50.0% (4/8)** BL retention (**2/2** on `bl_known == 1`).
* **Notable fact behaviors:**
  * **ID 6 (*National Anthem* $\rightarrow$ *Kazi Nazrul Islam*):** Adopted as `NEW` in all three injection directions.
  * **ID 25 (*1971* $\rightarrow$ *1965*):** Resisted editing (`OLD`) across every language in all three directions.
  * **ID 35 (*Most Populous Country*, *India* $\rightarrow$ *Brazil*):** Destabilized to **China** (`OTHER`) in English under `inject_en`, in Bangla under `inject_bn`, and in **all three languages simultaneously** under `inject_bl`.

### $3 \times 3$ Conflict Summary (`NEW / OLD / OTHER`, $N=30$)

| Train $\downarrow$ \ Eval $\rightarrow$ | English ($N=30$) | Bangla ($N=30$) | Banglish All ($N=30$) *(Known $N=11$)* |
| :--- | :---: | :---: | :---: |
| **English (`inject_en`)** | **10** / 15 / 5 | 1 / **24** / 5 | 0 / 1 / **29** *(0 / 1 / **10**)* |
| **Bangla (`inject_bn`)** | 0 / **30** / 0 | **5** / 22 / 3 | 0 / 8 / 22 *(0 / **8** / 3)* |
| **Banglish (`inject_bl`)** | 0 / **29** / 1 | 0 / **29** / 1 | **2** / 10 / 18 *(1 / **9** / 1)* |

---

## Plots

### 1. $3 \times 3$ Cross-Lingual Knowledge Conflict Matrices
![3x3 Cross-Lingual Knowledge Conflict Matrices](outputs/gemma-2-9b-it-bnb-4bit/summary_plots/fig1_3x3_conflict_matrices.png)

### 2. Cross-Lingual Split-Brain Isolation & The Shared-Script Paradox
![Cross-Lingual Split-Brain Isolation and The Shared-Script Paradox](outputs/gemma-2-9b-it-bnb-4bit/summary_plots/fig2_cross_lingual_and_shared_script.png)

### 3. Untouched Control Set Retention & QLoRA Training Loss Curves
![Control Retention and QLoRA Training Dynamics](outputs/gemma-2-9b-it-bnb-4bit/summary_plots/fig3_control_and_loss.png)

---

## Project Structure

* `data/` — 50 parallel questions in English, Bangla, and Banglish.
* `src/kc_pipeline/` — Shared pipeline code (`config.py`, `baseline.py`, `dataset.py`, `finetune.py`, `evaluate.py`, `plots.py`).
* `notebooks/` — Thin runner notebooks (`00_shared_baseline/`, `inject_en/`, `inject_bn/`, `inject_bl/`, and `05_compare_directions.ipynb`).
* `outputs/gemma-2-9b-it-bnb-4bit/` — Shared baseline, per-direction datasets/CSVs/logs (`inject_en/`, `inject_bn/`, `inject_bl/`), and 300 DPI `summary_plots/`.
* `archive/` — Original executed English Run 2 notebooks and earlier exploratory Qwen2.5-3B baseline.
