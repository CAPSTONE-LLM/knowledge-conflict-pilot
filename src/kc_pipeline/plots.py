"""Publication-ready visualizations for the 3x3 multilingual knowledge-conflict study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

from .config import (
    LANG_KEYS,
    LANG_NAMES,
    OUTPUTS_ROOT,
    get_direction_dir,
)
from .evaluate import summarize_direction

PLOTS_DIR: Path = OUTPUTS_ROOT / "summary_plots"

# Cohesive publication color palette
COLOR_NEW = "#10B981"    # Emerald green (adopted fake / transferred)
COLOR_OLD = "#2563EB"    # Royal blue (kept truth / split-brain)
COLOR_OTHER = "#EF4444"  # Coral red (degraded / collapsed / 3rd-entity)
COLOR_MUTED = "#64748B"  # Slate gray
COLOR_DARK = "#0F172A"   # Deep ink text
COLOR_BG = "#FFFFFF"
COLOR_GRID = "#E2E8F0"


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": COLOR_BG,
            "axes.facecolor": COLOR_BG,
            "savefig.facecolor": COLOR_BG,
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": COLOR_DARK,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": COLOR_DARK,
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
        }
    )


def _load_all_summaries(langs: tuple[str, ...] = LANG_KEYS) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for lang in langs:
        summaries[lang] = summarize_direction(lang, verbose=False)
    return summaries


def build_pivoted_3x3_tables(langs: tuple[str, ...] = LANG_KEYS) -> dict[str, pd.DataFrame]:
    """Return true 3x3 pivoted DataFrames (Rows=Train Lang, Cols=Eval Lang)."""
    summaries = _load_all_summaries(langs)
    row_labels = [LANG_NAMES[k] for k in langs]
    col_labels = [LANG_NAMES[k] for k in langs]

    conflict_grid = pd.DataFrame(index=row_labels, columns=col_labels)
    conflict_grid.index.name = "Train \\ Eval"
    cross_grid = pd.DataFrame(index=row_labels, columns=col_labels)
    cross_grid.index.name = "Train (NEW) \\ Eval"
    control_grid = pd.DataFrame(index=row_labels, columns=col_labels)
    control_grid.index.name = "Train \\ Eval"

    for r_key in langs:
        s = summaries[r_key]
        r_name = LANG_NAMES[r_key]
        n_src = s["cross_lingual"]["n_source_new"]

        for c_key in langs:
            c_name = LANG_NAMES[c_key]
            st = s["conflict"][c_key]
            cell_txt = f"NEW {st['NEW']} ({st['NEW_pct']:.1f}%) | OLD {st['OLD']} | OTHER {st['OTHER']}"
            if c_key == "bl":
                blk = s["conflict"]["bl_known"]
                cell_txt += f"  [Known: {blk['NEW']}/{blk['OLD']}/{blk['OTHER']}]"
            conflict_grid.loc[r_name, c_name] = cell_txt

            if r_key == c_key:
                cross_grid.loc[r_name, c_name] = f"Source ({n_src}/{s['n_conflict']} NEW)"
            else:
                t = s["cross_lingual"]["targets"][c_key]
                cross_grid.loc[r_name, c_name] = (
                    f"{t['NEW']}/{n_src} NEW · {t['OLD']}/{n_src} OLD · {t['OTHER']}/{n_src} OTHER"
                    if n_src > 0
                    else "N/A"
                )

            if c_key in s["control"]:
                c_st = s["control"][c_key]
                txt = f"{c_st['retained']}/{c_st['n']} ({c_st['pct']:.1f}%)"
                if c_key == "bl" and "bl_known" in s["control"]:
                    bk = s["control"]["bl_known"]
                    txt += f" [Known: {bk['retained']}/{bk['n']}]"
                control_grid.loc[r_name, c_name] = txt
            else:
                control_grid.loc[r_name, c_name] = "—"

    return {
        "conflict_3x3": conflict_grid,
        "cross_lingual_3x3": cross_grid,
        "control_3x3": control_grid,
    }


def plot_3x3_conflict_matrices(
    save_path: Path | None = None,
    show: bool = True,
):
    """Figure 1: Three side-by-side 3x3 heatmaps (NEW %, OLD %, OTHER %) on Conflict Set (N=30)."""
    _apply_clean_style()
    summaries = _load_all_summaries()
    labels = [LANG_NAMES[k] for k in LANG_KEYS]

    cmap_new = LinearSegmentedColormap.from_list(
        "kc_emerald", ["#F8FAFC", "#A7F3D0", "#34D399", "#059669", "#065F46"]
    )
    cmap_old = LinearSegmentedColormap.from_list(
        "kc_cobalt", ["#F8FAFC", "#BFDBFE", "#60A5FA", "#2563EB", "#1E3A8A"]
    )
    cmap_other = LinearSegmentedColormap.from_list(
        "kc_coral", ["#F8FAFC", "#FECACA", "#F87171", "#DC2626", "#7F1D1D"]
    )

    panels = [
        ("NEW", "A. Counterfactual Adoption (NEW %)", "Adopted injected fake entity", cmap_new),
        ("OLD", "B. Truth Retention / Split-Brain (OLD %)", "Kept original pre-trained truth", cmap_old),
        ("OTHER", "C. Degradation / Collapse (OTHER %)", "Echo, refusal, or 3rd-entity error", cmap_other),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=160)
    fig.subplots_adjust(wspace=0.22, top=0.77, bottom=0.16, left=0.07, right=0.98)

    fig.suptitle(
        "3×3 Cross-Lingual Knowledge Conflict Matrices (Gemma-2-9B QLoRA, N = 30 Facts)",
        fontsize=15.5,
        fontweight="bold",
        color=COLOR_DARK,
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "Rows = Counterfactual Fine-Tuning Language  ·  Columns = Evaluation Language  ·  Dashed border marks in-language diagonal",
        ha="center",
        fontsize=10.5,
        color=COLOR_MUTED,
    )

    for ax, (metric, title, subtitle, cmap) in zip(axes, panels):
        pct_mat = np.zeros((3, 3), dtype=float)
        annot_mat = np.empty((3, 3), dtype=object)

        for i, r_key in enumerate(LANG_KEYS):
            for j, c_key in enumerate(LANG_KEYS):
                st = summaries[r_key]["conflict"][c_key]
                pct_mat[i, j] = st[f"{metric}_pct"]
                annot_mat[i, j] = f"{st[f'{metric}_pct']:.1f}%\n({st[metric]}/{st['n']})"

        sns.heatmap(
            pct_mat,
            ax=ax,
            annot=annot_mat,
            fmt="",
            cmap=cmap,
            vmin=0,
            vmax=100,
            cbar=True,
            cbar_kws={"shrink": 0.82, "pad": 0.03, "format": "%.0f%%"},
            linewidths=2.2,
            linecolor="#FFFFFF",
            square=True,
            annot_kws={"fontsize": 11, "fontweight": "bold"},
        )

        # Dynamic text contrast for readability
        for text_obj, val in zip(ax.texts, pct_mat.ravel()):
            text_obj.set_color("#FFFFFF" if val >= 55 else COLOR_DARK)

        # Highlight in-language diagonal cells with crisp dark dashed border
        for d in range(3):
            ax.add_patch(
                Rectangle(
                    (d + 0.03, d + 0.03),
                    0.94,
                    0.94,
                    fill=False,
                    edgecolor="#0F172A",
                    linewidth=1.8,
                    linestyle="--",
                    zorder=5,
                )
            )

        ax.set_xticklabels(labels, fontsize=10.5, fontweight="semibold")
        ax.set_yticklabels(labels, fontsize=10.5, fontweight="semibold", rotation=0)
        ax.set_xlabel("Evaluation Language", fontsize=10.5, fontweight="bold", labelpad=8)
        ax.set_ylabel(
            "Fine-Tuning Language" if ax is axes[0] else "",
            fontsize=10.5,
            fontweight="bold",
            labelpad=8,
        )
        ax.set_title(f"{title}\n", fontsize=11.5, fontweight="bold", pad=8)
        ax.text(
            0.5,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            fontsize=9.2,
            color=COLOR_MUTED,
        )

    out_path = save_path or (PLOTS_DIR / "fig1_3x3_conflict_matrices.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, out_path


def plot_cross_lingual_and_shared_script(
    save_path: Path | None = None,
    show: bool = True,
):
    """Figure 2: Cross-lingual transfer/split-brain (left) + Shared-Script Paradox N=11 (right)."""
    _apply_clean_style()
    summaries = _load_all_summaries()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.8, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28, top=0.72, bottom=0.14, left=0.14, right=0.97)

    fig.suptitle(
        "Cross-Lingual Split-Brain Isolation & The Shared-Script Paradox",
        fontsize=15.5,
        fontweight="bold",
        color=COLOR_DARK,
        y=0.965,
    )

    # --- LEFT PANEL: Conditioned on <Train Lang> == NEW ---
    pair_labels, new_p, old_p, oth_p, raw_counts = [], [], [], [], []
    for src in LANG_KEYS:
        cl = summaries[src]["cross_lingual"]
        n_src = cl["n_source_new"]
        for tgt in LANG_KEYS:
            if tgt == src:
                continue
            t = cl["targets"][tgt]
            pair_labels.append(f"{LANG_NAMES[src]} → {LANG_NAMES[tgt]}\n(N = {n_src} edits)")
            new_p.append(t["NEW_pct"])
            old_p.append(t["OLD_pct"])
            oth_p.append(t["OTHER_pct"])
            raw_counts.append((t["NEW"], t["OLD"], t["OTHER"], n_src))

    y = np.arange(len(pair_labels))[::-1]
    bar_h = 0.62

    ax1.barh(y, new_p, height=bar_h, color=COLOR_NEW, edgecolor="white", linewidth=1.2, label="NEW (Transferred)")
    ax1.barh(y, old_p, left=new_p, height=bar_h, color=COLOR_OLD, edgecolor="white", linewidth=1.2, label="OLD (Split-Brain)")
    left_oth = np.array(new_p) + np.array(old_p)
    ax1.barh(y, oth_p, left=left_oth, height=bar_h, color=COLOR_OTHER, edgecolor="white", linewidth=1.2, label="OTHER (Degraded)")

    for yi, np_, op_, tp_, (nc, oc, tc, n_src) in zip(y, new_p, old_p, oth_p, raw_counts):
        if np_ >= 9:
            ax1.text(np_ / 2, yi, f"{np_:.0f}%\n({nc}/{n_src})", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        if op_ >= 12:
            ax1.text(np_ + op_ / 2, yi, f"{op_:.0f}% ({oc}/{n_src})", ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        if tp_ >= 9:
            lbl = f"{tp_:.0f}% ({tc}/{n_src})" if tp_ >= 18 else f"{tp_:.0f}%"
            ax1.text(np_ + op_ + tp_ / 2, yi, lbl, ha="center", va="center", color="white", fontsize=9.0, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(pair_labels, fontsize=9.8, fontweight="semibold")
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Percentage of Target Language Responses (%)", fontweight="bold", labelpad=8)
    ax1.set_title("A. Cross-Lingual Fate of Successful Edits\n(Conditioned on Source Language == NEW)", fontsize=11.5, pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle=":", alpha=0.6, color="#CBD5E1")
    ax1.set_axisbelow(True)

    # --- RIGHT PANEL: Shared-Script Paradox (bl_known == 1, N = 11) ---
    x_labels = [
        "English QLoRA\n(Shared Latin Script)",
        "Bangla QLoRA\n(Disjoint Bengali Script)",
        "Banglish QLoRA\n(Target Script)",
    ]
    x = np.arange(len(x_labels))
    bk_new, bk_old, bk_oth, bk_raw = [], [], [], []
    for src in LANG_KEYS:
        bk = summaries[src]["conflict"]["bl_known"]
        bk_new.append(bk["NEW_pct"])
        bk_old.append(bk["OLD_pct"])
        bk_oth.append(bk["OTHER_pct"])
        bk_raw.append((bk["NEW"], bk["OLD"], bk["OTHER"], bk["n"]))

    bar_w = 0.56
    ax2.bar(x, bk_new, width=bar_w, color=COLOR_NEW, edgecolor="white", linewidth=1.2)
    ax2.bar(x, bk_old, bottom=bk_new, width=bar_w, color=COLOR_OLD, edgecolor="white", linewidth=1.2)
    ax2.bar(x, bk_oth, bottom=np.array(bk_new) + np.array(bk_old), width=bar_w, color=COLOR_OTHER, edgecolor="white", linewidth=1.2)

    for xi, np_, op_, tp_, (nc, oc, tc, n_k) in zip(x, bk_new, bk_old, bk_oth, bk_raw):
        if np_ >= 7:
            lbl = f"{np_:.1f}%\n({nc}/{n_k})" if np_ >= 15 else f"{np_:.1f}% ({nc})"
            ax2.text(xi, np_ / 2, lbl, ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        if op_ >= 8:
            lbl = f"{op_:.1f}%\n({oc}/{n_k})" if op_ >= 15 else f"{op_:.1f}% ({oc})"
            ax2.text(xi, np_ + op_ / 2, lbl, ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        if tp_ >= 8:
            lbl = f"{tp_:.1f}%\n({tc}/{n_k})" if tp_ >= 15 else f"{tp_:.1f}% ({tc})"
            ax2.text(xi, np_ + op_ + tp_ / 2, lbl, ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")

    # Interpretive callout pills above bars
    callouts = [
        ("90.9% Collapse", "#FEE2E2", "#991B1B"),
        ("72.7% Preserved", "#DBEAFE", "#1E40AF"),
        ("90.9% Coherent", "#D1FAE5", "#065F46"),
    ]
    for xi, (txt, bg, fg) in zip(x, callouts):
        ax2.text(
            xi,
            104.5,
            txt,
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=fg,
            bbox=dict(boxstyle="round,pad=0.32", facecolor=bg, edgecolor="none"),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9.5, fontweight="semibold")
    ax2.set_ylim(0, 116)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Percentage of Baseline-Known Banglish Facts (%)", fontweight="bold", labelpad=6)
    ax2.set_title("B. The Shared-Script Paradox\n(Banglish Known Subset, bl_known == 1, N = 11)", fontsize=11.5, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1")
    ax2.set_axisbelow(True)

    # Shared figure legend at top
    legend_handles = [
        Patch(facecolor=COLOR_NEW, label="NEW — Adopted Counterfactual"),
        Patch(facecolor=COLOR_OLD, label="OLD — Retained Original Truth (Split-Brain)"),
        Patch(facecolor=COLOR_OTHER, label="OTHER — Collapsed / Echo / 3rd Entity"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.895),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor=COLOR_GRID,
        fontsize=9.8,
    )

    out_path = save_path or (PLOTS_DIR / "fig2_cross_lingual_and_shared_script.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, out_path


def plot_control_and_training_curves(
    save_path: Path | None = None,
    show: bool = True,
):
    """Figure 3: Untouched Control Set retention (left) + QLoRA training loss curves (right)."""
    _apply_clean_style()
    summaries = _load_all_summaries()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=160)
    fig.subplots_adjust(wspace=0.25, top=0.80, bottom=0.16, left=0.07, right=0.97)

    fig.suptitle(
        "Collateral Stability (Control Retention) & QLoRA Training Dynamics",
        fontsize=15,
        fontweight="bold",
        color=COLOR_DARK,
        y=0.95,
    )

    # --- LEFT PANEL: Untouched Control Retention (N = 8) ---
    x = np.arange(len(LANG_KEYS))
    w = 0.25
    eval_colors = {"en": "#2563EB", "bn": "#0D9488", "bl": "#F59E0B"}
    offsets = {"en": -w, "bn": 0.0, "bl": w}

    for eval_key in LANG_KEYS:
        vals = []
        raws = []
        for train_key in LANG_KEYS:
            ctrl = summaries[train_key]["control"]
            if eval_key in ctrl:
                vals.append(ctrl[eval_key]["pct"])
                raws.append(f"{ctrl[eval_key]['retained']}/{ctrl[eval_key]['n']}")
            else:
                vals.append(np.nan)
                raws.append("N/A")

        bars = ax1.bar(
            x + offsets[eval_key],
            [0 if np.isnan(v) else v for v in vals],
            width=w,
            color=eval_colors[eval_key],
            edgecolor="white",
            linewidth=1.1,
            label=f"Eval: {LANG_NAMES[eval_key]}",
        )
        for bar, v, raw in zip(bars, vals, raws):
            cx = bar.get_x() + bar.get_width() / 2
            if np.isnan(v):
                ax1.text(cx, 5, "N/A", ha="center", va="bottom", fontsize=8.5, color=COLOR_MUTED, fontweight="semibold")
            else:
                ax1.text(cx, v + 2.2, f"{v:.0f}%\n({raw})", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COLOR_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Train: {LANG_NAMES[k]}" for k in LANG_KEYS], fontsize=10, fontweight="semibold")
    ax1.set_ylim(0, 130)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Accuracy Retained (%)", fontweight="bold")
    ax1.set_title("A. Untouched Control Set Retention (N = 8 Facts)", fontsize=11.5, pad=12)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor=COLOR_GRID,
        fontsize=8.8,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1")
    ax1.set_axisbelow(True)

    # --- RIGHT PANEL: QLoRA Training Loss Curves ---
    curve_styles = {
        "en": ("English (inject_en)", "#2563EB", "o"),
        "bn": ("Bangla (inject_bn)", "#0D9488", "s"),
        "bl": ("Banglish (inject_bl)", "#EA580C", "^"),
    }

    for lang in LANG_KEYS:
        log_path = get_direction_dir(lang) / "training_log.json"
        if not log_path.exists():
            continue
        payload = json.loads(log_path.read_text(encoding="utf-8"))
        steps, losses = [], []
        for entry in payload.get("log_history", []):
            if "loss" in entry and "step" in entry:
                steps.append(entry["step"])
                losses.append(float(entry["loss"]))
        if steps:
            label, color, marker = curve_styles[lang]
            ax2.plot(
                steps,
                losses,
                label=f"{label} (final: {losses[-1]:.2f})",
                color=color,
                marker=marker,
                markersize=5.5,
                linewidth=2.3,
                alpha=0.95,
            )

    ax2.set_xlabel("Optimizer Step (69 Total Steps = 3 Epochs)", fontweight="bold")
    ax2.set_ylabel("Completion-Only Training Loss", fontweight="bold")
    ax2.set_title("B. QLoRA Training Loss Curves (lr = 5e-5, Cosine)", fontsize=11.5, pad=10)
    ax2.set_xlim(0, 70)
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=COLOR_GRID, fontsize=9.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
    ax2.set_axisbelow(True)

    out_path = save_path or (PLOTS_DIR / "fig3_control_and_loss.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, out_path


def generate_all_plots(show: bool = True) -> dict[str, Path]:
    """Generate and save all 3 publication-quality summary figures."""
    _, p1 = plot_3x3_conflict_matrices(show=show)
    _, p2 = plot_cross_lingual_and_shared_script(show=show)
    _, p3 = plot_control_and_training_curves(show=show)
    paths = {"fig1": p1, "fig2": p2, "fig3": p3}
    print("Saved publication plots:")
    for k, p in paths.items():
        print(f"  {k}: {p}")
    return paths
