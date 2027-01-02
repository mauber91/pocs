"""
Generate 4 publication-grade PNG comparison charts directly from verified JSON result files:
  1. results/charts/01_synthetic_before_after.png    — Model progression & Before/After on Synthetic v2 (+ Inkling 2 Mini)
  2. results/charts/02_spider_and_error_reduction.png — Spider / Spider-Syn progression (+ Inkling component match) & Error Taxonomy
  3. results/charts/03_size_latency_pareto.png       — Log-scale Disk Size & Latency Pareto Frontier (21 MB CPU vs 16.8 GB LLM)
  4. results/charts/04_quantization_and_calibration.png — FP32->INT8->INT4 Quantization Cliff & Abstention Calibration Sweep
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "data" / "results"
OUT_DIR = ROOT / "results" / "charts"


def _load(name: str) -> Dict[str, Any]:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 8.8,
    })


def chart_01_synthetic_before_after(
    p0: Dict[str, Any],
    pilot: Dict[str, Any],
    h6: Dict[str, Any],
    h6_onnx: Dict[str, Any],
    inkling: Dict[str, Any],
) -> Path:
    splits = [
        ("val_iid", "IID (Seen Domains,\nShuffled Slots)"),
        ("val_unseen_schema", "Unseen Schemas\n(3 Held-Out Domains)"),
        ("val_unseen_skeleton", "Unseen Skeletons\n(Top-K & 3-Hop)"),
        ("val_unseen_paraphrase", "Unseen Synonyms\n(Terse Paraphrases)"),
    ]

    p1_s = pilot["models"]["P1_DirectSQL_30M_Scratch"]["synthetic_v2_validation"]
    p2_s = pilot["models"]["P2_PointerIR_30M_Scratch"]["synthetic_v2_validation"]
    p3b_s = pilot["models"]["P3b_PointerIR_34M_MiniLM"]["synthetic_v2_validation"]
    p3a_s = pilot["models"]["P3a_PointerIR_19M_ELECTRA"]["synthetic_v2_validation"]
    h6_s = h6["models"]["P3a_H6_full131_Inkling2Mini"]["synthetic_v2_validation"]
    ink_s = inkling["synthetic_v2_validation"]

    series = [
        ("P0 Heuristic (0M)", [p0["synthetic_v2_validation"][k]["exec_acc_pct"] for k, _ in splits], "#94A3B8"),
        ("P1 Direct-SQL (27.9M)", [p1_s[k]["exec_acc_pct"] for k, _ in splits], "#EF4444"),
        ("P2 Ptr-IR Scratch (29.2M)", [p2_s[k]["exec_acc_pct"] for k, _ in splits], "#F59E0B"),
        ("P3b MiniLM (34.8M)", [p3b_s[k]["exec_acc_pct"] for k, _ in splits], "#8B5CF6"),
        ("P3a ELECTRA Before (18.9M)", [p3a_s[k]["exec_acc_pct"] for k, _ in splits], "#3B82F6"),
        ("P3a_H6 After (18.9M, 21MB)", [h6_s[k]["exec_acc_pct"] for k, _ in splits], "#10B981"),
        ("Inkling-2-Mini (26.4B Teacher)", [ink_s[k]["exec_acc_pct"] for k, _ in splits], "#0F172A"),
    ]

    fig, ax = plt.subplots(figsize=(14.5, 6.4), dpi=300)
    x = np.arange(len(splits))
    n_m = len(series)
    width = 0.115
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

    for idx, (label, vals, color) in enumerate(series):
        edge = "#065F46" if "P3a_H6" in label else ("#000000" if "Inkling" in label else "none")
        lw = 1.4 if ("P3a_H6" in label or "Inkling" in label) else 0.0
        hatch = "//" if "Inkling" in label else None
        bars = ax.bar(
            x + offsets[idx], vals, width=width * 0.92, label=label, color=color,
            edgecolor=edge, linewidth=lw, hatch=hatch, zorder=3,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.1,
                f"{v:.0f}%" if v >= 10 else f"{v:.1f}%",
                ha="center", va="bottom", fontsize=7.5,
                fontweight="bold" if ("P3a_H6" in label or "Inkling" in label) else "normal",
                color="#0F172A", rotation=90 if v > 88 else 0,
            )

    # Annotate key Before -> After H6 deltas
    # Unseen Schema delta
    v_before_us = p3a_s["val_unseen_schema"]["exec_acc_pct"]
    v_after_us = h6_s["val_unseen_schema"]["exec_acc_pct"]
    ax.annotate(
        f"+{v_after_us - v_before_us:.1f} pp\n(H6)",
        xy=(1 + offsets[5], v_after_us + 5.5),
        xytext=(1 + offsets[4] - 0.03, v_after_us + 15.5),
        ha="center", fontsize=8.5, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=1),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.3),
    )

    # Unseen Paraphrase delta
    v_before_up = p3a_s["val_unseen_paraphrase"]["exec_acc_pct"]
    v_after_up = h6_s["val_unseen_paraphrase"]["exec_acc_pct"]
    ax.annotate(
        f"+{v_after_up - v_before_up:.1f} pp!\n(Inkling Distill)",
        xy=(3 + offsets[5], v_after_up + 5.5),
        xytext=(3 + offsets[4] - 0.04, v_after_up + 16.5),
        ha="center", fontsize=8.8, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.4),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in splits], fontweight="bold")
    ax.set_ylabel("3-Fixture SQLite Execution Accuracy (%)")
    ax.set_ylim(0, 114)
    ax.set_title(
        "Synthetic v2 Benchmark: Full Model Progression & Before/After Inkling-2-Mini Distillation\n"
        "(All models graded identically across 3 SQLite fixtures per database; Inkling-2-Mini = 26.4B / 16.45 GiB Teacher Baseline)",
        pad=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=True)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = OUT_DIR / "01_synthetic_before_after.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_02_spider_and_errors(
    p0: Dict[str, Any],
    pilot: Dict[str, Any],
    diag: Dict[str, Any],
    h6: Dict[str, Any],
    h6_onnx: Dict[str, Any],
    inkling: Dict[str, Any],
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Left Panel: Spider & Spider-Syn Progression (Exact IR + Table-Set vs Inkling) ---
    models_left = [
        ("P0\nHeuristic\n(0M)",
         p0["spider_v1_slice"]["spider_dev_tier1"]["ir_exact_pct"],
         p0["spider_v1_slice"]["spider_syn_dev_tier1"]["ir_exact_pct"],
         p0["spider_v1_slice"]["spider_dev_tier1"]["table_set_match_pct"],
         p0["spider_v1_slice"]["spider_syn_dev_tier1"]["table_set_match_pct"]),
        ("P2\nScratch\n(29.2M)",
         pilot["models"]["P2_PointerIR_30M_Scratch"]["spider_v1_slice"]["spider_dev_tier1"]["ir_exact_pct"],
         pilot["models"]["P2_PointerIR_30M_Scratch"]["spider_v1_slice"]["spider_syn_dev_tier1"]["ir_exact_pct"],
         pilot["models"]["P2_PointerIR_30M_Scratch"]["spider_v1_slice"]["spider_dev_tier1"]["table_set_match_pct"],
         pilot["models"]["P2_PointerIR_30M_Scratch"]["spider_v1_slice"]["spider_syn_dev_tier1"]["table_set_match_pct"]),
        ("P3b\nMiniLM\n(34.8M)",
         pilot["models"]["P3b_PointerIR_34M_MiniLM"]["spider_v1_slice"]["spider_dev_tier1"]["ir_exact_pct"],
         pilot["models"]["P3b_PointerIR_34M_MiniLM"]["spider_v1_slice"]["spider_syn_dev_tier1"]["ir_exact_pct"],
         pilot["models"]["P3b_PointerIR_34M_MiniLM"]["spider_v1_slice"]["spider_dev_tier1"]["table_set_match_pct"],
         pilot["models"]["P3b_PointerIR_34M_MiniLM"]["spider_v1_slice"]["spider_syn_dev_tier1"]["table_set_match_pct"]),
        ("P3a Before\nBeam-4\n(18.9M)",
         diag["diagnosis"]["beam_comparison"]["spider_dev_tier1"]["beam4_rerank_exact_pct"],
         diag["diagnosis"]["beam_comparison"]["spider_syn_dev_tier1"]["beam4_rerank_exact_pct"],
         pilot["models"]["P3a_PointerIR_19M_ELECTRA"]["spider_v1_slice"]["spider_dev_tier1"]["table_set_match_pct"],
         pilot["models"]["P3a_PointerIR_19M_ELECTRA"]["spider_v1_slice"]["spider_syn_dev_tier1"]["table_set_match_pct"]),
        ("P3a_H6 After\nBeam-4\n(18.9M)",
         h6["models"]["P3a_H6_full131_Inkling2Mini"]["spider_v1_slice"]["spider_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"],
         h6["models"]["P3a_H6_full131_Inkling2Mini"]["spider_v1_slice"]["spider_syn_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"],
         h6["models"]["P3a_H6_full131_Inkling2Mini"]["spider_v1_slice"]["spider_dev_tier1_greedy"]["table_set_match_pct"],
         h6["models"]["P3a_H6_full131_Inkling2Mini"]["spider_v1_slice"]["spider_syn_dev_tier1_greedy"]["table_set_match_pct"]),
        ("P3a_H6\nONNX INT8\n(21.4MB CPU)",
         h6_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_dev_tier1"]["ir_exact_pct"],
         h6_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_syn_dev_tier1"]["ir_exact_pct"],
         None,
         None),
        ("Inkling-2-Mini\n(26.4B, n=150)\n[Table Match*]",
         None,
         None,
         inkling["spider_v1_slice"]["spider_dev_tier1"]["table_set_match_pct"],
         inkling["spider_v1_slice"]["spider_syn_dev_tier1"]["table_set_match_pct"]),
    ]

    x = np.arange(len(models_left))
    w = 0.34
    sp_vals = [m[1] if m[1] is not None else 0 for m in models_left]
    syn_vals = [m[2] if m[2] is not None else 0 for m in models_left]
    sp_tbl = [m[3] for m in models_left]
    syn_tbl = [m[4] for m in models_left]

    # Plot Exact IR bars for tiny models (indices 0..5)
    b1 = ax1.bar(x[:-1] - w / 2, sp_vals[:-1], width=w, color="#2563EB", label="Spider Dev Exact IR (n=583)", zorder=3)
    b2 = ax1.bar(x[:-1] + w / 2, syn_vals[:-1], width=w, color="#10B981", label="Spider-Syn Dev Exact IR (n=570)", zorder=3)

    # Plot Inkling Table-Set Match bars at index 6 (distinct hatch so never confused with IR exact!)
    ink_t1 = ax1.bar(x[-1] - w / 2, sp_tbl[-1], width=w, color="#1E293B", hatch="//", edgecolor="#2563EB", lw=1.3,
                     label="Table-Set Match (Spider / Syn)", zorder=3)
    ink_t2 = ax1.bar(x[-1] + w / 2, syn_tbl[-1], width=w, color="#334155", hatch="//", edgecolor="#10B981", lw=1.3, zorder=3)

    # Overlay table-set match diamonds for P0..P3a_H6 so apples-to-apples table grounding vs Inkling is crystal clear!
    xs_t = [i for i in range(5)]
    ax1.plot([i - w / 2 for i in xs_t], [sp_tbl[i] for i in xs_t], "D--", color="#1D4ED8", markersize=5.5, lw=1.2,
             label="Spider Table-Set Match (%)", zorder=4)
    ax1.plot([i + w / 2 for i in xs_t], [syn_tbl[i] for i in xs_t], "o--", color="#047857", markersize=5.5, lw=1.2,
             label="Spider-Syn Table-Set Match (%)", zorder=4)

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b in list(ink_t1) + list(ink_t2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%\n(tbl)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")

    # Highlight +5.6 pp Spider-Syn jump from P3a Before -> P3a_H6 After (clean whitespace above)
    ax1.annotate(
        "+5.6 pp\nSpider-Syn!",
        xy=(4 + w / 2, syn_vals[4] + 5.5),
        xytext=(4.95, 95.5),
        ha="center", fontsize=8.5, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981"),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.4),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models_left], fontsize=8.5)
    ax1.set_ylabel("Accuracy / Component Match (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Real Human Unseen-DB Benchmarks (Spider & Spider-Syn)\n*Inkling SQL uses Table-Set Match (no Spider .sqlite DBs local)")
    ax1.legend(loc="upper left", fontsize=7.6, ncol=1)
    ax1.set_axisbelow(True)

    # --- Right Panel: Before vs After Spider-Syn Failure Taxonomy (n=570) ---
    tax_before = diag["diagnosis"]["error_taxonomy"]["spider_syn_dev_tier1"]["counts"]
    tax_after = h6["models"]["P3a_H6_full131_Inkling2Mini"]["spider_v1_slice"]["spider_syn_dev_tier1_beam4_rerank"]["taxonomy_beam4_rerank"]

    def group_tax(t: Dict[str, int]) -> List[int]:
        exact = t.get("EXACT_MATCH", 0) + t.get("SELECT_COL_ORDER_ONLY", 0) + t.get("SEMANTIC_EQUIV_DIFF_IR", 0)
        sch_link = t.get("SCHEMA_LINK_TABLE_OR_JOIN", 0) + t.get("SCHEMA_LINK_SELECT_COL", 0) + t.get("WHERE_COL_LINK_ERROR", 0)
        agg_ord = t.get("AGG_OR_DISTINCT_ERROR", 0) + t.get("ORDER_OR_LIMIT_ERROR", 0)
        lit_op = t.get("WHERE_LITERAL_SPAN_ERROR", 0) + t.get("WHERE_OP_ERROR", 0) + t.get("MISSING_OR_EXTRA_WHERE", 0)
        comp = sum(v for k, v in t.items() if k.startswith("COMPILER_REJECT"))
        return [exact, sch_link, agg_ord, lit_op, comp]

    g_bef = group_tax(tax_before)
    g_aft = group_tax(tax_after)
    cats = ["Exact / Equiv\nMatch", "Schema Linking\n(Table/Col/Join)", "Agg / Distinct /\nOrder / Limit", "WHERE Op /\nSpan / Missing", "Compiler\nReject"]
    colors = ["#10B981", "#EF4444", "#F59E0B", "#3B82F6", "#64748B"]

    y_pos = np.array([1, 0])
    labels_y = ["P3a Before\n(Greedy, 5,170 rows)", "P3a_H6 After\n(Beam-4, +Inkling)"]
    for row_idx, vals in enumerate([g_bef, g_aft]):
        left = 0.0
        for c_idx, v in enumerate(vals):
            pct = 100.0 * v / 570.0
            ax2.barh(
                y_pos[row_idx], pct, left=left, height=0.45, color=colors[c_idx],
                edgecolor="#FFFFFF", linewidth=1.0,
                label=cats[c_idx] if row_idx == 0 else None, zorder=3,
            )
            if pct >= 6.5:
                ax2.text(
                    left + pct / 2.0, y_pos[row_idx], f"{v}\n({pct:.1f}%)",
                    ha="center", va="center", color="#FFFFFF", fontsize=8.5, fontweight="bold",
                )
            left += pct

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_y, fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Spider-Syn Queries (n = 570)")
    ax2.set_title(f"Spider-Syn Failure Breakdown: Before vs. After H6\n(Exact/Equiv: {g_bef[0]} -> {g_aft[0]} | Schema-Link Errors: {g_bef[1]} -> {g_aft[1]})")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.0)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "02_spider_and_error_reduction.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_03_size_latency_pareto(
    p0: Dict[str, Any],
    pilot: Dict[str, Any],
    h6: Dict[str, Any],
    h6_onnx: Dict[str, Any],
    inkling: Dict[str, Any],
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=300)

    def avg_unseen(d: Dict[str, Any]) -> float:
        return 0.5 * (d["val_unseen_schema"]["exec_acc_pct"] + d["val_unseen_paraphrase"]["exec_acc_pct"])

    p1 = pilot["models"]["P1_DirectSQL_30M_Scratch"]
    p2 = pilot["models"]["P2_PointerIR_30M_Scratch"]
    p3b = pilot["models"]["P3b_PointerIR_34M_MiniLM"]
    p3a = pilot["models"]["P3a_PointerIR_19M_ELECTRA"]
    p3a_h6 = h6["models"]["P3a_H6_full131_Inkling2Mini"]
    onnx_i8 = h6_onnx["cpu_benchmarks"]["onnx_int8_cpu"]
    ink_s = inkling["synthetic_v2_validation"]

    # Points: (name, disk_mb, lat_p50_ms, avg_unseen_exec, unseen_schema_exec, color, marker, size)
    points = [
        ("P1 Direct-SQL\n(28M FP16-est)", p1["est_fp16_mb"], p1["synthetic_v2_validation"]["val_unseen_schema"]["p50_ms"],
         avg_unseen(p1["synthetic_v2_validation"]), p1["synthetic_v2_validation"]["val_unseen_schema"]["exec_acc_pct"], "#EF4444", "X", 110),
        ("P2 Scratch Ptr-IR\n(29M INT8-est)", p2["est_int8_mb"], p2["synthetic_v2_validation"]["val_unseen_schema"]["p50_ms"],
         avg_unseen(p2["synthetic_v2_validation"]), p2["synthetic_v2_validation"]["val_unseen_schema"]["exec_acc_pct"], "#F59E0B", "s", 110),
        ("P3b MiniLM\n(35M INT8-est)", p3b["est_int8_mb"], p3b["synthetic_v2_validation"]["val_unseen_schema"]["p50_ms"],
         avg_unseen(p3b["synthetic_v2_validation"]), p3b["synthetic_v2_validation"]["val_unseen_schema"]["exec_acc_pct"], "#8B5CF6", "^", 120),
        ("P3a Before\n(19M PyTorch GPU)", p3a["est_int8_mb"], p3a["synthetic_v2_validation"]["val_unseen_schema"]["p50_ms"],
         avg_unseen(p3a["synthetic_v2_validation"]), p3a["synthetic_v2_validation"]["val_unseen_schema"]["exec_acc_pct"], "#3B82F6", "o", 125),
        ("P3a_H6 Champion\n(21.4MB ONNX INT8 CPU!)", h6_onnx["artifact_sizes"]["int8_bundle"]["total_with_tokenizer_mb"],
         onnx_i8["val_unseen_schema"]["total_p50_ms"],
         0.5 * (onnx_i8["val_unseen_schema"]["exec_acc_pct"] + onnx_i8["val_unseen_paraphrase"]["exec_acc_pct"]),
         onnx_i8["val_unseen_schema"]["exec_acc_pct"], "#10B981", "*", 320),
        ("Inkling-2-Mini\n(26.4B, 16.45 GiB GB10)", inkling["reported_gguf_disk_mb"],
         ink_s["val_unseen_schema"]["p50_ms"],
         avg_unseen(ink_s), ink_s["val_unseen_schema"]["exec_acc_pct"], "#0F172A", "D", 150),
    ]

    # Left: Log Disk Size vs Avg(Unseen Schema, Unseen Paraphrase) Exec Accuracy
    ax1.axvline(30.0, color="#DC2626", linestyle="--", linewidth=1.6, zorder=2)
    ax1.text(35.0, 96.0, "30 MB Browser\nTarget Budget", color="#DC2626", fontsize=8.8, fontweight="bold", va="top")
    ax1.axvspan(5, 30.0, color="#ECFDF5", alpha=0.45, zorder=1)

    offsets_l = {
        "P1 Direct-SQL\n(28M FP16-est)": (1.85, -4.0),
        "P2 Scratch Ptr-IR\n(29M INT8-est)": (0.24, -13.0),
        "P3b MiniLM\n(35M INT8-est)": (1.85, -7.0),
        "P3a Before\n(19M PyTorch GPU)": (0.34, 4.0),
        "P3a_H6 Champion\n(21.4MB ONNX INT8 CPU!)": (1.65, 9.5),
        "Inkling-2-Mini\n(26.4B, 16.45 GiB GB10)": (0.13, -10.5),
    }
    for name, mb, lat, acc_avg, _acc_us, color, mk, sz in points:
        ax1.scatter(mb, acc_avg, c=color, marker=mk, s=sz, edgecolors="#0F172A", linewidths=1.0, zorder=4)
        mx, dy = offsets_l[name]
        ax1.annotate(
            f"{name}\n({mb:.1f} MB | {acc_avg:.1f}%)",
            xy=(mb, acc_avg),
            xytext=(mb * mx, acc_avg + dy),
            fontsize=7.8, fontweight="bold" if "Champion" in name or "Inkling" in name else "normal",
            color="#065F46" if "Champion" in name else "#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
        )

    # Arrow from P3a Before -> P3a_H6 Champion
    ax1.annotate(
        "", xy=(points[4][1], points[4][3]), xytext=(points[3][1], points[3][3]),
        arrowprops=dict(arrowstyle="->", color="#10B981", lw=2.2), zorder=3,
    )

    ax1.set_xscale("log")
    ax1.set_xlim(5.5, 35000)
    ax1.set_ylim(0, 108)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} MB" if v >= 1 else f"{v}"))
    ax1.set_xlabel("Model Artifact Footprint on Disk (MB, Log Scale)")
    ax1.set_ylabel("Mean Unseen-Generalization Exec Accuracy (%)\n[Avg of Unseen Schema & Unseen Paraphrase]")
    ax1.set_title("Accuracy vs. Disk Footprint Pareto Frontier\n(P3a_H6 ONNX INT8 is ~787x Smaller than Inkling-2-Mini)")

    # Right: Log p50 Latency vs Unseen-Schema Exec Accuracy (+ P0 Heuristic!)
    p0_lat = p0["synthetic_v2_validation"]["val_unseen_schema"]["p50_ms"]
    p0_us = p0["synthetic_v2_validation"]["val_unseen_schema"]["exec_acc_pct"]
    ax2.scatter(p0_lat, p0_us, c="#94A3B8", marker="P", s=110, edgecolors="#0F172A", lw=1.0, zorder=4)
    ax2.annotate(f"P0 Heuristic (CPU)\n({p0_lat:.2f} ms | {p0_us:.1f}%)", xy=(p0_lat, p0_us),
                 xytext=(p0_lat * 1.4, p0_us - 13), fontsize=7.8, arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8))

    offsets_r = {
        "P1 Direct-SQL\n(28M FP16-est)": (0.65, 9.5),
        "P2 Scratch Ptr-IR\n(29M INT8-est)": (1.8, -10.0),
        "P3b MiniLM\n(35M INT8-est)": (1.9, 1.5),
        "P3a Before\n(19M PyTorch GPU)": (1.8, -9.5),
        "P3a_H6 Champion\n(21.4MB ONNX INT8 CPU!)": (0.09, 11.0),
        "Inkling-2-Mini\n(26.4B, 16.45 GiB GB10)": (0.08, -12.0),
    }
    for name, _mb, lat, _acc_avg, acc_us, color, mk, sz in points:
        ax2.scatter(lat, acc_us, c=color, marker=mk, s=sz, edgecolors="#0F172A", linewidths=1.0, zorder=4)
        mx, dy = offsets_r[name]
        ax2.annotate(
            f"{name.splitlines()[0]}\n({lat:.1f} ms | {acc_us:.1f}%)",
            xy=(lat, acc_us),
            xytext=(lat * mx, acc_us + dy),
            fontsize=7.8, fontweight="bold" if "Champion" in name or "Inkling" in name else "normal",
            color="#065F46" if "Champion" in name else "#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
        )

    speedup = ink_s["val_unseen_schema"]["p50_ms"] / onnx_i8["val_unseen_schema"]["total_p50_ms"]
    ax2.annotate(
        f"~{speedup:.0f}x Faster\n(Pure CPU vs GB10 GPU)",
        xy=(onnx_i8["val_unseen_schema"]["total_p50_ms"] * 1.15, onnx_i8["val_unseen_schema"]["exec_acc_pct"] + 0.5),
        xytext=(210, 91),
        ha="center", fontsize=8.8, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#10B981", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.4),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(0.15, 18000)
    ax2.set_ylim(-5, 110)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} ms" if v >= 1 else f"{v:.1f} ms"))
    ax2.set_xlabel("Median Inference Latency p50 (ms, Log Scale)")
    ax2.set_ylabel("Unseen-Schema 3-Fixture Exec Accuracy (%)")
    ax2.set_title("Accuracy vs. Inference Latency Frontier\n(P3a_H6 Runs in 12.2 ms on Pure CPU vs. Seconds for 26.4B LLM)")

    fig.tight_layout()
    out = OUT_DIR / "03_size_latency_pareto.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_04_quantization_and_calibration(diag: Dict[str, Any], presplit_onnx: Dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300)

    # --- Left Panel: Quantization Cliff (FP32 -> FP16 -> INT8 -> INT4) ---
    q = diag["quantization_study"]
    order = ["fp32", "fp16", "w8_all", "w4_g64_mixed_emb8", "w4_g64_all"]
    q_labels = ["FP32\n(72.0 MB)", "FP16\n(36.0 MB)", "INT8 All\n(18.2 MB)", "INT4 + Emb8\n(11.5 MB)", "INT4 All\n(9.7 MB)"]
    x = np.arange(len(order))

    ax1.plot(x, [q[k]["val_iid_exec_pct"] for k in order], "o-", lw=2.2, ms=7, color="#10B981", label="Synthetic val_iid Exec")
    ax1.plot(x, [q[k]["val_unseen_schema_exec_pct"] for k in order], "s-", lw=2.2, ms=7, color="#8B5CF6", label="Synthetic val_unseen_schema Exec")
    ax1.plot(x, [q[k]["spider_dev_exact_pct"] for k in order], "^-", lw=2.4, ms=8, color="#2563EB", label="Spider Dev Exact IR (n=583)")
    ax1.plot(x, [q[k]["spider_syn_exact_pct"] for k in order], "D-", lw=2.4, ms=7, color="#F59E0B", label="Spider-Syn Exact IR (n=570)")

    # Highlight lossless INT8 sweet spot & INT4 cliff cleanly without touching data labels
    ax1.axvspan(1.65, 2.35, color="#ECFDF5", alpha=0.75, zorder=1)
    ax1.text(2.0, 22.0, "Lossless INT8 Sweet Spot\n(21.4 MB ONNX w/ Tokenizer)", ha="center", fontsize=8.2,
             fontweight="bold", color="#047857", bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#10B981"))

    ax1.annotate(
        "-4.3 pp INT4 Cliff\n(in 12-layer MatMuls)",
        xy=(3.0, q["w4_g64_mixed_emb8"]["spider_dev_exact_pct"]),
        xytext=(3.2, 77.0),
        ha="center", fontsize=8.5, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#EF4444"),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.4),
    )

    for i, k in enumerate(order):
        ax1.text(i, q[k]["spider_dev_exact_pct"] - 4.8, f"{q[k]['spider_dev_exact_pct']:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#1D4ED8")
        ax1.text(i, q[k]["spider_syn_exact_pct"] + 2.4, f"{q[k]['spider_syn_exact_pct']:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#B45309")

    ax1.set_xticks(x)
    ax1.set_xticklabels(q_labels, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(16, 108)
    ax1.set_title("Tiny-Model (18.9M) Quantization Study: FP32 -> INT4\n(INT8 is Completely Lossless; INT4 Triggers -4.3 to -4.9 pp Drop)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.2)

    # --- Right Panel: Abstention Threshold Calibration Sweep (tau) ---
    sw_us = diag["diagnosis"]["calibration_sweep"]["val_unseen_schema"]
    sw_up = diag["diagnosis"]["calibration_sweep"]["val_unseen_paraphrase"]
    taus = [r["tau"] for r in sw_us]
    tx = np.arange(len(taus))

    ax2.plot(tx, [r["exec_acc_pct"] for r in sw_us], "o-", lw=2.3, ms=7, color="#2563EB", label="Unseen Schema: Exec Acc (%)")
    ax2.plot(tx, [r["abstain_acc_pct"] for r in sw_us], "o--", lw=1.8, ms=6, color="#93C5FD", label="Unseen Schema: Abstain Acc (%)")
    ax2.plot(tx, [r["exec_acc_pct"] for r in sw_up], "s-", lw=2.3, ms=7, color="#10B981", label="Unseen Paraphrase: Exec Acc (%)")
    ax2.plot(tx, [r["abstain_acc_pct"] for r in sw_up], "s--", lw=1.8, ms=6, color="#6EE7B7", label="Unseen Paraphrase: Abstain Acc (%)")

    ax2.annotate(
        "+14.2 pp Zero-Retrain\nParaphrase Exec Boost",
        xy=(5, sw_up[-1]["exec_acc_pct"]),
        xytext=(3.2, 52.0),
        ha="center", fontsize=8.5, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981"),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.3),
    )

    ax2.set_xticks(tx)
    ax2.set_xticklabels([f"{t:.2f}" if t <= 1.0 else "Force\nAnswer" for t in taus], fontweight="bold")
    ax2.set_xlabel("Abstention Probability Threshold (tau)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(-4, 106)
    ax2.set_title("Abstention Threshold Calibration (Beam-4 + Rerank on P3a)\n(Tuning tau Eliminates False Abstentions without Retraining)")
    ax2.legend(loc="lower left", fontsize=8.2)

    fig.tight_layout()
    out = OUT_DIR / "04_quantization_and_calibration.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_05_downward_size_frontier(
    pilot: Dict[str, Any],
    h6: Dict[str, Any],
    h6_onnx: Dict[str, Any],
    frontier: Dict[str, Any],
    s4_onnx: Dict[str, Any],
    s2_onnx: Dict[str, Any],
    inkling: Dict[str, Any],
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.32, 1.0]})

    # --- Left Panel: Downward Size-Frontier Curve (5.23M -> 9.12M -> 10.70M -> 13.07M -> 18.86M) ---
    fm = frontier["models"]
    t_h6 = h6["models"]["P3a_H6_full131_Inkling2Mini"]
    p2 = pilot["models"]["P2_PointerIR_30M_Scratch"]
    p3b = pilot["models"]["P3b_PointerIR_34M_MiniLM"]

    ladder = [
        ("S1\n5.2M\n(0L)", fm["S1_Scratch_5M_KD"]["params"]["total"] / 1e6,
         fm["S1_Scratch_5M_KD"]["synthetic_v2_validation"],
         fm["S1_Scratch_5M_KD"]["spider_v1_slice"]["spider_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"],
         fm["S1_Scratch_5M_KD"]["spider_v1_slice"]["spider_syn_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"]),
        ("S2\n9.1M\n(2L)", fm["S2_PrunedEL_9M_KD"]["params"]["total"] / 1e6,
         fm["S2_PrunedEL_9M_KD"]["synthetic_v2_validation"],
         fm["S2_PrunedEL_9M_KD"]["spider_v1_slice"]["spider_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"],
         fm["S2_PrunedEL_9M_KD"]["spider_v1_slice"]["spider_syn_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"]),
        ("S3\n10.7M\n(4L)", fm["S3_PrunedEL_11M_KD"]["params"]["total"] / 1e6,
         fm["S3_PrunedEL_11M_KD"]["synthetic_v2_validation"],
         fm["S3_PrunedEL_11M_KD"]["spider_v1_slice"]["spider_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"],
         fm["S3_PrunedEL_11M_KD"]["spider_v1_slice"]["spider_syn_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"]),
        ("S4\n13.1M\n(6L)", fm["S4_PrunedEL_13M_KD"]["params"]["total"] / 1e6,
         fm["S4_PrunedEL_13M_KD"]["synthetic_v2_validation"],
         fm["S4_PrunedEL_13M_KD"]["spider_v1_slice"]["spider_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"],
         fm["S4_PrunedEL_13M_KD"]["spider_v1_slice"]["spider_syn_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"]),
        ("P3a_H6\n18.9M\n(12L)", t_h6["params"]["total"] / 1e6,
         t_h6["synthetic_v2_validation"],
         t_h6["spider_v1_slice"]["spider_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"],
         t_h6["spider_v1_slice"]["spider_syn_dev_tier1_beam4_rerank"]["beam4_rerank_exact_pct"]),
    ]

    xs = [r[1] for r in ladder]
    y_iid = [r[2]["val_iid"]["exec_acc_pct"] for r in ladder]
    y_us = [r[2]["val_unseen_schema"]["exec_acc_pct"] for r in ladder]
    y_up = [r[2]["val_unseen_paraphrase"]["exec_acc_pct"] for r in ladder]
    y_sp = [r[3] for r in ladder]
    y_syn = [r[4] for r in ladder]

    # Highlight Pareto knee at 13.07M
    ax1.axvspan(12.25, 13.85, color="#ECFDF5", alpha=0.85, zorder=1)
    ax1.axvline(13.07, color="#10B981", linestyle=":", linewidth=1.6, zorder=2)

    ax1.plot(xs, y_iid, "o-", lw=2.0, ms=6.5, color="#64748B", label="Synth val_iid Exec (%)", zorder=4)
    ax1.plot(xs, y_us, "s-", lw=2.4, ms=7.2, color="#8B5CF6", label="Synth val_unseen_schema Exec (%)", zorder=4)
    ax1.plot(xs, y_up, "^-", lw=2.4, ms=7.5, color="#10B981", label="Synth val_unseen_paraphrase Exec (%)", zorder=4)
    ax1.plot(xs, y_sp, "D-", lw=2.5, ms=7.2, color="#2563EB", label="Spider Dev Exact IR (Beam-4, n=583)", zorder=5)
    ax1.plot(xs, y_syn, "P-", lw=2.5, ms=7.8, color="#F59E0B", label="Spider-Syn Exact IR (Beam-4, n=570)", zorder=5)

    # Reference dashed lines for larger prior models
    p2_sp = p2["spider_v1_slice"]["spider_dev_tier1"]["ir_exact_pct"]
    p3b_sp = p3b["spider_v1_slice"]["spider_dev_tier1"]["ir_exact_pct"]
    ink_up = inkling["synthetic_v2_validation"]["val_unseen_paraphrase"]["exec_acc_pct"]
    ax1.axhline(p2_sp, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax1.text(19.45, p2_sp + 0.9, f"P2 Scratch 29.2M Spider ({p2_sp:.1f}%)", ha="right", fontsize=7.5, color="#475569", style="italic")
    ax1.axhline(p3b_sp, color="#2563EB", linestyle=":", linewidth=1.1, alpha=0.65, zorder=2)
    ax1.text(4.55, p3b_sp - 1.1, f"P3b MiniLM 34.8M Spider ({p3b_sp:.1f}%)", ha="left", va="top", fontsize=7.4, color="#1D4ED8", style="italic")
    ax1.axhline(ink_up, color="#0F172A", linestyle="-.", linewidth=1.0, alpha=0.55, zorder=2)
    ax1.text(15.9, ink_up + 1.0, f"Inkling 26.4B Paraphrase ({ink_up:.1f}%)", ha="center", va="bottom", fontsize=7.4, color="#0F172A", style="italic")

    # Direct clean value labels for Spider & Spider-Syn along the ladder
    for x_v, sp_v, syn_v in zip(xs, y_sp, y_syn):
        ax1.text(
            x_v, sp_v + 1.9, f"{sp_v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1D4ED8",
            bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.82), zorder=6,
        )
        ax1.text(
            x_v, syn_v - 2.6, f"{syn_v:.1f}%", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#B45309",
            bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.82), zorder=6,
        )

    # Clean non-overlapping callouts
    ax1.annotate(
        "+37.7 pp Paraphrase Jump\n(Pretrained WordPiece + 2L)",
        xy=(9.12, y_up[1]),
        xytext=(6.65, 79.5),
        ha="center", fontsize=8.0, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2),
    )
    ax1.annotate(
        "Pareto Knee (13.07M, 6L)\nBeats 18.9M Teacher on Unseen Synth\n& Matches 34.8M MiniLM on Spider!",
        xy=(13.07, y_us[3] + 1.0),
        xytext=(14.4, 86.0),
        ha="center", fontsize=8.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#10B981", lw=1.3),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.3),
    )
    ax1.annotate(
        "5.2M KD beats\n29.2M Scratch!",
        xy=(5.23, y_sp[0]),
        xytext=(6.95, 11.0),
        ha="center", fontsize=7.8, fontweight="bold", color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#3B82F6", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.1),
    )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([r[0] for r in ladder], fontsize=8.4, fontweight="bold")
    ax1.set_xlim(4.4, 19.8)
    ax1.set_ylim(5, 107)
    ax1.set_xlabel("Total Model Parameters (Millions, incl. Embeddings & Heads) & ELECTRA Depth")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Downward Size Frontier via Soft-Logit KD (5.2M -> 18.9M)\n(Monotonic +6.5 pp per +2L on Spider; Diminishing Returns Past 6L / 13.1M)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.0)
    ax1.set_axisbelow(True)

    # --- Right Panel: Verified Pure-CPU ONNX INT8 Bundle Ladder (10.56 MB -> 14.95 MB -> 21.39 MB) ---
    bundles = [
        ("S2_9M INT8\n10.56 MB\n(2L+1R+2D)", s2_onnx),
        ("S4_13M INT8\n14.95 MB\n(6L+2R+2D)", s4_onnx),
        ("P3a_H6 INT8\n21.39 MB\n(12L+2R+3D)", h6_onnx),
    ]
    bx = np.arange(len(bundles))
    bw = 0.19
    m_us = [b[1]["cpu_benchmarks"]["onnx_int8_cpu"]["val_unseen_schema"]["exec_acc_pct"] for b in bundles]
    m_up = [b[1]["cpu_benchmarks"]["onnx_int8_cpu"]["val_unseen_paraphrase"]["exec_acc_pct"] for b in bundles]
    m_sp = [b[1]["cpu_benchmarks"]["onnx_int8_cpu"]["spider_dev_tier1"]["ir_exact_pct"] for b in bundles]
    m_syn = [b[1]["cpu_benchmarks"]["onnx_int8_cpu"]["spider_syn_dev_tier1"]["ir_exact_pct"] for b in bundles]
    lat_us = [b[1]["cpu_benchmarks"]["onnx_int8_cpu"]["val_unseen_schema"]["total_p50_ms"] for b in bundles]
    lat_sp = [b[1]["cpu_benchmarks"]["onnx_int8_cpu"]["spider_dev_tier1"]["total_p50_ms"] for b in bundles]

    r1 = ax2.bar(bx - 1.5 * bw, m_us, width=bw, color="#8B5CF6", label="Unseen Schema Exec (%)", zorder=3)
    r2 = ax2.bar(bx - 0.5 * bw, m_up, width=bw, color="#10B981", label="Unseen Paraphrase Exec (%)", zorder=3)
    r3 = ax2.bar(bx + 0.5 * bw, m_sp, width=bw, color="#2563EB", label="Spider Dev Exact IR (%)", zorder=3)
    r4 = ax2.bar(bx + 1.5 * bw, m_syn, width=bw, color="#F59E0B", label="Spider-Syn Exact IR (%)", zorder=3)

    for bars in (r1, r2, r3, r4):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(bx, lat_sp, "o--", color="#DC2626", lw=2.2, ms=7.5, label="Spider CPU p50 Latency (ms)", zorder=5)
    ax2_r.plot(bx, lat_us, "s:", color="#0F172A", lw=1.8, ms=6.2, label="Unseen-Schema CPU p50 (ms)", zorder=5)
    for xi, ls, lu in zip(bx, lat_sp, lat_us):
        ax2_r.text(xi + 0.14, ls + 0.75, f"{ls:.1f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#DC2626",
                   bbox=dict(boxstyle="round,pad=0.15", fc="#FEF2F2", ec="#FCA5A5", lw=0.8), zorder=6)

    ax2.set_xticks(bx)
    ax2.set_xticklabels([b[0] for b in bundles], fontsize=8.6, fontweight="bold")
    ax2.set_ylabel("Pure-CPU ONNX INT8 Accuracy (%)")
    ax2.set_ylim(0, 108)
    ax2_r.set_ylabel("Pure-CPU p50 Latency (ms, 4 threads)", color="#DC2626")
    ax2_r.set_ylim(0, 19.0)
    ax2_r.tick_params(axis="y", colors="#DC2626")
    ax2.set_title("Verified Pure-CPU ONNX INT8 Bundles (incl. Tokenizer)\n(Sub-15 MB S4 Runs in 8.5-9.8 ms CPU; 10.6 MB S2 in 6.4-7.3 ms)")

    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h_l + h_r, l_l + l_r, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.8)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "05_downward_size_frontier.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_06_spider_real_execution(
    sp_exec: Dict[str, Any],
    s2_onnx: Dict[str, Any],
    s4_onnx: Dict[str, Any],
    h6_onnx: Dict[str, Any],
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.5), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    m = sp_exec["models"]
    oracle_sp = sp_exec["oracle_pointer_ir_ceiling"]["spider_dev_tier1"]["oracle_match_raw_gold_full_pct"]

    # --- Left Panel: Full Tier-1 True SQLite EX vs IR-EX across the Tiny Ladder ---
    ladder_keys = [
        ("P0\n0M", "P0_Heuristic_0M"),
        ("P2\n29.2M\nScratch", "P2_Scratch_29M_Greedy"),
        ("S1\n5.2M\nKD", "S1_Scratch_5M_KD_Beam4"),
        ("S2\n10.6MB\nINT8 CPU", "S2_9M_ONNX_INT8_CPU_10.6MB"),
        ("S3\n10.7M\nKD", "S3_PrunedEL_11M_KD_Beam4"),
        ("P3b\n34.8M\nMiniLM", "P3b_MiniLM_35M_Greedy"),
        ("S4\n15.0MB\nINT8 CPU", "S4_13M_ONNX_INT8_CPU_15.0MB"),
        ("P3a_H6\n21.4MB\nINT8 CPU", "P3a_H6_19M_ONNX_INT8_CPU_21.4MB"),
        ("P3a_H6\n18.9M\nBeam-4", "P3a_H6_19M_Beam4"),
    ]
    x = np.arange(len(ladder_keys))
    w = 0.36

    sp_ex = [m[k]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"] for _, k in ladder_keys]
    sp_irex = [m[k]["spider_dev_tier1"]["full"]["exec_compiled_ir_pct"] for _, k in ladder_keys]
    syn_ex = [m[k]["spider_syn_dev_tier1"]["full"]["exec_raw_gold_pct"] for _, k in ladder_keys]
    syn_irex = [m[k]["spider_syn_dev_tier1"]["full"]["exec_compiled_ir_pct"] for _, k in ladder_keys]

    b1 = ax1.bar(x - w / 2, sp_ex, width=w, color="#2563EB", label="Spider Dev Raw SQLite EX (n=583)", zorder=3)
    b2 = ax1.bar(x + w / 2, syn_ex, width=w, color="#10B981", label="Spider-Syn Dev Raw SQLite EX (n=570)", zorder=3)

    # Overlay IR-EX (compiler-ceiling-adjusted SQLite EX) markers cleanly
    ax1.scatter(x - w / 2, sp_irex, marker="D", s=34, color="#1E3A8A", edgecolors="#FFFFFF", linewidths=0.7,
                label="Spider IR-EX (vs Compiled Gold IR)", zorder=5)
    ax1.scatter(x + w / 2, syn_irex, marker="o", s=34, color="#065F46", edgecolors="#FFFFFF", linewidths=0.7,
                label="Spider-Syn IR-EX (vs Compiled Gold IR)", zorder=5)

    for i, (bv1, bv2, ir1, ir2) in enumerate(zip(b1, b2, sp_irex, syn_irex)):
        h1 = bv1.get_height()
        h2 = bv2.get_height()
        ax1.text(bv1.get_x() + bv1.get_width() / 2, max(h1, ir1) + 1.6, f"{h1:.1f}%",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1D4ED8")
        ax1.text(bv2.get_x() + bv2.get_width() / 2, max(h2, ir2) + 1.6, f"{h2:.1f}%",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#047857")

    # Oracle ceiling line
    ax1.axhline(oracle_sp, color="#DC2626", linestyle="--", linewidth=1.4, zorder=2)
    ax1.text(0.05, oracle_sp + 1.4, f"Tier-1 Pointer-IR Compiler Oracle Ceiling: {oracle_sp:.1f}% (missing existential JOINs / LIT_SPAN punct)",
             ha="left", va="bottom", fontsize=7.8, fontweight="bold", color="#B91C1C")

    # Highlight S4 (15 MB) tying 35M MiniLM & beating it on Spider-Syn
    ax1.annotate(
        "15.0 MB S4 ties 34.8M MiniLM\non Spider EX & beats it +4.7 pp on Syn!",
        xy=(6 - w / 2, sp_irex[6] + 4.5),
        xytext=(3.55, 79.0),
        ha="center", fontsize=8.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.26", fc="#ECFDF5", ec="#10B981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in ladder_keys], fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("True SQLite Execution Accuracy (%)")
    ax1.set_ylim(0, 104)
    ax1.set_title("Official Spider & Spider-Syn Dev: True SQLite Execution Accuracy\n(20 Official .sqlite DBs; Diamonds/Dots = IR-EX Showing ~4.5-5.0 pp Compiler Ceiling)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0)
    ax1.set_axisbelow(True)

    # --- Right Panel: Apples-to-Apples Paired n=150 EX vs Log Latency (Pure-CPU INT8 vs 26.4B Inkling) ---
    ink = m["Inkling_2_Mini_26.4B_Paired150"]
    frontier_pts = [
        ("S2 (10.6 MB CPU)", s2_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_dev_tier1"]["total_p50_ms"],
         s2_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_syn_dev_tier1"]["total_p50_ms"],
         m["S2_9M_ONNX_INT8_CPU_10.6MB"]["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
         m["S2_9M_ONNX_INT8_CPU_10.6MB"]["spider_syn_dev_tier1"]["paired_150"]["exec_raw_gold_pct"]),
        ("S4 (15.0 MB CPU)", s4_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_dev_tier1"]["total_p50_ms"],
         s4_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_syn_dev_tier1"]["total_p50_ms"],
         m["S4_13M_ONNX_INT8_CPU_15.0MB"]["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
         m["S4_13M_ONNX_INT8_CPU_15.0MB"]["spider_syn_dev_tier1"]["paired_150"]["exec_raw_gold_pct"]),
        ("P3a_H6 (21.4 MB CPU)", h6_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_dev_tier1"]["total_p50_ms"],
         h6_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_syn_dev_tier1"]["total_p50_ms"],
         m["P3a_H6_19M_ONNX_INT8_CPU_21.4MB"]["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
         m["P3a_H6_19M_ONNX_INT8_CPU_21.4MB"]["spider_syn_dev_tier1"]["paired_150"]["exec_raw_gold_pct"]),
        ("Inkling-2-Mini\n(26.4B / 16.8 GB GB10)", ink["spider_dev_tier1"]["paired_150"]["p50_ms"],
         ink["spider_syn_dev_tier1"]["paired_150"]["p50_ms"],
         ink["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
         ink["spider_syn_dev_tier1"]["paired_150"]["exec_raw_gold_pct"]),
    ]

    lat_sp = [p[1] for p in frontier_pts]
    lat_syn = [p[2] for p in frontier_pts]
    ex_sp = [p[3] for p in frontier_pts]
    ex_syn = [p[4] for p in frontier_pts]

    ax2.plot(lat_sp, ex_sp, "D-", lw=2.3, ms=8.5, color="#2563EB", label="Spider Dev Paired n=150 EX (%)", zorder=4)
    ax2.plot(lat_syn, ex_syn, "o--", lw=2.3, ms=8.0, color="#10B981", label="Spider-Syn Dev Paired n=150 EX (%)", zorder=4)

    # Clean non-overlapping point annotations
    ann_sp = [
        (lat_sp[0], ex_sp[0], (4.4, 51.0), "S2 10.6MB\n40.0% | 7.3ms"),
        (lat_sp[1], ex_sp[1], (10.5, 72.5), "S4 15.0MB\n53.3% | 9.8ms"),
        (lat_sp[2], ex_sp[2], (95.0, 74.0), "P3a_H6 21.4MB\n52.7% | 14.8ms\n(57.3% full EX)"),
        (lat_sp[3], ex_sp[3], (2600.0, 88.5), "Inkling-2-Mini (26.4B)\n78.0% | 10,716 ms"),
    ]
    for xi, yi, xy_t, txt in ann_sp:
        ax2.annotate(
            txt, xy=(xi, yi), xytext=xy_t, ha="center", fontsize=7.6, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#93C5FD", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.0),
        )

    ann_syn = [
        (lat_syn[0], ex_syn[0], (9.0, 15.5), "S2 Syn: 28.7%"),
        (lat_syn[1], ex_syn[1], (52.0, 24.5), "S4 Syn: 38.7%\n(42.6% full)"),
        (lat_syn[2], ex_syn[2], (200.0, 38.0), "P3a_H6 Syn: 40.0%\n(47.2% full / 48.8% B4)"),
        (lat_syn[3], ex_syn[3], (2500.0, 50.0), "Inkling Syn: 75.3%\n(12,607 ms, -2.7 pp drop)"),
    ]
    for xi, yi, xy_t, txt in ann_syn:
        ax2.annotate(
            txt, xy=(xi, yi), xytext=xy_t, ha="center", fontsize=7.5, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#6EE7B7", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#10B981", lw=1.0),
        )

    # Speed/Size summary callout
    ax2.text(
        52.0, 93.5,
        "S4 (15 MB CPU) = 68% of 26.4B LLM EX\nat ~1,127x Smaller Size & ~1,095x Faster Speed",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEFCE8", ec="#EAB308", lw=1.2),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(2.5, 25000)
    ax2.set_ylim(8, 102)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} ms" if v >= 1 else f"{v:.1f} ms"))
    ax2.set_xlabel("Median Inference Latency p50 (ms, Log Scale)")
    ax2.set_ylabel("Paired n=150 Real SQLite Execution Accuracy (%)")
    ax2.set_title("Apples-to-Apples Real Spider Execution (Paired n=150)\n(10.6-21.4 MB Pure-CPU Specialists vs. 26.4B / 16.8 GB Inkling-2-Mini)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "06_spider_real_execution_accuracy.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_07_h7_breakthrough(
    h6: Dict[str, Any],
    frontier: Dict[str, Any],
    h7: Dict[str, Any],
    sp_exec: Dict[str, Any],
    inkling: Dict[str, Any],
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})

    m_ex = sp_exec["models"]
    s4_h7 = h7["models"]["S4_H7_13M_KD"]
    p3_h7 = h7["models"]["P3a_H7_19M"]
    s4_old = frontier["models"]["S4_PrunedEL_13M_KD"]
    p3_old = h6["models"]["P3a_H6_full131_Inkling2Mini"]
    ink_ex = m_ex["Inkling_2_Mini_26.4B_Paired150"]

    # --- Left Panel: 5-Metric Before (H6) -> After (H7) Breakthrough ---
    cats = [
        "Unseen Skeleton\n(H3 Compositional)",
        "Spider Dev\nTrue SQLite EX*",
        "Spider-Syn Dev\nTrue SQLite EX*",
        "Cross-Schema\nRefusal (Synth)",
        "Cross-Schema\nRefusal (Spider)",
    ]
    v_s4_bef = [
        s4_old["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        m_ex["S4_PrunedEL_13M_KD_Beam4"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"],
        m_ex["S4_PrunedEL_13M_KD_Beam4"]["spider_syn_dev_tier1"]["full"]["exec_raw_gold_pct"],
        1.0,  # Entry #012 verified pre-healing S4 cross-schema refusal
        0.0,
    ]
    v_s4_aft = [
        s4_h7["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        s4_h7["spider_v1_1_slice"]["spider_dev_beam4_forced"]["exec_raw_gold_pct"],
        s4_h7["spider_v1_1_slice"]["spider_syn_beam4_forced"]["exec_raw_gold_pct"],
        s4_h7["cross_schema_abstain"]["unseen_synth_100"]["refused_any_pct"],
        s4_h7["cross_schema_abstain"]["spider_dev_100"]["refused_any_pct"],
    ]
    v_p3_bef = [
        p3_old["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        m_ex["P3a_H6_19M_Beam4"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"],
        m_ex["P3a_H6_19M_Beam4"]["spider_syn_dev_tier1"]["full"]["exec_raw_gold_pct"],
        1.0,  # Entry #012 verified pre-healing P3a_H6 cross-schema refusal
        1.0,
    ]
    v_p3_aft = [
        p3_h7["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        p3_h7["spider_v1_1_slice"]["spider_dev_beam4_forced"]["exec_raw_gold_pct"],
        p3_h7["spider_v1_1_slice"]["spider_syn_beam4_forced"]["exec_raw_gold_pct"],
        p3_h7["cross_schema_abstain"]["unseen_synth_100"]["refused_any_pct"],
        p3_h7["cross_schema_abstain"]["spider_dev_100"]["refused_any_pct"],
    ]
    v_ink = [
        inkling["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        ink_ex["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
        ink_ex["spider_syn_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
        None,
        None,
    ]

    x = np.arange(len(cats))
    w = 0.165
    b1 = ax1.bar(x - 2 * w, v_s4_bef, width=w, color="#BFDBFE", edgecolor="#60A5FA", lw=0.8, label="S4 Before (15.0 MB)", zorder=3)
    b2 = ax1.bar(x - 1 * w, v_s4_aft, width=w, color="#2563EB", label="S4_H7 After (15.0 MB)", zorder=3)
    b3 = ax1.bar(x + 0 * w, v_p3_bef, width=w, color="#A7F3D0", edgecolor="#34D399", lw=0.8, label="P3a_H6 Before (21.4 MB)", zorder=3)
    b4 = ax1.bar(x + 1 * w, v_p3_aft, width=w, color="#059669", edgecolor="#064E3B", lw=1.1, label="P3a_H7 After (21.4 MB)", zorder=3)

    ink_x = [i for i, v in enumerate(v_ink) if v is not None]
    ink_y = [v for v in v_ink if v is not None]
    b5 = ax1.bar([i + 2 * w for i in ink_x], ink_y, width=w, color="#1E293B", hatch="//", edgecolor="#000000", lw=1.0,
                 label="Inkling-2-Mini (26.4B / 16.8 GB)", zorder=3)

    for bars, bold in [(b2, True), (b4, True), (b5, True)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.0f}%" if h >= 80 else f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.2, fontweight="bold" if bold else "normal", color="#0F172A")

    # Clean delta callouts
    ax1.annotate(
        "+42.2 pp!\n(16.7% -> 58.9%)",
        xy=(0 + w, v_p3_aft[0] + 5.5),
        xytext=(0.15, 93.0),
        ha="center", fontsize=8.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )
    ax1.annotate(
        "+8.4 pp EX!\n(57.5% -> 65.9%)",
        xy=(1 + w, v_p3_aft[1] + 5.5),
        xytext=(1.15, 93.0),
        ha="center", fontsize=8.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Accuracy / Refusal Rate (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("Phase 4 (H7) Breakthrough: Compiler v1.1 + Compositional H3 + Balanced Abstain\n(*Tiny models = full 583/570 Beam-4 EX; Inkling = paired n=150 EX)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.0)
    ax1.set_axisbelow(True)

    # --- Right Panel: Closing the Gap to 26.4B LLM on Exact Paired n=150 Real Spider EX ---
    prog = [
        ("P0 Heuristic\n(0 MB · <1 ms)", m_ex["P0_Heuristic_0M"]["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#94A3B8"),
        ("S2 INT8 CPU\n(10.6 MB · 7.3 ms)", m_ex["S2_9M_ONNX_INT8_CPU_10.6MB"]["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#60A5FA"),
        ("P3a_H6 INT8 CPU\n(21.4 MB · 14.8 ms)", m_ex["P3a_H6_19M_ONNX_INT8_CPU_21.4MB"]["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#34D399"),
        ("S4_H7 INT8 CPU\n(15.0 MB · 10.0 ms)", m_ex["S4_H7_13M_ONNX_INT8_CPU_15.0MB"]["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#2563EB"),
        ("P3a_H7 INT8 CPU\n(21.4 MB · 14.6 ms)", m_ex["P3a_H7_19M_ONNX_INT8_CPU_21.4MB"]["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#059669"),
        ("Inkling-2-Mini\n(16,845 MB · 10.7 s)", ink_ex["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#0F172A"),
    ]
    y = np.arange(len(prog))
    vals_r = [p[1] for p in prog]
    cols_r = [p[2] for p in prog]

    bars_r = ax2.barh(y, vals_r, height=0.58, color=cols_r, edgecolor="#0F172A", linewidth=0.8, zorder=3)
    bars_r[-1].set_hatch("//")

    for i, (bar, v) in enumerate(zip(bars_r, vals_r)):
        pct_of_llm = 100.0 * v / vals_r[-1]
        suffix = f" ({pct_of_llm:.0f}% of 26.4B)" if i in (3, 4) else ""
        ax2.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%{suffix}",
                 va="center", ha="left", fontsize=8.1, fontweight="bold" if i >= 3 else "normal", color="#0F172A")

    ax2.axvline(vals_r[-1], color="#0F172A", linestyle=":", linewidth=1.2, alpha=0.6, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([p[0] for p in prog], fontsize=8.3, fontweight="bold")
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Exact Paired n=150 Real Spider SQLite EX (%)")
    ax2.set_title("Pure-CPU ONNX INT8 Closing the Gap to 26.4B LLM\n(21.4 MB P3a_H7 Reaches 84% of Inkling EX at ~787x Smaller Size)")
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "08_h7_ceiling_breakthrough.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_08_sealed_test_capstone(sealed: Dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.4, 6.9), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})

    ms = sealed["models"]

    # --- Left Panel: Full 0M -> 26.4B Ladder on Unsealed test_sealed.jsonl (Overall + Exec w/ 95% Bootstrap CIs) ---
    ladder = [
        ("P0\n0M\n0.3 ms", "P0_Heuristic_0M"),
        ("P1 Direct\n28M Scr.\n101 ms", "P1_DirectSQL_28M_Scratch"),
        ("P2 Ptr-IR\n29M Scr.\n35 ms", "P2_PointerIR_29M_Scratch"),
        ("S1 KD\n5.2M\n26 ms", "S1_Scratch_5M_KD"),
        ("S2 INT8\n10.6 MB\n6.4 ms", "S2_9M_ONNX_INT8_CPU_10.6MB"),
        ("S4_H7\n15.0 MB\n8.1 ms", "S4_H7_13M_ONNX_INT8_CPU_15.0MB"),
        ("P3a_H6\n21.4 MB\n12.4 ms", "P3a_H6_19M_ONNX_INT8_CPU_21.4MB"),
        ("P3a_H7\n21.4 MB\n12.7 ms", "P3a_H7_19M_ONNX_INT8_CPU_21.4MB"),
        ("P3b\n35M FP32\n31 ms", "P3b_PointerIR_35M_MiniLM"),
        ("Inkling\n26.4B\n10.8 s", "Inkling_2_Mini_26.4B"),
    ]
    x = np.arange(len(ladder))
    w = 0.37

    ov_vals, ov_lo, ov_hi = [], [], []
    ex_vals, ex_lo, ex_hi = [], [], []
    for _, key in ladder:
        m = ms[key]
        ov = m["overall_acc_pct"]
        ex = m["exec_acc_pct"]
        ov_vals.append(ov)
        ov_lo.append(max(0.0, ov - m["overall_ci95"][0]))
        ov_hi.append(max(0.0, m["overall_ci95"][1] - ov))
        ex_vals.append(ex)
        ex_lo.append(max(0.0, ex - m["exec_ci95"][0]))
        ex_hi.append(max(0.0, m["exec_ci95"][1] - ex))

    ov_colors = [
        "#94A3B8", "#EF4444", "#CBD5E1", "#60A5FA", "#3B82F6",
        "#2563EB", "#6EE7B7", "#059669", "#8B5CF6", "#0F172A",
    ]
    ex_colors = [
        "#CBD5E1", "#FCA5A5", "#E2E8F0", "#93C5FD", "#93C5FD",
        "#60A5FA", "#A7F3D0", "#34D399", "#C4B5FD", "#475569",
    ]

    b1 = ax1.bar(
        x - w / 2, ov_vals, width=w, color=ov_colors, edgecolor="#0F172A", linewidth=0.7,
        yerr=[ov_lo, ov_hi], capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        label="Overall Accuracy (n=306: 252 exec + 54 abstain)", zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2, ex_vals, width=w, color=ex_colors, edgecolor="#334155", linewidth=0.6, hatch="..",
        yerr=[ex_lo, ex_hi], capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#475569"},
        label="Executable-Only Accuracy (n=252, 3-fixture SQLite)", zorder=3,
    )
    b1[-1].set_hatch("//")

    for i, (bar_o, bar_e, ov, ex, ohi, ehi) in enumerate(zip(b1, b2, ov_vals, ex_vals, ov_hi, ex_hi)):
        yo = ov + ohi + 1.3
        ye = ex + ehi + 1.3
        xo = bar_o.get_x() + bar_o.get_width() / 2
        xe = bar_e.get_x() + bar_e.get_width() / 2
        if abs(yo - ye) < 2.2:
            xo -= 0.04
            xe += 0.05
        ax1.text(
            xo, yo, f"{ov:.1f}%",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold" if i in (4, 7, 9) else "normal", color="#0F172A",
        )
        ax1.text(
            xe, ye, f"{ex:.1f}%",
            ha="center", va="bottom", fontsize=6.7, color="#334155",
        )

    # Key scientific callouts (clean, non-overlapping)
    ax1.annotate(
        "Direct-SQL collapses\n(0.0% exec on unseen DBs!)",
        xy=(1 + w / 2, 3.0),
        xytext=(1.75, 25.5),
        ha="center", fontsize=7.7, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#EF4444", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.1),
    )
    ax1.annotate(
        "5.2M KD beats\n29.2M Scratch (+13.1 pp)",
        xy=(3 - w / 2, ov_vals[3] + ov_hi[3] + 4.5),
        xytext=(2.3, 89.5),
        ha="center", fontsize=7.6, fontweight="bold", color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#3B82F6", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1),
    )
    ax1.annotate(
        "21.4 MB P3a_H7 CPU (12.7 ms)\n= 98.8% of 26.4B LLM Exec!\n(66.7% vs 67.5%, ~787x smaller)",
        xy=(7 - w / 2, ov_vals[7] + ov_hi[7] + 4.5),
        xytext=(6.65, 96.5),
        ha="center", fontsize=7.8, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.26", fc="#ECFDF5", ec="#10B981", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )

    ax1.axhline(ms["Inkling_2_Mini_26.4B"]["overall_acc_pct"], color="#0F172A", linestyle=":", lw=1.1, alpha=0.55, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in ladder], fontsize=7.3, fontweight="bold")
    ax1.set_ylabel("Sealed-Test Accuracy (%, with 95% Bootstrap CIs)")
    ax1.set_ylim(0, 113)
    ax1.set_title("One-Shot Sealed Test (test_sealed.jsonl, 3 Unseen Domains, n=306)\n(2,000-Resample 95% Bootstrap CIs; Overlapping CIs from 10.6 MB to 26.4B)", fontsize=11.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0)
    ax1.set_axisbelow(True)

    # --- Right Panel: Sealed-Test Diagnostic Breakdown (Seen Skel vs Unseen H3 vs Conv vs Terse Synonym) ---
    slices = [
        ("Seen Skel.\n(n=210)", lambda m: m["by_skeleton_bucket"]["seen_skeletons"]["exec_acc_pct"]),
        ("Unseen H3\n(n=42)", lambda m: m["by_skeleton_bucket"]["unseen_skeletons_h3"]["exec_acc_pct"]),
        ("Convers.\n(Style B)", lambda m: m["by_style"]["style_B_conversational"]["exec_acc_pct"]),
        ("Synonym\n(Style C)", lambda m: m["by_style"]["style_C_synonym"]["exec_acc_pct"]),
        ("Abstain\n(n=54)", lambda m: m["abstain_acc_pct"]),
    ]
    comp = [
        ("S2 INT8 (10.6 MB)", "S2_9M_ONNX_INT8_CPU_10.6MB", "#60A5FA"),
        ("P3a_H6 INT8 (21.4 MB)", "P3a_H6_19M_ONNX_INT8_CPU_21.4MB", "#A7F3D0"),
        ("S4_H7 INT8 (15.0 MB)", "S4_H7_13M_ONNX_INT8_CPU_15.0MB", "#2563EB"),
        ("P3a_H7 INT8 (21.4 MB)", "P3a_H7_19M_ONNX_INT8_CPU_21.4MB", "#059669"),
        ("Inkling-2-Mini (26.4B)", "Inkling_2_Mini_26.4B", "#0F172A"),
    ]
    sx = np.arange(len(slices))
    sw = 0.165
    all_vals = [[fn(ms[key]) for _, fn in slices] for _, key, _ in comp]
    for idx, (lbl, key, col) in enumerate(comp):
        vals = all_vals[idx]
        bars = ax2.bar(
            sx + (idx - 2) * sw, vals, width=sw, color=col,
            edgecolor="#0F172A", linewidth=0.75 if idx >= 3 else 0.5,
            hatch="//" if idx == 4 else None,
            label=lbl, zorder=3,
        )
        if idx in (0, 3, 4):
            for s_i, b in enumerate(bars):
                h = b.get_height()
                tx = b.get_x() + b.get_width() / 2
                ty = h + 1.3
                if idx == 3 and abs(all_vals[3][s_i] - all_vals[4][s_i]) < 4.5:
                    tx -= 0.045
                    ty += 1.6
                elif idx == 4 and abs(all_vals[3][s_i] - all_vals[4][s_i]) < 4.5:
                    tx += 0.055
                ax2.text(
                    tx, ty, f"{h:.0f}%" if h >= 85 else f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=6.7, fontweight="bold",
                    color="#065F46" if idx == 3 else ("#1D4ED8" if idx == 0 else "#0F172A"),
                )

    ax2.annotate(
        "H7 5.4x H3 jump\n(7.1% -> 38.1%)\nLLM still leads (61.9%)",
        xy=(1 + 1 * sw, 44.0),
        xytext=(1.15, 86.5),
        ha="center", fontsize=7.6, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.1),
    )

    ax2.set_xticks(sx)
    ax2.set_xticklabels([s[0] for s in slices], fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Sealed-Test Slice Accuracy (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title("Where Tiny INT8 Ties/Beats 26.4B vs. Where Scale Wins\n(Tiny Beats LLM on Seen/Conv/Synonym; 26.4B Wins H3)", fontsize=11.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.9)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "09_sealed_test_capstone.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_09_h8_value_grounding_rlvr(
    h7: Dict[str, Any],
    h8: Dict[str, Any],
    sp_exec: Dict[str, Any],
    inkling: Dict[str, Any],
    p3a_h8_onnx: Dict[str, Any],
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.2, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})

    s4_h7 = h7["models"]["S4_H7_13M_KD"]
    p3_h7 = h7["models"]["P3a_H7_19M"]
    s4_h8 = h8["models"]["S4_H8_13M_KD"]
    p3_sft = h8["models"]["P3a_H8_SFT_19M"]
    p3_grpo = h8["models"]["P3a_H8_GRPO_19M"]
    ink_ex = sp_exec["models"]["Inkling_2_Mini_26.4B_Paired150"]

    # --- Left Panel: Phase 5 (H8) Ablation Ladder across 4 Key Generalization Axes ---
    cats = [
        "Spider Dev EX*\n(20 Real .sqlite DBs)",
        "Spider-Syn EX*\n(20 Real .sqlite DBs)",
        "Unseen Skeletons\n(H3 Compositional)",
        "Unseen Schemas\n(Synth val overall)",
    ]
    v_s4_h7 = [
        s4_h7["spider_v1_1_slice"]["spider_dev_beam4_forced"]["exec_raw_gold_pct"],
        s4_h7["spider_v1_1_slice"]["spider_syn_beam4_forced"]["exec_raw_gold_pct"],
        s4_h7["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        s4_h7["synthetic_v2_validation"]["val_unseen_schema"]["overall_acc_pct"],
    ]
    v_s4_h8 = [
        s4_h8["spider_v1_1_exec"]["spider_dev"]["eg_beam4_exec_raw_pct"],
        s4_h8["spider_v1_1_exec"]["spider_syn"]["eg_beam4_exec_raw_pct"],
        s4_h8["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        s4_h8["synthetic_v2_validation"]["val_unseen_schema"]["overall_acc_pct"],
    ]
    v_p3_h7 = [
        p3_h7["spider_v1_1_slice"]["spider_dev_beam4_forced"]["exec_raw_gold_pct"],
        p3_h7["spider_v1_1_slice"]["spider_syn_beam4_forced"]["exec_raw_gold_pct"],
        p3_h7["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        p3_h7["synthetic_v2_validation"]["val_unseen_schema"]["overall_acc_pct"],
    ]
    v_p3_sft = [
        p3_sft["spider_v1_1_exec"]["spider_dev"]["eg_beam4_exec_raw_pct"],
        p3_sft["spider_v1_1_exec"]["spider_syn"]["eg_beam4_exec_raw_pct"],
        p3_sft["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        p3_sft["synthetic_v2_validation"]["val_unseen_schema"]["overall_acc_pct"],
    ]
    v_p3_grpo = [
        p3_grpo["spider_v1_1_exec"]["spider_dev"]["eg_beam4_exec_raw_pct"],
        p3_grpo["spider_v1_1_exec"]["spider_syn"]["eg_beam4_exec_raw_pct"],
        p3_grpo["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        p3_grpo["synthetic_v2_validation"]["val_unseen_schema"]["overall_acc_pct"],
    ]
    v_ink = [
        ink_ex["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
        ink_ex["spider_syn_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
        inkling["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        inkling["synthetic_v2_validation"]["val_unseen_schema"]["overall_acc_pct"],
    ]

    x = np.arange(len(cats))
    w = 0.135
    series = [
        ("S4_H7 (15.0 MB)", v_s4_h7, "#BFDBFE", "#60A5FA", False),
        ("S4_H8 Value+RLVR KD (15.0 MB)", v_s4_h8, "#2563EB", "#1E40AF", False),
        ("P3a_H7 (21.4 MB)", v_p3_h7, "#D1FAE5", "#34D399", False),
        ("P3a_H8_SFT +Value (21.4 MB)", v_p3_sft, "#34D399", "#059669", False),
        ("P3a_H8_GRPO +RLVR (21.4 MB)", v_p3_grpo, "#047857", "#064E3B", False),
        ("Inkling-2-Mini (26.4B / 16.8 GB)", v_ink, "#0F172A", "#000000", True),
    ]
    offsets = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    for idx, ((lbl, vals, fc, ec, is_ink), off) in enumerate(zip(series, offsets)):
        bars = ax1.bar(
            x + off * w, vals, width=w, color=fc, edgecolor=ec,
            linewidth=1.0 if idx in (1, 4, 5) else 0.7,
            hatch="//" if is_ink else None,
            label=lbl, zorder=3,
        )
        if idx in (1, 4, 5):
            for b in bars:
                h = b.get_height()
                ax1.text(
                    b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                    color="#065F46" if idx == 4 else ("#1D4ED8" if idx == 1 else "#0F172A"),
                )

    ax1.annotate(
        "+7.7 pp Spider EX!\n(65.9% -> 73.6% EG-B4)\nZero extra model bytes!",
        xy=(0 + 1.5 * w, v_p3_grpo[0] + 4.8),
        xytext=(0.35, 99.5),
        ha="center", fontsize=7.8, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )
    ax1.annotate(
        "GRPO +36.7 pp H3!\n95.6% (P3a) & 90.0% (S4)\nBeat 26.4B LLM (77.8%)!",
        xy=(2 + 1.5 * w, v_p3_grpo[2] + 3.5),
        xytext=(2.15, 112.0),
        ha="center", fontsize=7.8, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 124)
    ax1.set_title("Phase 5 (H8): SQLite Value Grounding + Execution-Verified GRPO (RLVR)\n(*Tiny models = full 583/570 EG-Beam-4 EX; Inkling = paired n=150 EX; 0.00 MB size increase)", fontsize=10.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.9)
    ax1.set_axisbelow(True)

    # --- Right Panel: Full Spider Dev EX Progression (0M -> 21.4 MB GRPO -> 26.4B LLM) ---
    m_ex = sp_exec["models"]
    prog = [
        ("P0 Heuristic\n(0 MB · <1 ms)", m_ex["P0_Heuristic_0M"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"], "#94A3B8", False),
        ("S2 INT8 CPU\n(10.6 MB · 7.1 ms)", m_ex["S2_9M_ONNX_INT8_CPU_10.6MB"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"], "#93C5FD", False),
        ("P3a_H6 INT8 CPU\n(21.4 MB · 14.8 ms)", m_ex["P3a_H6_19M_ONNX_INT8_CPU_21.4MB"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"], "#A7F3D0", False),
        ("P3a_H7 INT8 CPU\n(21.4 MB · 14.5 ms)", m_ex["P3a_H7_19M_ONNX_INT8_CPU_21.4MB"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"], "#6EE7B7", False),
        ("S4_H8 EG-Beam4\n(15.0 MB · Value+RLVR)", s4_h8["spider_v1_1_exec"]["spider_dev"]["eg_beam4_exec_raw_pct"], "#2563EB", False),
        ("P3a_H8_GRPO INT8\n(21.4 MB CPU · 20.1 ms)", p3a_h8_onnx["spider_real_exec_int8_cpu"]["spider_dev"]["exec_raw_gold_pct"], "#10B981", False),
        ("P3a_H8_GRPO EG-B4\n(21.4 MB · Value+RLVR)", p3_grpo["spider_v1_1_exec"]["spider_dev"]["eg_beam4_exec_raw_pct"], "#047857", False),
        ("Inkling-2-Mini (p150)\n(16,845 MB · 10.7 s)", ink_ex["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#0F172A", True),
        ("P3a_H8 Beam-4 Oracle\n(21.4 MB · Ceiling)", p3_sft["spider_v1_1_exec"]["spider_dev"]["oracle_beam4_exec_raw_pct"], "#FEF3C7", False),
    ]
    y = np.arange(len(prog))
    vals_r = [p[1] for p in prog]
    cols_r = [p[2] for p in prog]

    bars_r = ax2.barh(y, vals_r, height=0.60, color=cols_r, edgecolor="#0F172A", linewidth=0.8, zorder=3)
    bars_r[7].set_hatch("//")
    bars_r[8].set_linestyle("--")
    bars_r[8].set_edgecolor("#D97706")
    bars_r[8].set_linewidth(1.3)

    for i, (bar, v) in enumerate(zip(bars_r, vals_r)):
        suffix = ""
        if i == 5:
            suffix = " (Greedy CPU)"
        elif i == 6:
            suffix = " (88% of LLM p150)"
        elif i == 8:
            suffix = " (4-Beam Ceiling)"
        ax2.text(
            v + 1.1, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%{suffix}",
            va="center", ha="left", fontsize=7.6, fontweight="bold" if i >= 4 else "normal",
            color="#065F46" if i in (5, 6) else ("#B45309" if i == 8 else "#0F172A"),
        )

    ax2.axvline(vals_r[7], color="#0F172A", linestyle=":", linewidth=1.2, alpha=0.55, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([p[0] for p in prog], fontsize=7.8, fontweight="bold")
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Official Spider Dev Real SQLite Execution Accuracy (%)")
    ax2.set_title("From 21.3% -> 73.6% on Real Official Spider DBs (21.4 MB)\n(GRPO Greedy CPU 71.7% | EG-Beam-4 73.6% | 4-Beam Oracle 84.7%)", fontsize=10.8)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "10_h8_value_grounding_rlvr.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_10_h9_expanded_schemas_mbr(
    h7: Dict[str, Any],
    h8: Dict[str, Any],
    h9: Dict[str, Any],
    sp_exec: Dict[str, Any],
    inkling: Dict[str, Any],
    p3a_h9_onnx: Dict[str, Any],
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.4, 6.9), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})

    p3_h7 = h7["models"]["P3a_H7_19M"]
    p3_h8 = h8["models"]["P3a_H8_GRPO_19M"]
    p3_h8_rr = h9["models"]["P3a_H8_GRPO_with_Reranker"]
    p3_h9_sft = h9["models"]["P3a_H9_SFT_19M"]
    p3_h9 = h9["models"]["P3a_H9_GRPO_19M"]
    ink_ex = sp_exec["models"]["Inkling_2_Mini_26.4B_Paired150"]

    # --- Left Panel: Complete Phase 4 (H7) -> Phase 5 (H8) -> Phase 6 (H9) Progression at Fixed 21.39 MB ---
    cats = [
        "Spider Dev EX*\n(20 Real .sqlite DBs)",
        "Spider-Syn EX*\n(20 Real .sqlite DBs)",
        "Unseen Skeletons\n(H3 Compositional)",
        "Cross-Schema Safety\n(Synth / Spider avg)",
    ]
    v_h7 = [
        p3_h7["spider_v1_1_slice"]["spider_dev_beam4_forced"]["exec_raw_gold_pct"],
        p3_h7["spider_v1_1_slice"]["spider_syn_beam4_forced"]["exec_raw_gold_pct"],
        p3_h7["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        0.5 * (p3_h7["cross_schema_abstain"]["unseen_synth_100"]["refused_any_pct"] + p3_h7["cross_schema_abstain"]["spider_dev_100"]["refused_any_pct"]),
    ]
    v_h8 = [
        p3_h8_rr["spider_dev"]["mbr_ne_ex_pct"],
        p3_h8_rr["spider_syn"]["mbr_ne_ex_pct"],
        p3_h8["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        0.5 * (p3_h8["cross_schema_abstain_tau085"]["unseen_synth_100"]["refused_any_pct"] + p3_h8["cross_schema_abstain_tau085"]["spider_dev_100"]["refused_any_pct"]),
    ]
    v_h9_sft = [
        p3_h9_sft["spider_dev"]["mbr_ne_ex_pct"],
        p3_h9_sft["spider_syn"]["mbr_ne_ex_pct"],
        p3_h9_sft["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        0.5 * (p3_h9_sft["cross_schema_abstain_tau085"]["unseen_synth_100"]["refused_any_pct"] + p3_h9_sft["cross_schema_abstain_tau085"]["spider_dev_100"]["refused_any_pct"]),
    ]
    v_h9_grpo = [
        p3_h9["spider_dev"]["mbr_ne_ex_pct"],
        p3_h9["spider_syn"]["mbr_ne_ex_pct"],
        p3_h9["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        0.5 * (p3_h9["cross_schema_abstain_tau085"]["unseen_synth_100"]["refused_any_pct"] + p3_h9["cross_schema_abstain_tau085"]["spider_dev_100"]["refused_any_pct"]),
    ]
    v_ink = [
        ink_ex["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
        ink_ex["spider_syn_dev_tier1"]["paired_150"]["exec_raw_gold_pct"],
        inkling["synthetic_v2_validation"]["val_unseen_skeleton"]["exec_acc_pct"],
        None,
    ]

    x = np.arange(len(cats))
    w = 0.165
    series = [
        ("P3a_H7 (21.4 MB · 150 DBs)", v_h7, "#D1FAE5", "#34D399", False),
        ("P3a_H8_GRPO + MBR (21.4 MB)", v_h8, "#60A5FA", "#2563EB", False),
        ("P3a_H9_SFT + MBR (16k DBs)", v_h9_sft, "#34D399", "#059669", False),
        ("P3a_H9_GRPO + MBR (21.4 MB)", v_h9_grpo, "#047857", "#064E3B", False),
    ]
    offsets = [-2.0, -1.0, 0.0, 1.0]
    for idx, ((lbl, vals, fc, ec, _), off) in enumerate(zip(series, offsets)):
        bars = ax1.bar(
            x + off * w, vals, width=w, color=fc, edgecolor=ec,
            linewidth=1.1 if idx == 3 else 0.75, label=lbl, zorder=3,
        )
        if idx in (0, 3):
            for b in bars:
                h = b.get_height()
                ax1.text(
                    b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                    color="#065F46" if idx == 3 else "#475569",
                )

    ink_x = [i for i, v in enumerate(v_ink) if v is not None]
    ink_y = [v for v in v_ink if v is not None]
    b_ink = ax1.bar(
        [i + 2.0 * w for i in ink_x], ink_y, width=w, color="#0F172A", hatch="//",
        edgecolor="#000000", lw=1.0, label="Inkling-2-Mini (26.4B / 16.8 GB)", zorder=3,
    )
    for b in b_ink:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")

    ax1.annotate(
        "+11.0 pp Spider EX!\n(65.9% -> 76.8% MBR+NE)\n94% of 26.4B LLM on p150!",
        xy=(0 + 1.0 * w, v_h9_grpo[0] + 4.8),
        xytext=(0.35, 102.0),
        ha="center", fontsize=7.8, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )
    ax1.annotate(
        "100.0% H3 Skeletons!\n(+22.2 pp over 26.4B LLM!)",
        xy=(2 + 1.0 * w, 104.5),
        xytext=(2.15, 114.5),
        ha="center", fontsize=7.8, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Accuracy / Refusal Rate (%)")
    ax1.set_ylim(0, 126)
    ax1.set_title("Phase 6 (H9): 16,300+ Real Schemas + Value Grounding + GRPO + Bayesian MBR+NE\n(*Fixed 21.39 MB INT8 Model Size; 0 Extra Reranker Bytes; 0% Spider Dev Leakage)", fontsize=10.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.9)
    ax1.set_axisbelow(True)

    # --- Right Panel: Full Spider Dev EX Frontier (21.3% -> 76.8% MBR+NE -> 89.4% Orac8 vs 78.0% 26.4B LLM) ---
    m_ex = sp_exec["models"]
    h9_cpu_ex = p3a_h9_onnx["spider_real_exec_int8_cpu"]["spider_dev"]["exec_raw_gold_pct"]
    h9_cpu_ms = p3a_h9_onnx["spider_real_exec_int8_cpu"]["spider_dev"]["p50_ms"]
    prog = [
        ("P0 Heuristic (0 MB)", m_ex["P0_Heuristic_0M"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"], "#94A3B8"),
        ("P3a_H6 INT8 (21.4 MB)", m_ex["P3a_H6_19M_ONNX_INT8_CPU_21.4MB"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"], "#A7F3D0"),
        ("P3a_H7 INT8 (21.4 MB)", m_ex["P3a_H7_19M_ONNX_INT8_CPU_21.4MB"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"], "#6EE7B7"),
        ("S4_H8 EG-B4 (15.0 MB)", h8["models"]["S4_H8_13M_KD"]["spider_v1_1_exec"]["spider_dev"]["eg_beam4_exec_raw_pct"], "#3B82F6"),
        ("P3a_H8_GRPO INT8 CPU", h8["models"]["P3a_H8_GRPO_19M"]["spider_v1_1_exec"]["spider_dev"]["greedy_exec_raw_pct"], "#34D399"),
        (f"P3a_H9_GRPO INT8 CPU\n(21.4 MB · {h9_cpu_ms:.1f} ms)", h9_cpu_ex, "#10B981"),
        ("P3a_H9_GRPO Beam-8\n(21.4 MB · 16k+RLVR)", p3_h9["spider_dev"]["beam8_top1_ex_pct"], "#059669"),
        ("P3a_H9_GRPO + MBR+NE\n(21.4 MB · 0 extra B)", p3_h9["spider_dev"]["mbr_ne_ex_pct"], "#047857"),
        ("Inkling-2-Mini (p150)\n(16,845 MB · 10.7 s)", ink_ex["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#0F172A"),
        ("P3a_H9 Beam-8 Oracle\n(21.4 MB · Ceiling)", p3_h9["spider_dev"]["oracle_beam8_ex_pct"], "#FEF3C7"),
    ]
    y = np.arange(len(prog))
    vals_r = [p[1] for p in prog]
    cols_r = [p[2] for p in prog]

    bars_r = ax2.barh(y, vals_r, height=0.62, color=cols_r, edgecolor="#0F172A", linewidth=0.8, zorder=3)
    bars_r[8].set_hatch("//")
    bars_r[9].set_linestyle("--")
    bars_r[9].set_edgecolor("#D97706")
    bars_r[9].set_linewidth(1.3)

    for i, (bar, v) in enumerate(zip(bars_r, vals_r)):
        suffix = ""
        if i == 5:
            suffix = " (Greedy CPU)"
        elif i == 7:
            suffix = " (p150: 73.3% = 94% LLM)"
        elif i == 9:
            suffix = " (8-Beam Ceiling)"
        ax2.text(
            v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%{suffix}",
            va="center", ha="left", fontsize=7.4, fontweight="bold" if i >= 5 else "normal",
            color="#065F46" if i in (5, 6, 7) else ("#B45309" if i == 9 else "#0F172A"),
        )

    ax2.axvline(vals_r[8], color="#0F172A", linestyle=":", linewidth=1.2, alpha=0.55, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([p[0] for p in prog], fontsize=7.6, fontweight="bold")
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Official Spider Dev Real SQLite Execution Accuracy (%)")
    ax2.set_title("21.4 MB Specialist Closing In on 26.4B LLM (Official Spider Dev)\n(76.8% MBR+NE vs 78.0% 26.4B LLM | 89.4% Beam-8 Oracle)", fontsize=10.8)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "11_h9_expanded_schemas_mbr.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_11_h10_modern_encoders(
    h9: Dict[str, Any],
    h10: Dict[str, Any],
    sp_exec: Dict[str, Any],
    p3a_h9_onnx: Dict[str, Any],
    ec_onnx: Dict[str, Any],
    ub_onnx: Dict[str, Any],
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.05]})

    m10 = h10["models"]
    p3_h9 = h9["models"]["P3a_H9_GRPO_19M"]
    ink_ex = sp_exec["models"]["Inkling_2_Mini_26.4B_Paired150"]

    # --- Left Panel: 4-Way Modern Encoder Bake-Off + GRPO Boost (Official Spider Dev & Spider-Syn) ---
    labels = [
        "Ettin-32M\n(37.4M · SFT)",
        "Ettin-68M\n(80.4M · SFT)",
        "EdgeCoder-31M\n(36.5M · SFT)",
        "EdgeCoder-31M\n+ GRPO",
        "P3a_H9 ELECTRA\n(18.9M · GRPO)",
        "UltraBERT-150M\n(163.4M · SFT)",
        "UltraBERT-150M\n+ GRPO",
    ]
    sp_dev_best = [
        m10["M2_Ettin_32M"]["spider_dev"]["beam8_top1_ex_pct"],
        m10["M3_Ettin_68M"]["spider_dev"]["beam8_top1_ex_pct"],
        m10["M1_EdgeCoder_31M"]["spider_dev"]["beam8_top1_ex_pct"],
        m10["M1_EdgeCoder_31M_GRPO"]["spider_dev"]["mbr_ne_ex_pct"],
        p3_h9["spider_dev"]["mbr_ne_ex_pct"],
        m10["M4_UltraBERT_150M"]["spider_dev"]["beam8_top1_ex_pct"],
        m10["M4_UltraBERT_150M_GRPO"]["spider_dev"]["beam8_top1_ex_pct"],
    ]
    sp_syn_best = [
        m10["M2_Ettin_32M"]["spider_syn"]["beam8_top1_ex_pct"],
        m10["M3_Ettin_68M"]["spider_syn"]["beam8_top1_ex_pct"],
        m10["M1_EdgeCoder_31M"]["spider_syn"]["mbr_ne_ex_pct"],
        m10["M1_EdgeCoder_31M_GRPO"]["spider_syn"]["mbr_ne_ex_pct"],
        p3_h9["spider_syn"]["mbr_ne_ex_pct"],
        m10["M4_UltraBERT_150M"]["spider_syn"]["beam8_top1_ex_pct"],
        m10["M4_UltraBERT_150M_GRPO"]["spider_syn"]["beam8_top1_ex_pct"],
    ]
    orac8_dev = [
        m10["M2_Ettin_32M"]["spider_dev"]["oracle_beam8_ex_pct"],
        m10["M3_Ettin_68M"]["spider_dev"]["oracle_beam8_ex_pct"],
        m10["M1_EdgeCoder_31M"]["spider_dev"]["oracle_beam8_ex_pct"],
        m10["M1_EdgeCoder_31M_GRPO"]["spider_dev"]["oracle_beam8_ex_pct"],
        p3_h9["spider_dev"]["oracle_beam8_ex_pct"],
        m10["M4_UltraBERT_150M"]["spider_dev"]["oracle_beam8_ex_pct"],
        m10["M4_UltraBERT_150M_GRPO"]["spider_dev"]["oracle_beam8_ex_pct"],
    ]

    x = np.arange(len(labels))
    w = 0.34
    dev_cols = ["#93C5FD", "#60A5FA", "#A5B4FC", "#4F46E5", "#10B981", "#F59E0B", "#DC2626"]
    syn_cols = ["#DBEAFE", "#BFDBFE", "#E0E7FF", "#818CF8", "#6EE7B7", "#FDE68A", "#FCA5A5"]

    b_dev = ax1.bar(x - w / 2, sp_dev_best, width=w, color=dev_cols, edgecolor="#0F172A", lw=0.8, label="Spider Dev Best EX (n=583)", zorder=3)
    b_syn = ax1.bar(x + w / 2, sp_syn_best, width=w, color=syn_cols, edgecolor="#334155", lw=0.7, hatch="..", label="Spider-Syn Best EX (n=570)", zorder=3)
    ax1.plot(x - w / 2, orac8_dev, "D--", color="#B45309", lw=1.4, ms=6.0, label="Spider Dev Beam-8 Oracle (%)", zorder=5)

    for i, bar in enumerate(b_dev):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold" if i in (4, 6) else "normal",
                 color="#991B1B" if i == 6 else ("#065F46" if i == 4 else "#0F172A"))
    for i, bar in enumerate(b_syn):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=6.9, color="#334155")
    for xi, yi in zip(x - w / 2, orac8_dev):
        ax1.text(xi, yi + 1.6, f"{yi:.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#B45309")

    ax1.axhline(80.0, color="#DC2626", linestyle="--", lw=1.3, alpha=0.75, zorder=2, label="80.0% Unseen-DB Milestone")
    ax1.axhline(ink_ex["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], color="#0F172A", linestyle=":", lw=1.2, alpha=0.65, zorder=2, label="26.4B Inkling-2-Mini (78.0% p150)")

    ax1.annotate(
        "80.62% Official Spider Dev!\n(92.1% Orac8 · 67.2% Spider-Syn\n100% H3 · 100%/93% Safety)",
        xy=(6 - w / 2, sp_dev_best[6] + 3.5),
        xytext=(4.3, 103.5),
        ha="center", fontsize=7.6, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#DC2626", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.4, fontweight="bold")
    ax1.set_ylabel("Official Real SQLite Execution Accuracy (%)")
    ax1.set_ylim(35, 114)
    ax1.set_title("Phase 7 (H10): 4-Way Modern Encoder Bake-Off + Execution-Verified GRPO\n(16,350 Real Schemas + Value Grounding; 0% Spider Dev Peeking)", fontsize=10.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.6)
    ax1.set_axisbelow(True)

    # --- Right Panel: 2-Tier Pure-CPU Size-Accuracy Frontier + UltraBERT SwiGLU W4A32 Fix ---
    m_ex = sp_exec["models"]
    h9_cpu = p3a_h9_onnx["spider_real_exec_int8_cpu"]["spider_dev"]
    ec_int8 = ec_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_dev_tier1"]
    ec_sz = ec_onnx["artifact_sizes"]["int8_bundle"]["total_with_tokenizer_mb"]
    ub_fp32 = ub_onnx["cpu_benchmarks"]["onnx_fp32_cpu"]["spider_dev_tier1"]
    ub_fp32_sz = ub_onnx["artifact_sizes"]["fp32_bundle"]["total_with_tokenizer_mb"]
    ub_int8 = ub_onnx["cpu_benchmarks"]["onnx_int8_cpu"]["spider_dev_tier1"]
    ub_int8_sz = ub_onnx["artifact_sizes"]["int8_bundle"]["total_with_tokenizer_mb"]
    ub_w4 = ub_onnx["cpu_benchmarks"]["onnx_w4a32_cpu"]["spider_dev_tier1"]
    ub_w4_sz = ub_onnx["artifact_sizes"]["onnx_w4a32_cpu"]["total_with_tokenizer_mb"]
    ub_w4e4 = ub_onnx["cpu_benchmarks"]["onnx_w4a32_emb_int4_cpu"]["spider_dev_tier1"]
    ub_w4e4_sz = ub_onnx["artifact_sizes"]["onnx_w4a32_emb_int4_cpu"]["total_with_tokenizer_mb"]

    pts = [
        ("S2_9M INT8\n(10.6 MB · 7.3 ms)", 10.56, m_ex["S2_9M_ONNX_INT8_CPU_10.6MB"]["spider_dev_tier1"]["full"]["exec_raw_gold_pct"], "#60A5FA", "o"),
        ("S4_H8 INT8\n(15.0 MB · 11.4 ms)", 14.95, 62.26, "#2563EB", "o"),
        ("P3a_H9_GRPO INT8\n(21.4 MB · 17.3 ms)", 21.39, h9_cpu["exec_raw_gold_pct"], "#10B981", "s"),
        ("P3a_H9 + MBR+NE\n(21.4 MB)", 21.39, p3_h9["spider_dev"]["mbr_ne_ex_pct"], "#047857", "D"),
        ("EdgeCoder-31M INT8\n(53.8 MB · 22.2 ms)", ec_sz, ec_int8["ex_raw_gold_pct"], "#6366F1", "^"),
        ("UltraBERT W4A32+Emb4\n(103.5 MB · 99.9 ms)", ub_w4e4_sz, ub_w4e4["ex_raw_gold_pct"], "#EA580C", "s"),
        ("UltraBERT + B8\n(103.5 MB W4E4 / FP32)", ub_w4e4_sz, m10["M4_UltraBERT_150M_GRPO"]["spider_dev"]["beam8_top1_ex_pct"], "#DC2626", "*"),
        ("UltraBERT W4A32\n(227.3 MB · 94.3 ms)", ub_w4_sz, ub_w4["ex_raw_gold_pct"], "#F59E0B", "o"),
        ("Inkling-2-Mini (26.4B)\n(16,845 MB · 10.7 s)", 16845.0, ink_ex["spider_dev_tier1"]["paired_150"]["exec_raw_gold_pct"], "#0F172A", "P"),
    ]

    # Plot Pareto envelope line (best achievable at each size tier)
    pareto_x = [10.56, 14.95, 21.39, ub_w4e4_sz, ub_fp32_sz]
    pareto_y = [43.22, 62.26, p3_h9["spider_dev"]["mbr_ne_ex_pct"], m10["M4_UltraBERT_150M_GRPO"]["spider_dev"]["beam8_top1_ex_pct"], m10["M4_UltraBERT_150M_GRPO"]["spider_dev"]["beam8_top1_ex_pct"]]
    ax2.plot(pareto_x, pareto_y, "-", lw=2.2, color="#059669", alpha=0.55, zorder=2, label="2-Tier Pure-CPU Pareto Frontier")

    for lbl, sz, ex, col, mk in pts:
        ms = 14 if mk == "*" else 9
        ax2.scatter([sz], [ex], color=col, marker=mk, s=ms**2, edgecolor="#0F172A", lw=0.8, zorder=4)

    # Show SwiGLU naive W8A8 collapse & W4A32+Emb4 rescue arrow!
    ax2.scatter([ub_int8_sz], [ub_int8["ex_raw_gold_pct"]], color="#EF4444", marker="X", s=130, edgecolor="#7F1D1D", lw=1.0, zorder=5,
                label="UltraBERT Naive W8A8 Collapse (25.4%)")
    ax2.annotate(
        "SwiGLU A8 Collapse (25.4%)\nRescued by W4A32+Emb4 -> 78.9%!\n(103.5 MB · 99.9 ms · 6.1x < FP32)",
        xy=(ub_w4e4_sz, ub_w4e4["ex_raw_gold_pct"] - 1.8),
        xytext=(340.0, 42.0),
        ha="center", fontsize=7.3, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#EA580C", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.3, connectionstyle="arc3,rad=-0.18"),
    )
    ax2.annotate("", xy=(ub_int8_sz + 8, ub_int8["ex_raw_gold_pct"] + 2.0), xytext=(280.0, 36.0),
                 arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.1, ls="--"))

    # Clean point annotations
    ax2.annotate("Tier 1 Browser Champion\nP3a_H9 (21.4 MB · 17.3 ms)\n72.7% CPU / 76.8% MBR",
                 xy=(21.39, 76.84), xytext=(30.0, 92.0), ha="center", fontsize=7.3, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=1.0),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1))
    ax2.annotate("Tier 2 Desktop Champion\nUltraBERT W4E4 (103.5 MB)\n78.9% CPU / 80.6% B8!",
                 xy=(ub_w4e4_sz, 80.62), xytext=(780.0, 94.5), ha="center", fontsize=7.4, fontweight="bold", color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#DC2626", lw=1.0),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1))
    ax2.annotate("EdgeCoder-31M\n(53.8 MB INT8)\n69.8% CPU",
                 xy=(ec_sz, ec_int8["ex_raw_gold_pct"]), xytext=(42.0, 54.0), ha="center", fontsize=7.0, color="#3730A3",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#EEF2FF", ec="#818CF8", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#6366F1", lw=0.9))
    ax2.annotate("26.4B Inkling-2-Mini\n(16.8 GB · 10.7 s)\n78.0% p150",
                 xy=(16845.0, 78.0), xytext=(5500.0, 62.0), ha="center", fontsize=7.2, fontweight="bold", color="#0F172A",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#475569", lw=1.0),
                 arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.1))

    ax2.axhline(80.0, color="#DC2626", linestyle="--", lw=1.2, alpha=0.65, zorder=1)
    ax2.set_xscale("log")
    ax2.set_xlim(7, 32000)
    ax2.set_ylim(18, 105)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} MB" if v >= 1 else f"{v:.1f} MB"))
    ax2.set_xlabel("Real On-Disk Deployment Bundle Size (MB, Log Scale, incl. Tokenizer)")
    ax2.set_ylabel("Official Spider Dev Real SQLite EX (%)")
    ax2.set_title("2-Tier Local CPU Frontier & SwiGLU Weight-Only Quantization Fix\n(21.4 MB Browser vs 103.5 MB Desktop vs 16,845 MB 26.4B LLM)", fontsize=10.5)
    ax2.legend(loc="lower left", fontsize=7.6)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "12_h10_modern_encoders_frontier.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_12_four_suite_benchmark(four_suite: Dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.32, 1.0]})

    m = four_suite["models"]
    order = [
        ("P3a_H9_GRPO_19M", "P3a_H9 (Track A)\n18.9M · 21.4 MB", True),
        ("M4_UltraBERT_150M_GRPO", "UltraBERT (Track A)\n163M · 103.5 MB", True),
        ("Qwen3.5_0.8B_ZeroShot", "Qwen3.5-0.8B\n853M · ~456 MB Q4", False),
        ("LFM2.5_1.2B_ZeroShot", "LFM2.5-1.2B\n1.17B · ~625 MB Q4", False),
        ("Qwen3.5_2B_ZeroShot", "Qwen3.5-2B\n2.21B · ~1.18 GB Q4", False),
        ("Gemma4_E2B_ZeroShot", "Gemma 4 E2B\n5.10B · ~2.73 GB Q4", False),
    ]

    labels = [o[1] for o in order]
    sp_t1 = [m[k]["spider_dev"]["tier1_best_ex_pct" if is_a else "tier1_ex_pct"] for k, _, is_a in order]
    sp_full = [m[k]["spider_dev"]["full_best_ex_pct" if is_a else "full_ex_pct"] for k, _, is_a in order]
    syn_t1 = [m[k]["spider_syn"]["tier1_best_ex_pct" if is_a else "tier1_ex_pct"] for k, _, is_a in order]
    bird_ev = [
        m[k]["bird_dev"]["with_evidence"]["full_1534_best_ex_pct" if is_a else "ex_pct"]
        for k, _, is_a in order
    ]
    s2_ex = [
        m[k]["spider2_lite_local"]["best_ex_pct" if is_a else "ex_pct"]
        for k, _, is_a in order
    ]

    x = np.arange(len(order))
    w = 0.195
    b1 = ax1.bar(x - 1.5 * w, sp_t1, width=w, color="#059669", edgecolor="#0F172A", lw=0.7, label="Spider 1.0 Tier-1 EX (n=583)", zorder=3)
    b2 = ax1.bar(x - 0.5 * w, sp_full, width=w, color="#2563EB", edgecolor="#0F172A", lw=0.7, label="Spider 1.0 Full EX (n=1,034)", zorder=3)
    b3 = ax1.bar(x + 0.5 * w, syn_t1, width=w, color="#10B981", hatch="..", edgecolor="#0F172A", lw=0.7, label="Spider-Syn Tier-1 EX (n=570)", zorder=3)
    b4 = ax1.bar(x + 1.5 * w, bird_ev, width=w, color="#EA580C", edgecolor="#0F172A", lw=0.7, label="BIRD Dev With-Ev EX (n=1,534)", zorder=3)

    for bars, col in [(b1, "#065F46"), (b2, "#1E3A8A"), (b3, "#047857"), (b4, "#9A3412")]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col,
            )

    # Subtle separator between Track A & Track B
    ax1.axvline(1.5, color="#64748B", linestyle="--", lw=1.2, alpha=0.6, zorder=2)
    ax1.text(0.5, 105.5, "Track A: Neuro-Symbolic Pointer-IR\n(Beats 5.1B Gemma 4 on Tier-1 SQL!)",
             ha="center", va="center", fontsize=7.5, fontweight="bold", color="#065F46",
             bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=1.0))
    ax1.text(3.55, 105.5, "Track B: Zero-Shot 2026 Causal LLMs (E9b)\n(Tier-2 SQL + BIRD Evidence Advantage >= 2B)",
             ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1E3A8A",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#3B82F6", lw=1.0))

    # Spider 2.0-Lite 2-line summary box cleanly inside axes
    s2_str = (
        "Spider 2.0-Lite Local SQLite (n=135, Enterprise Multi-CTE):\n"
        f"P3a_H9 {s2_ex[0]:.1f}% (2/135) · UltraBERT {s2_ex[1]:.1f}% (2/135) · "
        f"Qwen3.5/LFM2.5 0.0% (0/135) · Gemma 4 E2B {s2_ex[5]:.1f}% (3/135)"
    )
    ax1.text(
        2.5, 93.0, s2_str, ha="center", va="center", fontsize=6.9, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8", lw=0.9),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.3, fontweight="bold")
    ax1.set_ylabel("Official Real SQLite Execution Accuracy (%)")
    ax1.set_ylim(0, 117)
    ax1.set_title("Phase 8 (E9b): 4-Suite Standing Benchmark — Track A vs. 2026 Zero-Shot Causal LLMs\n(22,422 Live SQLite Executions; 0% Dev Peeking; test_sealed.jsonl Frozen)", fontsize=10.3)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.8)
    ax1.set_axisbelow(True)

    # --- Right Panel: SQL Execution Validity Across Suites (Why EBNF Masking Dominates <2B) ---
    val_sp = [m[k]["spider_dev"]["exec_valid_pct"] for k, _, _ in order]
    val_bird = [m[k]["bird_dev"]["with_evidence"]["exec_valid_pct"] for k, _, _ in order]
    val_s2 = [m[k]["spider2_lite_local"]["exec_valid_pct"] for k, _, _ in order]

    y = np.arange(len(order))
    h_bar = 0.25
    ax2.barh(y + h_bar, val_sp, height=h_bar, color="#2563EB", edgecolor="#0F172A", lw=0.6, label="Spider 1.0 Valid SQL (%)", zorder=3)
    ax2.barh(y, val_bird, height=h_bar, color="#EA580C", edgecolor="#0F172A", lw=0.6, label="BIRD Dev Valid SQL (%)", zorder=3)
    ax2.barh(y - h_bar, val_s2, height=h_bar, color="#7C3AED", edgecolor="#0F172A", lw=0.6, label="Spider 2.0-Lite Valid SQL (%)", zorder=3)

    for i in range(len(order)):
        ax2.text(val_sp[i] + 1.0, y[i] + h_bar, f"{val_sp[i]:.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold", color="#1E3A8A")
        ax2.text(val_bird[i] + 1.0, y[i], f"{val_bird[i]:.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold", color="#9A3412")
        ax2.text(val_s2[i] + 1.0, y[i] - h_bar, f"{val_s2[i]:.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold", color="#5B21B6")

    ax2.axhline(1.5, color="#64748B", linestyle="--", lw=1.2, alpha=0.6, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([o[1] for o in order], fontsize=7.4, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Executable Read-Only SQLite Validity Rate (%)")
    ax2.set_title("Executable SQL Validity Across Unseen Schemas\n(21.4 MB EBNF Grammar Mask vs. Unconstrained 0.8B–5.1B LLMs)", fontsize=10.3)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=7.8)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "13_e9b_four_suite_benchmark.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_13_h11_pointer_ir_v12(four_suite: Dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 6.9), dpi=300, gridspec_kw={"width_ratios": [1.30, 1.0]})

    m = four_suite["models"]
    p_old = m["P3a_H9_GRPO_19M"]
    p_new = m["P3a_H11_v12_19M_GRPO"]
    u_old = m["M4_UltraBERT_150M_GRPO"]
    u_new = m["M4_UltraBERT_v12_150M_GRPO"]
    q2 = m["Qwen3.5_2B_ZeroShot"]
    g4 = m["Gemma4_E2B_ZeroShot"]

    # --- Left Panel: v1.1 -> v1.2 Breakthrough across Full Spider, Tier-1 Spider, Full Syn & BIRD ---
    suites = [
        "Full Spider 1.0\n(n=1,034)",
        "Spider 1.0 Tier-1\n(n=583)",
        "Full Spider-Syn\n(n=1,034)",
        "BIRD Dev With-Ev\n(n=1,534)",
    ]
    v_p_old = [
        p_old["spider_dev"]["full_best_ex_pct"],
        p_old["spider_dev"]["tier1_best_ex_pct"],
        p_old["spider_syn"]["full_best_ex_pct"],
        p_old["bird_dev"]["with_evidence"]["full_1534_best_ex_pct"],
    ]
    v_p_new = [
        p_new["spider_dev"]["full_best_ex_pct"],
        p_new["spider_dev"]["tier1_best_ex_pct"],
        p_new["spider_syn"]["full_best_ex_pct"],
        p_new["bird_dev"]["with_evidence"]["full_1534_best_ex_pct"],
    ]
    v_u_old = [
        u_old["spider_dev"]["full_best_ex_pct"],
        u_old["spider_dev"]["tier1_best_ex_pct"],
        u_old["spider_syn"]["full_best_ex_pct"],
        u_old["bird_dev"]["with_evidence"]["full_1534_best_ex_pct"],
    ]
    v_u_new = [
        u_new["spider_dev"]["full_best_ex_pct"],
        u_new["spider_dev"]["tier1_best_ex_pct"],
        u_new["spider_syn"]["full_best_ex_pct"],
        u_new["bird_dev"]["with_evidence"]["full_1534_best_ex_pct"],
    ]
    v_q2 = [
        q2["spider_dev"]["full_ex_pct"],
        q2["spider_dev"]["tier1_ex_pct"],
        q2["spider_syn"]["full_ex_pct"],
        q2["bird_dev"]["with_evidence"]["ex_pct"],
    ]
    v_g4 = [
        g4["spider_dev"]["full_ex_pct"],
        g4["spider_dev"]["tier1_ex_pct"],
        g4["spider_syn"]["full_ex_pct"],
        g4["bird_dev"]["with_evidence"]["ex_pct"],
    ]

    x = np.arange(len(suites))
    w = 0.135
    ax1.bar(x - 2.5 * w, v_p_old, width=w, color="#A7F3D0", edgecolor="#059669", lw=0.7, label="P3a v1.1 (21.4 MB)", zorder=3)
    bp = ax1.bar(x - 1.5 * w, v_p_new, width=w, color="#059669", edgecolor="#064E3B", lw=0.9, label="P3a v1.2 Tier-1.5 (21.0 MB)", zorder=3)
    ax1.bar(x - 0.5 * w, v_u_old, width=w, color="#BFDBFE", edgecolor="#2563EB", lw=0.7, label="UltraBERT v1.1 (103.5 MB)", zorder=3)
    bu = ax1.bar(x + 0.5 * w, v_u_new, width=w, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.9, label="UltraBERT v1.2 Tier-1.5 (104.3 MB)", zorder=3)
    bq = ax1.bar(x + 1.5 * w, v_q2, width=w, color="#94A3B8", edgecolor="#334155", lw=0.7, label="Qwen3.5-2B Zero-Shot (~1.18 GB)", zorder=3)
    bg = ax1.bar(x + 2.5 * w, v_g4, width=w, color="#1E293B", hatch="//", edgecolor="#000000", lw=0.8, label="Gemma 4 E2B Zero-Shot (~2.73 GB)", zorder=3)

    for bars, col in [(bp, "#065F46"), (bu, "#1E3A8A"), (bg, "#0F172A")]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col,
            )

    # Clean lift badges above the 3 biggest breakthroughs
    ax1.annotate(
        "UltraBERT +16.9 pp!\nP3a +15.3 pp!",
        xy=(0 + 0.5 * w, v_u_new[0] + 6.0),
        xytext=(0.0, 95.0),
        ha="center", fontsize=7.6, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#2563EB", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.1),
    )
    ax1.annotate(
        "P3a 21 MB = 55.7%!\n(+14.3 pp; ~ties 5.1B!)",
        xy=(2 - 1.5 * w, v_p_new[2] + 6.0),
        xytext=(1.95, 95.0),
        ha="center", fontsize=7.6, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#059669", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.1),
    )
    ax1.annotate(
        "BIRD: UltraBERT +8.1 pp\n(26.2% > Qwen3.5-2B!)\nP3a +12.0 pp (2.14x!)",
        xy=(3 + 0.5 * w, v_u_new[3] + 6.0),
        xytext=(3.0, 68.0),
        ha="center", fontsize=7.3, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#EA580C", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#9A3412", lw=1.1),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(suites, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Official Real SQLite Execution Accuracy (%)")
    ax1.set_ylim(0, 110)
    ax1.set_title("Phase 9 (H11): Pointer-IR v1.2 ('Tier-1.5') Jump Across Standing Benchmarks\n(+17 Fixed Tokens / ~10 KB; 0% Dev Peeking; test_sealed.jsonl Frozen)", fontsize=10.3)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7.4)
    ax1.set_axisbelow(True)

    # --- Right Panel: Full Spider 1.0 (n=1,034) Size vs Accuracy Pareto Frontier ---
    pts = [
        ("P3a v1.1\n(21.4 MB)", 21.39, p_old["spider_dev"]["full_best_ex_pct"], "#6EE7B7", "o", (8, -16)),
        ("P3a v1.2\n(21.0 MB)", 20.96, p_new["spider_dev"]["full_best_ex_pct"], "#059669", "*", (10, 6)),
        ("UltraBERT v1.1\n(103.5 MB)", 103.54, u_old["spider_dev"]["full_best_ex_pct"], "#93C5FD", "o", (8, -16)),
        ("UltraBERT v1.2\n(104.3 MB)", 104.29, u_new["spider_dev"]["full_best_ex_pct"], "#1D4ED8", "*", (10, 6)),
        ("Qwen3.5-0.8B\n(~456 MB Q4)", 456.0, m["Qwen3.5_0.8B_ZeroShot"]["spider_dev"]["full_ex_pct"], "#F59E0B", "s", (8, -4)),
        ("LFM2.5-1.2B\n(~625 MB Q4)", 625.0, m["LFM2.5_1.2B_ZeroShot"]["spider_dev"]["full_ex_pct"], "#EF4444", "s", (8, -8)),
        ("Qwen3.5-2B\n(~1.18 GB Q4)", 1180.0, q2["spider_dev"]["full_ex_pct"], "#64748B", "s", (10, -14)),
        ("Gemma 4 E2B\n(~2.73 GB Q4)", 2730.0, g4["spider_dev"]["full_ex_pct"], "#0F172A", "D", (-68, 8)),
    ]

    # Arrows showing v1.1 -> v1.2 vertical jumps at fixed size!
    ax2.annotate("", xy=(20.96, p_new["spider_dev"]["full_best_ex_pct"] - 1.5), xytext=(21.39, p_old["spider_dev"]["full_best_ex_pct"] + 1.5),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=2.0))
    ax2.annotate("", xy=(104.29, u_new["spider_dev"]["full_best_ex_pct"] - 1.5), xytext=(103.54, u_old["spider_dev"]["full_best_ex_pct"] + 1.5),
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=2.0))

    # Pareto frontier line (21 MB v1.2 -> 104 MB v1.2 -> 2.73 GB Gemma 4)
    ax2.plot(
        [20.96, 104.29, 2730.0],
        [p_new["spider_dev"]["full_best_ex_pct"], u_new["spider_dev"]["full_best_ex_pct"], g4["spider_dev"]["full_ex_pct"]],
        linestyle="--", color="#0F172A", lw=1.3, alpha=0.55, label="Full Spider 1.0 Pareto Frontier", zorder=2,
    )

    for lbl, mb, ex, col, mk, (dx, dy) in pts:
        sz = 220 if mk == "*" else 95
        ax2.scatter([mb], [ex], s=sz, c=col, marker=mk, edgecolors="#0F172A", linewidths=1.0, zorder=4)
        ax2.annotate(
            f"{lbl}\n{ex:.1f}%",
            xy=(mb, ex),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            fontweight="bold" if mk in ("*", "D") else "normal",
            color="#0F172A",
        )

    s2_box = (
        "Spider 2.0-Lite Local SQLite (n=135):\n"
        f"UltraBERT v1.2 = {u_new['spider2_lite_local']['best_ex_pct']:.2f}% (3/135, ties 5.1B Gemma 4!)\n"
        f"Valid SQL: UltraBERT v1.2 97.3% Spider · 87.2% BIRD · 59.3% S2"
    )
    ax2.text(
        0.50, 0.08, s2_box, transform=ax2.transAxes, ha="center", va="bottom",
        fontsize=7.1, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#94A3B8", lw=0.9),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(10, 6000)
    ax2.set_ylim(18, 86)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} MB" if v >= 1 else f"{v:.1f} MB"))
    ax2.set_xlabel("Deployed Quantized Model Size (MB, Log Scale)")
    ax2.set_ylabel("Full Official Spider 1.0 Dev EX (n=1,034, %)")
    ax2.set_title("Full Spider 1.0 Pareto Frontier: Tiny v1.2 vs. 2026 LLMs\n(104 MB UltraBERT Reaches 98.3% of 5.1B Gemma 4 at 26x Smaller Size)", fontsize=10.3)
    ax2.legend(loc="upper left", fontsize=7.6)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "14_h11_pointer_ir_v12_tier15.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_14_e9a_t5gemma2_frontier(four_suite: Dict[str, Any]) -> Path:
    """Phase 10 (E9a): Track B T5Gemma 2 (270M-270M) SFT vs GRPO & 2-Track Pareto Frontier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.9), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})

    m = four_suite["models"]
    p12 = m["P3a_H11_v12_19M_GRPO"]
    u12 = m["M4_UltraBERT_v12_150M_GRPO"]
    t5s = m["T5Gemma2_270M_SFT"]
    t5g = m["T5Gemma2_270M_GRPO"]
    q2 = m["Qwen3.5_2B_ZeroShot"]
    g4 = m["Gemma4_E2B_ZeroShot"]

    # --- Left Panel: 2-Track Comparison Across 4 Standing Suites ---
    suites = [
        "Full Spider 1.0\n(n=1,034)",
        "Spider 1.0 Tier-1\n(n=583)",
        "Full Spider-Syn\n(n=1,034)",
        "BIRD Dev With-Ev\n(n=1,534)",
    ]
    v_p12 = [
        p12["spider_dev"]["full_best_ex_pct"],
        p12["spider_dev"]["tier1_best_ex_pct"],
        p12["spider_syn"]["full_best_ex_pct"],
        p12["bird_dev"]["with_evidence"]["full_1534_best_ex_pct"],
    ]
    v_u12 = [
        u12["spider_dev"]["full_best_ex_pct"],
        u12["spider_dev"]["tier1_best_ex_pct"],
        u12["spider_syn"]["full_best_ex_pct"],
        u12["bird_dev"]["with_evidence"]["full_1534_best_ex_pct"],
    ]
    v_t5s = [
        t5s["spider_dev"]["full_ex_pct"],
        t5s["spider_dev"]["tier1_ex_pct"],
        t5s["spider_syn"]["full_ex_pct"],
        t5s["bird_dev"]["with_evidence"]["ex_pct"],
    ]
    v_t5g = [
        t5g["spider_dev"]["full_ex_pct"],
        t5g["spider_dev"]["tier1_ex_pct"],
        t5g["spider_syn"]["full_ex_pct"],
        t5g["bird_dev"]["with_evidence"]["ex_pct"],
    ]
    v_q2 = [
        q2["spider_dev"]["full_ex_pct"],
        q2["spider_dev"]["tier1_ex_pct"],
        q2["spider_syn"]["full_ex_pct"],
        q2["bird_dev"]["with_evidence"]["ex_pct"],
    ]
    v_g4 = [
        g4["spider_dev"]["full_ex_pct"],
        g4["spider_dev"]["tier1_ex_pct"],
        g4["spider_syn"]["full_ex_pct"],
        g4["bird_dev"]["with_evidence"]["ex_pct"],
    ]

    x = np.arange(len(suites))
    w = 0.135
    ax1.bar(x - 2.5 * w, v_p12, width=w, color="#059669", edgecolor="#064E3B", lw=0.8, label="Track A: P3a v1.2 (21.0 MB · 19 ms CPU)", zorder=3)
    bu = ax1.bar(x - 1.5 * w, v_u12, width=w, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.8, label="Track A: UltraBERT v1.2 (104.3 MB · 70 ms CPU)", zorder=3)
    bt = ax1.bar(x - 0.5 * w, v_t5s, width=w, color="#7C3AED", edgecolor="#4C1D95", lw=1.0, label="Track B: T5Gemma2 SFT (~192 MB Q4 text · 1.1 s CPU)", zorder=3)
    ax1.bar(x + 0.5 * w, v_t5g, width=w, color="#DDD6FE", edgecolor="#7C3AED", lw=0.8, hatch="..", label="Track B: T5Gemma2 GRPO (Raw-SQL KL drift)", zorder=3)
    ax1.bar(x + 1.5 * w, v_q2, width=w, color="#94A3B8", edgecolor="#334155", lw=0.7, label="Qwen3.5-2B Zero-Shot (~1.18 GB Q4)", zorder=3)
    bg = ax1.bar(x + 2.5 * w, v_g4, width=w, color="#1E293B", hatch="//", edgecolor="#000000", lw=0.8, label="Gemma 4 E2B Zero-Shot (~2.73 GB Q4)", zorder=3)

    for bars, col, dy_lbl in [(bu, "#1E3A8A", 1.0), (bt, "#5B21B6", 3.4), (bg, "#0F172A", 1.0)]:
        for bi, bar in enumerate(bars):
            h = bar.get_height()
            extra = dy_lbl if (bi == 3 and col == "#5B21B6") else 1.0
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + extra, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col,
            )

    ax1.annotate(
        "T5Gemma2 SFT = 74.2%!\n(+4.2 pp > 5.1B Gemma 4!)",
        xy=(0 - 0.5 * w, v_t5s[0] + 6.0),
        xytext=(0.02, 97.0),
        ha="center", fontsize=7.5, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.24", fc="#F5F3FF", ec="#7C3AED", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#5B21B6", lw=1.1),
    )
    ax1.annotate(
        "UltraBERT Tier-1 Record\n(81.8% > 79.4% T5Gemma2)",
        xy=(1 - 1.5 * w, v_u12[1] + 5.5),
        xytext=(1.02, 97.0),
        ha="center", fontsize=7.3, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec="#1D4ED8", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.1),
    )
    ax1.annotate(
        "59.1% Full Syn!\n(+2.5 pp > 5.1B Gemma 4)",
        xy=(2 - 0.5 * w, v_t5s[2] + 6.0),
        xytext=(2.05, 92.0),
        ha="center", fontsize=7.4, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.24", fc="#F5F3FF", ec="#7C3AED", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#5B21B6", lw=1.1),
    )
    ax1.annotate(
        "BIRD: SFT 26.6% > Qwen2B\nRaw-SQL GRPO: -5.7 to -7.7 pp",
        xy=(3 + 0.5 * w, v_t5g[3] + 4.0),
        xytext=(2.95, 68.0),
        ha="center", fontsize=7.2, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF7ED", ec="#EA580C", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#9A3412", lw=1.1),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(suites, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Official Real SQLite Execution Accuracy (%)")
    ax1.set_ylim(0, 113)
    ax1.set_title("Phase 10 (E9a): Track B T5Gemma 2 (368M Text / 786M Total) vs. Track A & 2026 LLMs\n(Zero-SDK Stock Transformers; EG-Beam-4; 0% Dev Peeking; test_sealed.jsonl Frozen)", fontsize=10.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.3)
    ax1.set_axisbelow(True)

    # --- Right Panel: Complete 2-Track Size vs Full Spider 1.0 Dev EX Pareto Frontier ---
    pts = [
        ("P3a v1.2\n(21.0 MB · 19 ms CPU)", 20.96, p12["spider_dev"]["full_best_ex_pct"], "#059669", "*", (-6, -34)),
        ("UltraBERT v1.2\n(104.3 MB · 70 ms CPU)", 104.29, u12["spider_dev"]["full_best_ex_pct"], "#1D4ED8", "*", (-62, 10)),
        ("T5Gemma2 SFT\n(~192 MB Q4 text*)", 191.6, t5s["spider_dev"]["full_ex_pct"], "#7C3AED", "*", (10, 6)),
        ("T5Gemma2 GRPO\n(raw-SQL drift)", 191.6, t5g["spider_dev"]["full_ex_pct"], "#C4B5FD", "v", (10, -14)),
        ("Qwen3.5-0.8B\n(~456 MB Q4)", 456.0, m["Qwen3.5_0.8B_ZeroShot"]["spider_dev"]["full_ex_pct"], "#F59E0B", "s", (9, -6)),
        ("LFM2.5-1.2B\n(~625 MB Q4)", 625.0, m["LFM2.5_1.2B_ZeroShot"]["spider_dev"]["full_ex_pct"], "#EF4444", "s", (9, -8)),
        ("Qwen3.5-2B\n(~1.18 GB Q4)", 1180.0, q2["spider_dev"]["full_ex_pct"], "#64748B", "s", (9, -12)),
        ("Gemma 4 E2B\n(~2.73 GB Q4)", 2730.0, g4["spider_dev"]["full_ex_pct"], "#0F172A", "D", (-72, -24)),
    ]

    # Downward red arrow showing raw-SQL GRPO regression from SFT
    ax2.annotate(
        "", xy=(191.6, t5g["spider_dev"]["full_ex_pct"] + 1.3),
        xytext=(191.6, t5s["spider_dev"]["full_ex_pct"] - 1.5),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.8),
    )

    # New 2-Track Pareto Frontier: P3a v1.2 -> UltraBERT v1.2 -> T5Gemma2 SFT (dominates Gemma 4 E2B!)
    ax2.plot(
        [20.96, 104.29, 191.6],
        [p12["spider_dev"]["full_best_ex_pct"], u12["spider_dev"]["full_best_ex_pct"], t5s["spider_dev"]["full_ex_pct"]],
        linestyle="--", color="#4C1D95", lw=1.6, alpha=0.8, label="2-Track Pareto Frontier (Dominates 5.1B Gemma 4!)", zorder=2,
    )
    ax2.axhline(t5s["spider_dev"]["full_ex_pct"], xmin=0.45, xmax=0.96, linestyle=":", color="#7C3AED", lw=1.1, alpha=0.6)

    for lbl, mb, ex, col, mk, (dx, dy) in pts:
        sz = 230 if mk == "*" else 90
        ax2.scatter([mb], [ex], s=sz, c=col, marker=mk, edgecolors="#0F172A", linewidths=1.0, zorder=4)
        ax2.annotate(
            f"{lbl}\n{ex:.1f}%",
            xy=(mb, ex),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.1,
            fontweight="bold" if mk in ("*", "D") else "normal",
            color="#0F172A",
        )

    tradeoff_box = (
        "2-Track Trade-Off (*T5Gemma2: 368M text / 786M total incl. vision = ~409 MB Q4):\n"
        "• Track A (21-104 MB): 16-59x faster CPU, 100% schema-grounded, leads Tier-1 (81.8%) & BIRD No-Ev (20.5%)\n"
        "• Track B (T5Gemma2 SFT): Zero-SDK full SQL, beats 5.1B Gemma 4 on Spider (74.2%) & Syn (59.1%); 1.1s CPU"
    )
    ax2.text(
        0.50, 0.04, tradeoff_box, transform=ax2.transAxes, ha="center", va="bottom",
        fontsize=6.5, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#94A3B8", lw=0.9),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(10, 6200)
    ax2.set_ylim(16, 88)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} MB" if v >= 1 else f"{v:.1f} MB"))
    ax2.set_xlabel("Deployed Quantized Model Size (MB, Log Scale)")
    ax2.set_ylabel("Full Official Spider 1.0 Dev EX (n=1,034, %)")
    ax2.set_title("Complete 2-Track Pareto Frontier on Full Spider 1.0 (n=1,034)\n(368M Text T5Gemma 2 SFT Beats 5.1B Gemma 4 by +4.2 pp at 13.9x Fewer Params)", fontsize=10.0)
    ax2.legend(loc="upper left", fontsize=7.3)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "15_e9a_t5gemma2_track_b_frontier.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_15_phase11_p0_audit(a2_a5: Dict[str, Any], a4: Dict[str, Any]) -> Path:
    """Phase 11 (P0 Audit Sprint): A2/A5 Shipped ONNX CPU Risk-Coverage & A4 Grammar Coverage Decomposition."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.9), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.28]})

    # --- Left Panel: A5 Selective-Prediction Risk-Coverage Curves (Shipped Pure-CPU ONNX Greedy) ---
    p3_rc = a2_a5["models"]["P3a_H11_v12_19M_GRPO"]["risk_coverage_a5"]["selective_confidence_sweep"]
    ub_rc = a2_a5["models"]["M4_UltraBERT_v12_150M_GRPO"]["risk_coverage_a5"]["selective_confidence_sweep"]

    def _xy(rows, skey):
        xs = [r[skey]["coverage_pct"] for r in rows]
        ys = [r[skey]["accepted_ex_pct"] for r in rows]
        ts = [r["min_seq_mean_prob"] for r in rows]
        return xs, ys, ts

    px_sp, py_sp, pt_sp = _xy(p3_rc, "spider_dev")
    ux_sp, uy_sp, ut_sp = _xy(ub_rc, "spider_dev")
    px_bd, py_bd, _ = _xy(p3_rc, "bird_with_evidence")
    ux_bd, uy_bd, _ = _xy(ub_rc, "bird_with_evidence")

    ax1.plot(ux_sp, uy_sp, "-o", color="#1D4ED8", lw=2.3, ms=5.5, label="UltraBERT v1.2 (104 MB · 108 ms CPU) — Spider 1.0", zorder=4)
    ax1.plot(px_sp, py_sp, "-s", color="#059669", lw=2.3, ms=5.5, label="P3a v1.2 (21 MB · 19.9 ms CPU) — Spider 1.0", zorder=4)
    ax1.plot(ux_bd, uy_bd, "--^", color="#60A5FA", lw=1.9, ms=5.2, label="UltraBERT v1.2 (104 MB · 280 ms CPU) — BIRD With-Ev", zorder=3)
    ax1.plot(px_bd, py_bd, "--D", color="#34D399", lw=1.9, ms=5.0, label="P3a v1.2 (21 MB · 57.1 ms CPU) — BIRD With-Ev", zorder=3)

    # Annotate key operating points cleanly
    # UltraBERT Spider @0.97 (39.5%, 91.4%) & @0.92 (73.6%, 78.6%) & @0.0 (99.7%, 66.0%)
    ax1.annotate(
        "c>=0.97: 91.4% EX\n(39.5% cov)", xy=(ux_sp[-1], uy_sp[-1]), xytext=(46, 93.0),
        fontsize=7.2, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#1D4ED8", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.0),
    )
    ax1.annotate(
        "c>=0.92: 78.6%\n(73.6% cov)", xy=(ux_sp[6], uy_sp[6]), xytext=(76, 84.0),
        fontsize=7.0, fontweight="bold", color="#1E3A8A",
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9),
    )
    # P3a Spider @0.95 (61.6%, 81.3%) & @0.0 (100%, 63.4%)
    ax1.annotate(
        "21 MB P3a c>=0.95:\n81.3% EX (61.6% cov)", xy=(px_sp[7], py_sp[7]), xytext=(42, 69.5),
        fontsize=7.2, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#059669", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
    )
    # P3a BIRD @0.95 (14.1%, 55.6%)
    ax1.annotate(
        "BIRD c>=0.95:\n55.6% (P3a) / 70.6% (UB)", xy=(px_bd[7], py_bd[7]), xytext=(26, 58.0),
        fontsize=7.0, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#64748B", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9),
    )

    safety_box = (
        "Unified Abstention Gate (Single tau=0.50, Zero Retraining):\n"
        "• 21 MB P3a: 99.9% Spider cov · 100.0% BIRD cov · 94% xSynth / 86% xSpider refusal\n"
        "• 104 MB UltraBERT: 99.7% Spider cov · 99.8% BIRD cov · 100% xSynth / 94% xSpider refusal\n"
        "• 0 DB calls during translation · 0.00-0.97 pp vs PyTorch Greedy"
    )
    ax1.text(
        0.50, -0.38, safety_box, transform=ax1.transAxes, ha="center", va="top",
        fontsize=6.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEFCE8", ec="#CA8A04", lw=0.9),
    )

    ax1.set_xlim(0, 105)
    ax1.set_ylim(10, 102)
    ax1.set_xlabel("Answer Coverage (% of Queries Accepted at Threshold)")
    ax1.set_ylabel("Accepted-Answer Execution Accuracy (%)")
    ax1.set_title("Phase 11 (A2 + A5): Shipped ONNX CPU Risk-Coverage Curves\n(Greedy Token-Confidence Gating; End-to-End CPU Timing, 0 DB Calls)", fontsize=10.1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=7.4)
    ax1.set_axisbelow(True)

    # --- Right Panel: A4 Grammar Coverage vs Conditional EX (Spider 1.0 & BIRD Dev) ---
    sp_m = a4["spider_dev"]["models"]
    bd_m = a4["bird_dev_with_evidence"]["models"]

    cats = [
        "Spider 1.0\nOverall (n=1,034)",
        "Spider 1.0\nVerified v1.2 (n=757)",
        "BIRD With-Ev\nOverall (n=1,534)",
        "BIRD With-Ev\nVerified v1.2 (n=624)",
    ]
    def _vals(mk):
        return [
            sp_m[mk]["overall_ex_pct"],
            sp_m[mk]["conditional_ex_on_verified_v12_pct"],
            bd_m[mk]["overall_ex_pct"],
            bd_m[mk]["conditional_ex_on_verified_v12_pct"],
        ]

    v_p9 = _vals("P3a_H9_GRPO_19M")
    v_p11 = _vals("P3a_H11_v12_19M_GRPO")
    v_u11 = _vals("M4_UltraBERT_v12_150M_GRPO")
    v_t5 = _vals("T5Gemma2_270M_SFT")
    v_g4 = _vals("Gemma4_E2B_ZeroShot")

    x = np.arange(len(cats))
    w = 0.155
    ax2.bar(x - 2 * w, v_p9, width=w, color="#A7F3D0", edgecolor="#059669", lw=0.7, label="P3a v1.1 (21.4 MB ONNX CPU Greedy)", zorder=3)
    bp = ax2.bar(x - 1 * w, v_p11, width=w, color="#059669", edgecolor="#064E3B", lw=0.9, label="P3a v1.2 (21.0 MB ONNX CPU Greedy)", zorder=3)
    bu = ax2.bar(x + 0 * w, v_u11, width=w, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.9, label="UltraBERT v1.2 (104.3 MB ONNX CPU Greedy)", zorder=3)
    bt = ax2.bar(x + 1 * w, v_t5, width=w, color="#7C3AED", edgecolor="#4C1D95", lw=0.9, label="T5Gemma2 SFT (368M text GPU EG-B4)", zorder=3)
    bg = ax2.bar(x + 2 * w, v_g4, width=w, color="#1E293B", hatch="//", edgecolor="#000000", lw=0.8, label="Gemma 4 E2B Zero-Shot (5.1B GPU)", zorder=3)

    for bars, col in [(bp, "#065F46"), (bu, "#1E3A8A"), (bt, "#5B21B6"), (bg, "#0F172A")]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col,
            )

    ax2.annotate(
        "104 MB CPU Greedy (73.8%)\nBEATS 5.1B Gemma 4 (72.1%)!",
        xy=(1.0, v_u11[1] + 5.5), xytext=(0.95, 96.0),
        ha="center", fontsize=7.4, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec="#1D4ED8", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.1),
    )
    ax2.annotate(
        "104 MB CPU Greedy (45.7%)\nBEATS 368M T5Gemma2 (43.0%)!\n(50.1% of BIRD is outside v1.2)",
        xy=(3.0, v_u11[3] + 5.5), xytext=(2.85, 76.0),
        ha="center", fontsize=7.2, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.24", fc="#F5F3FF", ec="#7C3AED", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#5B21B6", lw=1.1),
    )

    paired_box = (
        "Paired P3a v1.1 -> v1.2 (21 MB ONNX CPU): +177 net Spider (+148 on newly unlocked v1.2: +153 won / -5 lost; +15 on v1.1) | "
        "BIRD Unsupported (768/1,534): 312 scalar/cast, 237 wide schema, 98 CASE, 91 CTE"
    )
    ax2.text(
        0.50, -0.31, paired_box, transform=ax2.transAxes, ha="center", va="top",
        fontsize=6.6, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#94A3B8", lw=0.9),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.3, fontweight="bold")
    ax2.set_ylabel("Official Real SQLite Execution Accuracy (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("Phase 11 (A4): Overall EX vs. Conditional EX on Verified v1.2-Supported SQL\n(Separating Grammar Coverage Ceiling from Neural Semantic Accuracy)", fontsize=10.1)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.1)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "16_phase11_p0_credibility_audit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_16_phase11b_h12_browser_flagship(
    a2_a5: Dict[str, Any],
    h12: Dict[str, Any],
    four_suite: Dict[str, Any],
) -> Path:
    """Phase 11b (E8a UltraBERT KD + E8c Synonyms + Adaptive Compile-Verified ONNX CPU): Zero-Byte Upgrade."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.9), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})

    h11_g = a2_a5["models"]["P3a_H11_v12_19M_GRPO"]["suites"]
    ub_g = a2_a5["models"]["M4_UltraBERT_v12_150M_GRPO"]["suites"]
    r = h12["runs"]
    h11_a = r["P3a_H11_v12_adaptive_b4_snap"]["suites"]
    kd_a = r["P3a_H12_v12_KD_adaptive_b4_snap"]["suites"]
    gr_a = r["P3a_H12_v12_GRPO_adaptive_b4_snap"]["suites"]
    g4 = four_suite["models"]["Gemma4_E2B_ZeroShot"]

    cats = [
        "Full Spider 1.0\n(n=1,034)",
        "Spider 1.0 Tier-1\n(n=583)",
        "Full Spider-Syn\n(n=1,034)",
        "BIRD Dev With-Ev\n(n=1,534)",
    ]
    def _v_cpu(s):
        return [s["spider_dev"]["full_ex_pct"], s["spider_dev"]["tier1_ex_pct"], s["spider_syn"]["full_ex_pct"], s["bird_with_evidence"]["ex_pct"]]

    v_h11g = _v_cpu(h11_g)
    v_h11a = _v_cpu(h11_a)
    v_kda = _v_cpu(kd_a)
    v_gra = _v_cpu(gr_a)
    v_ubg = _v_cpu(ub_g)
    v_g4 = [g4["spider_dev"]["full_ex_pct"], g4["spider_dev"]["tier1_ex_pct"], g4["spider_syn"]["full_ex_pct"], g4["bird_dev"]["with_evidence"]["ex_pct"]]

    x = np.arange(len(cats))
    w = 0.135
    ax1.bar(x - 2.5 * w, v_h11g, width=w, color="#A7F3D0", edgecolor="#059669", lw=0.7, label="P3a H11 Greedy (21.0 MB · 19.9 ms CPU)", zorder=3)
    ax1.bar(x - 1.5 * w, v_h11a, width=w, color="#34D399", edgecolor="#059669", lw=0.7, label="P3a H11 + Adaptive B4 & Snap (21.0 MB · 19.5 ms)", zorder=3)
    bk = ax1.bar(x - 0.5 * w, v_kda, width=w, color="#0D9488", edgecolor="#134E4A", lw=0.9, label="P3a H12 KD + Adaptive (21.0 MB · 19.3 ms CPU)", zorder=3)
    bg_p = ax1.bar(x + 0.5 * w, v_gra, width=w, color="#059669", edgecolor="#064E3B", lw=1.0, label="P3a H12 KD+GRPO + Adaptive (21.0 MB · 19.5 ms CPU)", zorder=3)
    bu = ax1.bar(x + 1.5 * w, v_ubg, width=w, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.8, label="UltraBERT v1.2 Greedy (104.3 MB · 108.2 ms CPU)", zorder=3)
    bg4 = ax1.bar(x + 2.5 * w, v_g4, width=w, color="#1E293B", hatch="//", edgecolor="#000000", lw=0.8, label="Gemma 4 E2B Zero-Shot (5.1B / ~2.73 GB GPU)", zorder=3)

    for bars, col, yoff in [(bk, "#115E59", 1.0), (bg_p, "#064E3B", 3.4), (bu, "#1E3A8A", 1.0), (bg4, "#0F172A", 1.0)]:
        for bi, bar in enumerate(bars):
            h = bar.get_height()
            extra = yoff if (col == "#064E3B" and bi in (0, 3)) else 1.0
            ax1.text(bar.get_x() + bar.get_width() / 2, h + extra, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=col)

    ax1.annotate(
        "21 MB Ties 104 MB CPU!\n(66.0% at 5.6x faster CPU!)",
        xy=(0 + 0.5 * w, v_gra[0] + 6.5), xytext=(0.10, 96.0),
        ha="center", fontsize=7.4, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec="#059669", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.1),
    )
    ax1.annotate(
        "21 MB BEATS 5.1B Gemma 4!\n(57.1% vs 56.6% Full Syn!)",
        xy=(2 - 0.5 * w, v_kda[2] + 5.0), xytext=(2.02, 92.0),
        ha="center", fontsize=7.5, fontweight="bold", color="#115E59",
        bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDFA", ec="#0D9488", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#115E59", lw=1.1),
    )
    ax1.annotate(
        "BIRD CPU: +2.9 pp!\n(17.3% -> 20.1%, 0 DB calls)",
        xy=(3 + 0.5 * w, v_gra[3] + 6.5), xytext=(2.95, 68.0),
        ha="center", fontsize=7.2, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec="#059669", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.1),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Official Real SQLite Execution Accuracy (%)")
    ax1.set_ylim(0, 110)
    ax1.set_title("Phase 11b (E8a UltraBERT KD + E8c Synonyms + Adaptive B4): Zero-Byte Upgrade\n(Exact 20.97 MB ONNX INT8 Pure CPU · 0 DB Calls · Unified tau=0.50 Safety: 98% / 87%)", fontsize=10.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.2)
    ax1.set_axisbelow(True)

    # --- Right Panel: Pure-CPU End-to-End Latency vs Full Spider & Spider-Syn EX ---
    # Compare pure-CPU deployed artifacts on exact E2E p50 latency!
    t5s = four_suite["models"]["T5Gemma2_270M_SFT"]
    pts_sp = [
        ("P3a H11 Greedy\n(21.0 MB)", 19.93, h11_g["spider_dev"]["full_ex_pct"], "#6EE7B7", "o", (10, -14)),
        ("P3a H12 GRPO+Adp\n(21.0 MB · 19.5 ms)", 19.45, gr_a["spider_dev"]["full_ex_pct"], "#059669", "*", (10, 8)),
        ("UltraBERT v1.2\n(104.3 MB · 108 ms)", 108.15, ub_g["spider_dev"]["full_ex_pct"], "#1D4ED8", "s", (9, -8)),
        ("T5Gemma2 SFT\n(737 MB BF16 · 1.11 s)", 1107.9, t5s["spider_dev"]["full_ex_pct"], "#7C3AED", "D", (-102, 8)),
    ]
    pts_syn = [
        ("P3a H12 KD+Adp\n(21.0 MB · 19.0 ms)", 18.97, kd_a["spider_syn"]["full_ex_pct"], "#0D9488", "*", (10, -18)),
        ("UltraBERT v1.2 Syn\n(104.3 MB · 106 ms)", 105.54, ub_g["spider_syn"]["full_ex_pct"], "#60A5FA", "s", (9, -12)),
        ("T5Gemma2 SFT Syn\n(1.11 s CPU)", 1107.9, t5s["spider_syn"]["full_ex_pct"], "#C4B5FD", "D", (-92, -30)),
    ]

    ax2.plot([19.45, 1107.9], [gr_a["spider_dev"]["full_ex_pct"], t5s["spider_dev"]["full_ex_pct"]],
             linestyle="--", color="#065F46", lw=1.4, alpha=0.65, label="Full Spider 1.0 Pure-CPU Frontier", zorder=2)
    ax2.plot([18.97, 1107.9], [kd_a["spider_syn"]["full_ex_pct"], t5s["spider_syn"]["full_ex_pct"]],
             linestyle=":", color="#0D9488", lw=1.4, alpha=0.75, label="Full Spider-Syn Pure-CPU Frontier", zorder=2)
    ax2.axhline(g4["spider_syn"]["full_ex_pct"], color="#1E293B", linestyle="-.", lw=1.0, alpha=0.55, label="5.1B Gemma 4 E2B Full Syn (56.6% GPU)")

    for lbl, ms, ex, col, mk, (dx, dy) in pts_sp + pts_syn:
        sz = 230 if mk == "*" else 90
        ax2.scatter([ms], [ex], s=sz, c=col, marker=mk, edgecolors="#0F172A", linewidths=1.0, zorder=4)
        ax2.annotate(f"{lbl}\n{ex:.1f}%", xy=(ms, ex), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.0, fontweight="bold" if mk == "*" else "normal", color="#0F172A")

    summary_box = (
        "Phase 11b Takeaway (Exact 20.97 MB Bundle · 0 MB Added):\n"
        "• P3a_H12_GRPO+Adaptive: 66.0% Full Spider (ties 104 MB UltraBERT at 5.6x faster CPU!)\n"
        "• P3a_H12_KD+Adaptive: 57.1% Full Syn (beats 5.1B Gemma 4!), 80.7% accepted Spider EX @ 66.7% cov"
    )
    ax2.text(
        0.50, -0.32, summary_box, transform=ax2.transAxes, ha="center", va="top",
        fontsize=6.6, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#94A3B8", lw=0.9),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(10, 2600)
    ax2.set_ylim(45, 81)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,} ms"))
    ax2.set_xlabel("Measured Pure-CPU End-to-End p50 Latency (ms, Log Scale)")
    ax2.set_ylabel("Full Official Execution Accuracy (n=1,034, %)")
    ax2.set_title("Pure-CPU Speed vs. Accuracy Frontier (Full Spider & Spider-Syn)\n(21 MB Flagship Runs 5.6x Faster Than UltraBERT & 57x Faster Than T5Gemma 2)", fontsize=10.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=7.2)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out = OUT_DIR / "17_phase11b_h12_e8a_e8c_browser_flagship.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    p0 = _load("p0_baseline_results.json")
    pilot = _load("pilot_results.json")
    diag = _load("p3a_diagnostics_and_quant.json")
    presplit_onnx = _load("p3a_onnx_presplit_report.json")
    h6 = _load("p3a_h6_teacher_results.json")
    h6_onnx = _load("p3a_h6_onnx_report.json")
    inkling = _load("inkling_baseline_results.json")
    frontier = _load("size_frontier_results.json")
    s4_onnx = _load("s4_13m_onnx_report.json")
    s2_onnx = _load("s2_9m_onnx_report.json")
    sp_exec = _load("spider_real_exec_results.json")
    h7 = _load("h7_upgrade_results.json")
    sealed = _load("sealed_test_capstone_results.json")
    h8 = _load("h8_value_rlvr_results.json")
    p3a_h8_onnx = _load("p3a_h8_grpo_onnx_report.json")
    h9 = _load("h9_expanded_reranker_results.json")
    p3a_h9_onnx = _load("p3a_h9_grpo_onnx_report.json")
    h10 = _load("h10_modern_encoders_results.json")
    ec_onnx = _load("h10_edgecoder31m_onnx_report.json")
    ub_onnx = _load("h10_ultrabert150m_onnx_report.json")
    four_suite = _load("four_suite_benchmark_results.json")
    a2_a5 = _load("a2_a5_shipped_onnx_cpu_report.json")
    a4 = _load("a4_grammar_coverage_decomposition.json")
    h12 = _load("h12_e8a_e8c_onnx_cpu_report.json")

    paths = [
        chart_01_synthetic_before_after(p0, pilot, h6, h6_onnx, inkling),
        chart_02_spider_and_errors(p0, pilot, diag, h6, h6_onnx, inkling),
        chart_03_size_latency_pareto(p0, pilot, h6, h6_onnx, inkling),
        chart_04_quantization_and_calibration(diag, presplit_onnx),
        chart_05_downward_size_frontier(pilot, h6, h6_onnx, frontier, s4_onnx, s2_onnx, inkling),
        chart_06_spider_real_execution(sp_exec, s2_onnx, s4_onnx, h6_onnx),
        chart_07_h7_breakthrough(h6, frontier, h7, sp_exec, inkling),
        chart_08_sealed_test_capstone(sealed),
        chart_09_h8_value_grounding_rlvr(h7, h8, sp_exec, inkling, p3a_h8_onnx),
        chart_10_h9_expanded_schemas_mbr(h7, h8, h9, sp_exec, inkling, p3a_h9_onnx),
        chart_11_h10_modern_encoders(h9, h10, sp_exec, p3a_h9_onnx, ec_onnx, ub_onnx),
        chart_12_four_suite_benchmark(four_suite),
        chart_13_h11_pointer_ir_v12(four_suite),
        chart_14_e9a_t5gemma2_frontier(four_suite),
        chart_15_phase11_p0_audit(a2_a5, a4),
        chart_16_phase11b_h12_browser_flagship(a2_a5, h12, four_suite),
    ]
    print(f"Generated {len(paths)} publication-grade charts:")
    for p in paths:
        print(f"  - {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
