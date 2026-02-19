#!/usr/bin/env python3

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import json
import time
import gc
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from transformers import AutoModelForCausalLM, AutoTokenizer
from asrkf_cuda._C import ASRKFCacheEngine

sns.set_theme(style="whitegrid", font_scale=1.15)
plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

COLORS = {
    "baseline": "#4C72B0",
    "asrkf": "#DD8452",
    "active": "#55A868",
    "frozen": "#C44E52",
    "p75": "#8172B3",
    "p90": "#CCB974",
    "p50": "#64B5CD",
}

FIGDIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIGDIR, exist_ok=True)


def get_layer_kv(past_kv):
    return [(layer[0], layer[1]) for layer in past_kv]


def calibrate(model, tokenizer, device="cuda"):
    sample = (
        "The transformer architecture revolutionized natural language processing. "
        "It uses self-attention to process tokens in parallel across the sequence. "
        "Key innovations include multi-head attention, positional encoding, and "
        "layer normalization. Modern LLMs scale these ideas to billions of parameters."
    )
    inputs = tokenizer(sample, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs, use_cache=True)

    lkv = get_layer_kv(out.past_key_values)
    n_layers, seq_len = len(lkv), lkv[0][0].shape[2]
    n_heads, d_k = lkv[0][0].shape[1], lkv[0][0].shape[3]

    Q = lkv[-1][0][0, :, -1, :].float()
    scores = []
    for pos in range(seq_len - 1):
        K_j = lkv[0][0][0, :, pos, :].float()
        dot = torch.sum(Q * K_j).item()
        scores.append(abs(dot) / (d_k ** 0.5) / n_heads)

    st = torch.tensor(scores)
    return {
        "p25": torch.quantile(st, 0.25).item(),
        "p50": torch.quantile(st, 0.50).item(),
        "p75": torch.quantile(st, 0.75).item(),
        "p90": torch.quantile(st, 0.90).item(),
        "mean": st.mean().item(),
        "std": st.std().item(),
        "min": st.min().item(),
        "max": st.max().item(),
        "scores": scores,
    }


@torch.no_grad()
def run_with_cache(model, tokenizer, prompt, n_layers, n_heads, d_k,
                   max_new_tokens=500, tau=0.5, k_softness=2.0, sliding_window=32,
                   record_every=1):
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    prompt_len = input_ids.shape[1]

    engine = ASRKFCacheEngine(
        max_seq_len=prompt_len + max_new_tokens + 64,
        n_layers=n_layers, n_heads=n_heads, d_k=d_k,
        tau=tau, k_softness=k_softness, sliding_window=sliding_window, d_v=d_k,
    )

    out = model(input_ids, use_cache=True)
    past = out.past_key_values
    lkv = get_layer_kv(past)

    for pos in range(prompt_len):
        K = torch.stack([lkv[l][0][0, :, pos, :] for l in range(n_layers)]).half().contiguous()
        V = torch.stack([lkv[l][1][0, :, pos, :] for l in range(n_layers)]).half().contiguous()
        Q = lkv[-1][0][0, :, pos, :].half().contiguous()
        engine.step(Q, K, V)
    torch.cuda.synchronize()

    logits = out.logits[:, -1, :]
    gen_ids = []
    timeline = []
    t0 = time.time()

    for step in range(max_new_tokens):
        tok = logits.argmax(dim=-1, keepdim=True)
        gen_ids.append(tok.item())
        if tok.item() == tokenizer.eos_token_id:
            break

        out = model(tok, use_cache=True, past_key_values=past)
        past = out.past_key_values
        logits = out.logits[:, -1, :]

        lkv = get_layer_kv(past)
        K = torch.stack([lkv[l][0][0, :, -1, :] for l in range(n_layers)]).half().contiguous()
        V = torch.stack([lkv[l][1][0, :, -1, :] for l in range(n_layers)]).half().contiguous()
        Q = lkv[-1][0][0, :, -1, :].half().contiguous()

        torch.cuda.synchronize()
        engine.step(Q, K, V, logits[0].float().contiguous())
        torch.cuda.synchronize()

        if step % record_every == 0 or step == max_new_tokens - 1:
            timeline.append({
                "step": step,
                "seq_len": engine.seq_len,
                "active": engine.n_active,
                "frozen": engine.n_frozen,
                "compression": engine.compression_ratio,
            })

    elapsed = time.time() - t0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return {
        "text": text, "n_gen": len(gen_ids), "time_s": elapsed,
        "tok_s": len(gen_ids) / elapsed if elapsed > 0 else 0,
        "total": engine.seq_len, "active": engine.n_active,
        "frozen": engine.n_frozen, "comp": engine.compression_ratio,
        "timeline": timeline, "tau": tau, "prompt_len": prompt_len,
    }


@torch.no_grad()
def run_baseline(model, tokenizer, prompt, max_new_tokens=500):
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    t0 = time.time()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    n = out.shape[1] - inputs["input_ids"].shape[1]
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"text": text, "n_gen": n, "time_s": elapsed,
            "tok_s": n / elapsed if elapsed > 0 else 0}


@torch.no_grad()
def run_quality_comparison(model, tokenizer, prompt_unused, n_layers, n_heads, d_k,
                           max_new_tokens=100, tau=0.5):
    from asrkf_cuda.python.hf_integration import ASRKFHFCache
    device = next(model.parameters()).device

    short_prompts = [
        ("The capital of France is", 15),
        ("2 + 2 =", 10),
        ("The largest planet in our solar system is", 15),
        ("Water boils at", 10),
        ("The speed of light is approximately", 15),
    ]

    results = []
    for prompt_text, max_tok in short_prompts:
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        bl_out = model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
        bl_text = tokenizer.decode(bl_out[0][prompt_len:], skip_special_tokens=True).strip()

        cache = ASRKFHFCache.from_model(model, max_seq_len=prompt_len + max_tok + 64, tau=tau)
        asrkf_out = model.generate(
            **inputs, past_key_values=cache,
            max_new_tokens=max_tok, do_sample=False, use_cache=True,
        )
        asrkf_text = tokenizer.decode(asrkf_out[0][prompt_len:], skip_special_tokens=True).strip()
        exact = bl_text == asrkf_text
        results.append({
            "prompt": prompt_text, "baseline": bl_text, "asrkf": asrkf_text,
            "exact_match": exact, "compression": cache.compression_ratio,
        })

    long_prompt = "Explain how a neural network learns through backpropagation step by step."
    inputs = tokenizer(long_prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    max_tok = 200

    bl_out = model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
    bl_text = tokenizer.decode(bl_out[0][prompt_len:], skip_special_tokens=True)

    cache = ASRKFHFCache.from_model(model, max_seq_len=prompt_len + max_tok + 64, tau=tau)
    asrkf_out = model.generate(
        **inputs, past_key_values=cache,
        max_new_tokens=max_tok, do_sample=False, use_cache=True,
    )
    asrkf_text = tokenizer.decode(asrkf_out[0][prompt_len:], skip_special_tokens=True)

    bl_words = set(bl_text.lower().split())
    asrkf_words = set(asrkf_text.lower().split())
    if bl_words and asrkf_words:
        common = bl_words & asrkf_words
        precision = len(common) / len(asrkf_words) if asrkf_words else 0
        recall = len(common) / len(bl_words) if bl_words else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    else:
        f1, precision, recall = 0, 0, 0

    exact_match_rate = sum(1 for r in results if r["exact_match"]) / len(results)

    return {
        "short_results": results,
        "exact_match_rate": exact_match_rate,
        "long_baseline": bl_text,
        "long_asrkf": asrkf_text,
        "long_compression": cache.compression_ratio,
        "word_overlap_f1": f1,
        "word_overlap_precision": precision,
        "word_overlap_recall": recall,
        "cumulative_agreement": [exact_match_rate],
        "overall_agreement": exact_match_rate,
    }


def fig1_compression_timeline(all_runs, save=True):
    fig, axes = plt.subplots(1, len(all_runs), figsize=(5 * len(all_runs), 4), squeeze=False)

    for col, (model_name, runs) in enumerate(all_runs.items()):
        ax = axes[0, col]
        short_name = model_name.split("/")[-1]

        for run in runs:
            tl = run["timeline"]
            if not tl:
                continue
            steps = [t["seq_len"] for t in tl]
            comps = [t["compression"] * 100 for t in tl]
            label = f"tau={run['tau_label']}"
            color = COLORS.get(run["tau_label"].lower(), None)
            ax.plot(steps, comps, label=label, linewidth=2, color=color)

        ax.set_xlabel("Sequence Length (tokens)")
        ax.set_ylabel("Compression (%)")
        ax.set_title(short_name)
        ax.legend(loc="lower right")
        ax.set_ylim(-5, 100)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    fig.suptitle("ASR-KF-EGR Compression Ratio Over Sequence Length", fontsize=14, y=1.02)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGDIR, "fig1_compression_timeline.png"))
        fig.savefig(os.path.join(FIGDIR, "fig1_compression_timeline.pdf"))
    plt.close(fig)
    print("  Saved fig1_compression_timeline")


def fig2_memory_savings(all_runs, kv_bytes_per_token, save=True):
    models = []
    baseline_mbs = []
    asrkf_mbs = []
    labels = []

    for model_name, runs in all_runs.items():
        short = model_name.split("/")[-1]
        bpt = kv_bytes_per_token[model_name]
        best = max(runs, key=lambda r: r["comp"])
        base_mb = best["total"] * bpt / 1024**2
        comp_mb = best["active"] * bpt / 1024**2
        models.append(short)
        baseline_mbs.append(base_mb)
        asrkf_mbs.append(comp_mb)
        labels.append(f'{best["tau_label"]}')

    x = np.arange(len(models))
    w = 0.35

    fig, ax = plt.subplots(figsize=(6, 4))
    bars1 = ax.bar(x - w/2, baseline_mbs, w, label="Baseline (DynamicCache)",
                   color=COLORS["baseline"], edgecolor="white")
    bars2 = ax.bar(x + w/2, asrkf_mbs, w, label="ASR-KF-EGR",
                   color=COLORS["asrkf"], edgecolor="white")

    for b1, b2 in zip(bars1, bars2):
        saving = (1 - b2.get_height() / b1.get_height()) * 100
        ax.annotate(f'-{saving:.0f}%',
                    xy=(b2.get_x() + b2.get_width()/2, b2.get_height()),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=10, fontweight="bold", color=COLORS["asrkf"])

    ax.set_ylabel("KV Cache Memory (MB)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_title("KV Cache Memory: Baseline vs ASR-KF-EGR")

    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGDIR, "fig2_memory_savings.png"))
        fig.savefig(os.path.join(FIGDIR, "fig2_memory_savings.pdf"))
    plt.close(fig)
    print("  Saved fig2_memory_savings")


def fig3_active_frozen_area(all_runs, save=True):
    fig, axes = plt.subplots(1, len(all_runs), figsize=(5 * len(all_runs), 4), squeeze=False)

    for col, (model_name, runs) in enumerate(all_runs.items()):
        ax = axes[0, col]
        short_name = model_name.split("/")[-1]

        best = max(runs, key=lambda r: r["comp"])
        tl = best["timeline"]
        if not tl:
            continue
        steps = [t["step"] for t in tl]
        active = [t["active"] for t in tl]
        frozen = [t["frozen"] for t in tl]

        ax.fill_between(steps, 0, active, alpha=0.7, color=COLORS["active"], label="Active")
        ax.fill_between(steps, active, [a+f for a, f in zip(active, frozen)],
                        alpha=0.7, color=COLORS["frozen"], label="Frozen")
        ax.plot(steps, [a+f for a, f in zip(active, frozen)],
                color="black", linewidth=1, linestyle="--", alpha=0.5, label="Total")

        ax.set_xlabel("Decode Step")
        ax.set_ylabel("Token Count")
        ax.set_title(f"{short_name} (tau={best['tau_label']})")
        ax.legend(loc="upper left")

    fig.suptitle("Active vs Frozen Tokens During Generation", fontsize=14, y=1.02)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGDIR, "fig3_active_frozen.png"))
        fig.savefig(os.path.join(FIGDIR, "fig3_active_frozen.pdf"))
    plt.close(fig)
    print("  Saved fig3_active_frozen")


def fig4_throughput(all_runs, baselines, save=True):
    models = []
    bl_toks = []
    asrkf_toks = []

    for model_name in all_runs:
        short = model_name.split("/")[-1]
        models.append(short)
        bl_toks.append(baselines[model_name]["tok_s"])
        best = max(all_runs[model_name], key=lambda r: r["comp"])
        asrkf_toks.append(best["tok_s"])

    x = np.arange(len(models))
    w = 0.35

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w/2, bl_toks, w, label="Baseline", color=COLORS["baseline"], edgecolor="white")
    ax.bar(x + w/2, asrkf_toks, w, label="ASR-KF-EGR", color=COLORS["asrkf"], edgecolor="white")

    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_title("Decoding Throughput Comparison")

    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGDIR, "fig4_throughput.png"))
        fig.savefig(os.path.join(FIGDIR, "fig4_throughput.pdf"))
    plt.close(fig)
    print("  Saved fig4_throughput")


def fig5_tau_sensitivity(tau_sweep_results, save=True):
    fig, ax = plt.subplots(figsize=(6, 4))

    for model_name, sweeps in tau_sweep_results.items():
        short = model_name.split("/")[-1]
        taus = [s["tau"] for s in sweeps]
        comps = [s["comp"] * 100 for s in sweeps]
        ax.plot(taus, comps, "o-", label=short, linewidth=2, markersize=6)

    ax.set_xlabel("Tau (Freeze Threshold)")
    ax.set_ylabel("Compression (%)")
    ax.set_title("Compression Sensitivity to Tau")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGDIR, "fig5_tau_sensitivity.png"))
        fig.savefig(os.path.join(FIGDIR, "fig5_tau_sensitivity.pdf"))
    plt.close(fig)
    print("  Saved fig5_tau_sensitivity")


def fig6_score_distribution(cal_data, save=True):
    fig, axes = plt.subplots(1, len(cal_data), figsize=(5 * len(cal_data), 4), squeeze=False)

    for col, (model_name, cal) in enumerate(cal_data.items()):
        ax = axes[0, col]
        short = model_name.split("/")[-1]
        scores = cal["scores"]

        ax.hist(scores, bins=40, alpha=0.7, color=COLORS["baseline"], edgecolor="white", density=True)
        ax.axvline(cal["p50"], color=COLORS["p50"], linestyle="--", linewidth=2, label=f'P50={cal["p50"]:.2f}')
        ax.axvline(cal["p75"], color=COLORS["p75"], linestyle="--", linewidth=2, label=f'P75={cal["p75"]:.2f}')
        ax.axvline(cal["p90"], color=COLORS["p90"], linestyle="--", linewidth=2, label=f'P90={cal["p90"]:.2f}')

        ax.set_xlabel("Attention Relevance Score")
        ax.set_ylabel("Density")
        ax.set_title(short)
        ax.legend(fontsize=9)

    fig.suptitle("Attention Score Distribution (Calibration)", fontsize=14, y=1.02)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGDIR, "fig6_score_distribution.png"))
        fig.savefig(os.path.join(FIGDIR, "fig6_score_distribution.pdf"))
    plt.close(fig)
    print("  Saved fig6_score_distribution")


def fig7_quality_agreement(quality_data, save=True):
    models = list(quality_data.keys())
    n_models = len(models)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    ax = axes[0]
    model_names = [m.split("/")[-1] for m in models]
    exact_rates = [quality_data[m]["exact_match_rate"] * 100 for m in models]
    bars = ax.bar(model_names, exact_rates, color=COLORS["active"], edgecolor="white", width=0.5)
    for bar, rate in zip(bars, exact_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{rate:.0f}%', ha='center', fontweight='bold', fontsize=11)
    ax.set_ylabel("Exact Match Rate (%)")
    ax.set_title("(a) Short Factual Prompts\n(Baseline vs ASR-KF-EGR)")
    ax.set_ylim(0, 115)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    ax = axes[1]
    f1_scores = [quality_data[m]["word_overlap_f1"] * 100 for m in models]
    compressions = [quality_data[m].get("long_compression", 0) * 100 for m in models]

    x = np.arange(n_models)
    w = 0.35
    bars1 = ax.bar(x - w/2, f1_scores, w, label="Word Overlap F1",
                   color=COLORS["baseline"], edgecolor="white")
    bars2 = ax.bar(x + w/2, compressions, w, label="Compression",
                   color=COLORS["asrkf"], edgecolor="white")
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.0f}%', ha='center', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.0f}%', ha='center', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Long Generation (200 tokens)\nQuality vs Compression Trade-off")
    ax.set_ylim(0, 115)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.legend(fontsize=9)

    fig.suptitle("Output Quality Preservation Under Compression", fontsize=14, y=1.02)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGDIR, "fig7_quality_agreement.png"))
        fig.savefig(os.path.join(FIGDIR, "fig7_quality_agreement.pdf"))
    plt.close(fig)

    if save:
        lines = ["ASR-KF-EGR Quality Comparison\n" + "="*60 + "\n"]
        for model_name in models:
            qd = quality_data[model_name]
            short = model_name.split("/")[-1]
            lines.append(f"\nModel: {short}")
            lines.append("-"*40)
            lines.append(f"Short prompt exact match: {qd['exact_match_rate']:.0%}")
            for r in qd["short_results"]:
                status = "MATCH" if r["exact_match"] else "DIFF"
                lines.append(f"  [{status}] \"{r['prompt']}\"")
                lines.append(f"    Baseline: {r['baseline'][:80]}")
                lines.append(f"    ASR-KF:   {r['asrkf'][:80]}")
            lines.append(f"\nLong generation word overlap F1: {qd['word_overlap_f1']:.1%}")
            lines.append(f"Compression: {qd.get('long_compression', 0):.1%}")
            lines.append(f"\nBaseline (first 200 chars): {qd['long_baseline'][:200]}")
            lines.append(f"ASR-KF   (first 200 chars): {qd['long_asrkf'][:200]}")
            lines.append("")
        with open(os.path.join(FIGDIR, "quality_comparison.txt"), "w") as f:
            f.write("\n".join(lines))

    print("  Saved fig7_quality_agreement")


def fig8_combined_summary(all_runs, kv_bytes_per_token, baselines, save=True):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    ax = axes[0, 0]
    for model_name, runs in all_runs.items():
        short = model_name.split("/")[-1]
        best = max(runs, key=lambda r: r["comp"])
        tl = best["timeline"]
        if tl:
            steps = [t["seq_len"] for t in tl]
            comps = [t["compression"] * 100 for t in tl]
            ax.plot(steps, comps, linewidth=2, label=f"{short}")
    ax.set_xlabel("Sequence Length")
    ax.set_ylabel("Compression (%)")
    ax.set_title("(a) Compression Over Sequence Length")
    ax.legend(fontsize=9, loc="lower right")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    ax = axes[0, 1]
    models = list(all_runs.keys())
    short_names = [m.split("/")[-1] for m in models]
    x = np.arange(len(models))
    w = 0.35
    for i, model_name in enumerate(models):
        bpt = kv_bytes_per_token[model_name]
        best = max(all_runs[model_name], key=lambda r: r["comp"])
        base_mb = best["total"] * bpt / 1024**2
        comp_mb = best["active"] * bpt / 1024**2
        ax.bar(i - w/2, base_mb, w, color=COLORS["baseline"],
               edgecolor="white", label="Baseline" if i == 0 else "")
        ax.bar(i + w/2, comp_mb, w, color=COLORS["asrkf"],
               edgecolor="white", label="ASR-KF-EGR" if i == 0 else "")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylabel("KV Memory (MB)")
    ax.set_title("(b) KV Cache Memory")
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    model_name = list(all_runs.keys())[-1]
    best = max(all_runs[model_name], key=lambda r: r["comp"])
    tl = best["timeline"]
    if tl:
        steps = [t["step"] for t in tl]
        active = [t["active"] for t in tl]
        frozen = [t["frozen"] for t in tl]
        ax.fill_between(steps, 0, active, alpha=0.7, color=COLORS["active"], label="Active")
        ax.fill_between(steps, active, [a+f for a, f in zip(active, frozen)],
                        alpha=0.7, color=COLORS["frozen"], label="Frozen")
        ax.plot(steps, [a+f for a, f in zip(active, frozen)],
                color="black", linewidth=1, linestyle="--", alpha=0.5, label="Total")
    short = model_name.split("/")[-1]
    ax.set_xlabel("Decode Step")
    ax.set_ylabel("Tokens")
    ax.set_title(f"(c) Token Breakdown ({short})")
    ax.legend(fontsize=9, loc="upper left")

    ax = axes[1, 1]
    bl_toks = [baselines[m]["tok_s"] for m in models]
    asrkf_toks = [max(all_runs[m], key=lambda r: r["comp"])["tok_s"] for m in models]
    ax.bar(x - w/2, bl_toks, w, label="Baseline", color=COLORS["baseline"], edgecolor="white")
    ax.bar(x + w/2, asrkf_toks, w, label="ASR-KF-EGR", color=COLORS["asrkf"], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylabel("Tokens/s")
    ax.set_title("(d) Decoding Throughput")
    ax.legend(fontsize=9)

    fig.suptitle("ASR-KF-EGR: Adaptive Soft Rolling KV Freeze with Entropy-Guided Recovery",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGDIR, "fig8_combined_summary.png"))
        fig.savefig(os.path.join(FIGDIR, "fig8_combined_summary.pdf"))
    plt.close(fig)
    print("  Saved fig8_combined_summary")


def generate_latex_table(all_runs, kv_bytes_per_token, baselines, save=True):
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{ASR-KF-EGR compression results across models and tau settings.}",
        r"\label{tab:results}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Model & Tau & Total & Active & Frozen & Comp.\% & KV Save (MB) & tok/s & BL tok/s \\",
        r"\midrule",
    ]

    for model_name, runs in all_runs.items():
        short = model_name.split("/")[-1]
        bpt = kv_bytes_per_token[model_name]
        bl_toks = baselines[model_name]["tok_s"]
        for run in runs:
            base_mb = run["total"] * bpt / 1024**2
            comp_mb = run["active"] * bpt / 1024**2
            save_mb = base_mb - comp_mb
            lines.append(
                f"{short} & {run['tau_label']} & {run['total']} & {run['active']} & "
                f"{run['frozen']} & {run['comp']*100:.1f}\\% & {save_mb:.2f} & "
                f"{run['tok_s']:.1f} & {bl_toks:.1f} \\\\"
            )
        lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        r"\end{table}",
    ]

    latex = "\n".join(lines)
    if save:
        path = os.path.join(FIGDIR, "table1_results.tex")
        with open(path, "w") as f:
            f.write(latex)
        print(f"  Saved table1_results.tex")
    return latex


def benchmark_model(model_name, prompt, max_tokens=500):
    print(f"\n{'='*70}")
    print(f"  BENCHMARKING: {model_name}")
    print(f"{'='*70}")

    print("Loading model...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()

    mc = model.config
    n_layers = mc.num_hidden_layers
    n_heads = getattr(mc, "num_key_value_heads", mc.num_attention_heads)
    d_k = mc.hidden_size // mc.num_attention_heads
    kv_bytes = 2 * n_layers * n_heads * d_k * 2

    print(f"  {n_layers}L / {mc.num_attention_heads}H (KV: {n_heads}) / d_k={d_k}")
    print(f"  KV per token: {kv_bytes/1024:.1f} KB")

    print("  Calibrating scores...")
    cal = calibrate(model, tok)
    print(f"    P50={cal['p50']:.4f}  P75={cal['p75']:.4f}  P90={cal['p90']:.4f}")

    print("  Running baseline...")
    bl = run_baseline(model, tok, prompt, max_tokens)
    print(f"    {bl['n_gen']} tokens, {bl['tok_s']:.1f} tok/s")

    runs = []
    for tau_label, tau_val in [("P50", cal["p50"]), ("P75", cal["p75"]), ("P90", cal["p90"])]:
        print(f"  Running ASR-KF-EGR (tau={tau_label}={tau_val:.4f})...")
        r = run_with_cache(model, tok, prompt, n_layers, n_heads, d_k,
                           max_new_tokens=max_tokens, tau=tau_val,
                           k_softness=2.0, sliding_window=32, record_every=1)
        r["tau_label"] = tau_label
        runs.append(r)
        print(f"    {r['n_gen']} tokens, {r['comp']:.1%} compression, {r['tok_s']:.1f} tok/s")

    print("  Running tau sensitivity sweep...")
    tau_sweep = []
    tau_values = np.linspace(cal["p25"] * 0.5, cal["p90"] * 1.5, 8)
    for tau_val in tau_values:
        r = run_with_cache(model, tok, prompt, n_layers, n_heads, d_k,
                           max_new_tokens=max_tokens, tau=float(tau_val),
                           record_every=50)
        tau_sweep.append({"tau": float(tau_val), "comp": r["comp"],
                          "active": r["active"], "frozen": r["frozen"],
                          "tok_s": r["tok_s"]})
        print(f"    tau={tau_val:.4f} -> {r['comp']:.1%}")

    print("  Running quality comparison...")
    quality = run_quality_comparison(model, tok, prompt, n_layers, n_heads, d_k,
                                     max_new_tokens=100, tau=cal["p75"])
    print(f"    Agreement: {quality['overall_agreement']:.1%}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "runs": runs,
        "baseline": bl,
        "calibration": cal,
        "tau_sweep": tau_sweep,
        "quality": quality,
        "kv_bytes": kv_bytes,
    }


def main():
    torch.manual_seed(42)

    prompt = (
        "Write a comprehensive tutorial on building a web application from scratch. "
        "Cover setting up Node.js, creating REST APIs with Express, database design "
        "with PostgreSQL, frontend with React, and JWT authentication. "
        "Provide code examples for each section."
    )

    models = [
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "Qwen/Qwen2.5-3B-Instruct",
    ]

    all_runs = {}
    baselines = {}
    kv_bytes_per_token = {}
    cal_data = {}
    tau_sweep_results = {}
    quality_data = {}

    for model_name in models:
        result = benchmark_model(model_name, prompt, max_tokens=500)

        all_runs[model_name] = result["runs"]
        baselines[model_name] = result["baseline"]
        kv_bytes_per_token[model_name] = result["kv_bytes"]
        cal_data[model_name] = result["calibration"]
        tau_sweep_results[model_name] = result["tau_sweep"]
        quality_data[model_name] = result["quality"]

    print("\n\nSaving raw data...")
    raw_data = {}
    for model_name in models:
        raw_data[model_name] = {
            "runs": [{k: v for k, v in r.items() if k != "text"} for r in all_runs[model_name]],
            "baseline": {k: v for k, v in baselines[model_name].items() if k != "text"},
            "kv_bytes": kv_bytes_per_token[model_name],
            "calibration": {k: v for k, v in cal_data[model_name].items()},
            "tau_sweep": tau_sweep_results[model_name],
            "quality": {
                "exact_match_rate": quality_data[model_name]["exact_match_rate"],
                "word_overlap_f1": quality_data[model_name]["word_overlap_f1"],
                "short_results": [{k: v for k, v in r.items()} for r in quality_data[model_name]["short_results"]],
            },
        }
    with open(os.path.join(FIGDIR, "benchmark_data.json"), "w") as f:
        json.dump(raw_data, f, indent=2, default=str)
    print("  Saved benchmark_data.json")

    print("\nGenerating figures...")
    fig1_compression_timeline(all_runs)
    fig2_memory_savings(all_runs, kv_bytes_per_token)
    fig3_active_frozen_area(all_runs)
    fig4_throughput(all_runs, baselines)
    fig5_tau_sensitivity(tau_sweep_results)
    fig6_score_distribution(cal_data)
    fig7_quality_agreement(quality_data)
    fig8_combined_summary(all_runs, kv_bytes_per_token, baselines)
    generate_latex_table(all_runs, kv_bytes_per_token, baselines)

    print(f"\n\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    for model_name in models:
        short = model_name.split("/")[-1]
        best = max(all_runs[model_name], key=lambda r: r["comp"])
        bpt = kv_bytes_per_token[model_name]
        base_mb = best["total"] * bpt / 1024**2
        comp_mb = best["active"] * bpt / 1024**2
        qa = quality_data[model_name]["overall_agreement"]
        print(f"\n  {short}:")
        print(f"    Best compression: {best['comp']:.1%} (tau={best['tau_label']})")
        print(f"    KV memory: {base_mb:.2f}MB -> {comp_mb:.2f}MB (saved {base_mb-comp_mb:.2f}MB)")
        print(f"    Throughput: {best['tok_s']:.1f} tok/s (baseline: {baselines[model_name]['tok_s']:.1f})")
        print(f"    Quality agreement: {qa:.1%}")

    print(f"\n  All figures saved to: {FIGDIR}/")
    print(f"  Files: fig1-fig8 (.png + .pdf), table1_results.tex, benchmark_data.json")


if __name__ == "__main__":
    main()
