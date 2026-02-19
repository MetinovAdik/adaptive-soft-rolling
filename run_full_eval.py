#!/usr/bin/env python3

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import math
import time
import gc
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from datasets import load_dataset

from asrkf_cuda._C import ASRKFCacheEngine
from asrkf_cuda.python.hf_integration import ASRKFHFCache

EVAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results")
os.makedirs(EVAL_DIR, exist_ok=True)

DEVICE = "cuda"
SEED = 42
SKIP_TO = 1

MODEL_CANDIDATES = [
    "Qwen/Qwen2.5-7B-Instruct",
]

PPL_PREFILL_LEN = 128
PPL_EVAL_LEN = 10000

CAL_EVAL_LEN = 2000
CAL_TAU_SWEEP = [1, 5, 10, 20, 30, 50, 100, 500, 1000, 1500, 1970, 2000, 5000]
CAL_TARGETS = {"Light": 0.10, "Moderate": 0.40, "Aggressive": 0.50}

SCALING_LENGTHS = [1024, 2048, 4096]

BASELINE_BUDGETS = [1536, 2048, 3072, 4096, 6144]
H2O_RECENT_RATIO = 0.33
STREAMING_N_SINK = 4

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

COLORS = {
    "baseline": "#4C72B0",
    "asrkf_light": "#64B5CD",
    "asrkf_moderate": "#8172B3",
    "asrkf_aggressive": "#CCB974",
    "h2o": "#DD8452",
    "streaming": "#C44E52",
    "active": "#55A868",
    "frozen": "#C44E52",
}


def gpu_mem_mb():
    return torch.cuda.memory_allocated() / 1024**2


def get_layer_kv(past_kv):
    return [(layer[0], layer[1]) for layer in past_kv]


def load_model(model_name, device=DEVICE):
    print(f"  Loading {model_name}...")
    mem0 = gpu_mem_mb()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="eager",
    )
    model.eval()
    mem1 = gpu_mem_mb()

    mc = model.config
    n_layers = mc.num_hidden_layers
    n_heads = getattr(mc, "num_key_value_heads", mc.num_attention_heads)
    d_k = mc.hidden_size // mc.num_attention_heads
    kv_bytes_per_token = 2 * n_layers * n_heads * d_k * 2

    info = {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_attention_heads": mc.num_attention_heads,
        "d_k": d_k,
        "kv_bytes_per_token": kv_bytes_per_token,
        "model_memory_mb": mem1 - mem0,
    }
    print(f"    {n_layers}L / {mc.num_attention_heads}H (KV: {n_heads}) / d_k={d_k}")
    print(f"    Model memory: {info['model_memory_mb']:.0f} MB")
    return model, tokenizer, info


@torch.no_grad()
def calibrate_tau(model, tokenizer, model_info, device=DEVICE):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join([t for t in ds["text"] if t.strip()])
    max_pos = getattr(model.config, "max_position_embeddings", 131072)
    max_encode = min(max_pos, PPL_PREFILL_LEN + CAL_EVAL_LEN + 256)
    val_tokens = tokenizer.encode(text, return_tensors="pt",
                                  truncation=True, max_length=max_encode)[0]

    n_layers = model_info["n_layers"]
    n_heads = model_info["n_heads"]
    d_k = model_info["d_k"]
    prefill = PPL_PREFILL_LEN
    eval_len = CAL_EVAL_LEN

    total_needed = prefill + eval_len
    if val_tokens.shape[0] < total_needed:
        eval_len = val_tokens.shape[0] - prefill - 16
    input_tokens = val_tokens[:prefill + eval_len].to(device)

    sweep_results = []

    prefill_ids = input_tokens[:prefill].unsqueeze(0)
    out = model(prefill_ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :].float()
    bl_nlls = []
    for i in range(eval_len):
        target = input_tokens[prefill + i]
        nll = F.cross_entropy(logits[0:1], target.unsqueeze(0)).item()
        if not (math.isnan(nll) or math.isinf(nll)):
            bl_nlls.append(nll)
        if i == eval_len - 1:
            break
        next_tok = input_tokens[prefill + i].unsqueeze(0).unsqueeze(0)
        out = model(next_tok, use_cache=True, past_key_values=past)
        past = out.past_key_values
        logits = out.logits[:, -1, :].float()
    bl_ppl = math.exp(sum(bl_nlls) / len(bl_nlls)) if bl_nlls else float("inf")
    print(f"    Validation baseline PPL: {bl_ppl:.2f} ({eval_len} tokens)")

    for tau in CAL_TAU_SWEEP:
        engine = ASRKFCacheEngine(
            max_seq_len=prefill + eval_len + 64,
            n_layers=n_layers, n_heads=n_heads, d_k=d_k,
            tau=tau, k_softness=2.0, sliding_window=32, d_v=d_k,
        )

        prefill_ids = input_tokens[:prefill].unsqueeze(0)
        out = model(prefill_ids, use_cache=True)
        past = out.past_key_values
        lkv = get_layer_kv(past)

        for pos in range(prefill):
            K = torch.stack([lkv[l][0][0, :, pos, :] for l in range(n_layers)]).half().contiguous()
            V = torch.stack([lkv[l][1][0, :, pos, :] for l in range(n_layers)]).half().contiguous()
            Q = lkv[-1][0][0, :, pos, :].half().contiguous()
            engine.step(Q, K, V)
        torch.cuda.synchronize()

        nlls = []
        per_step_comp = []
        logits = out.logits[:, -1, :].float()
        seq_len = prefill

        for i in range(eval_len):
            target = input_tokens[prefill + i]
            nll = F.cross_entropy(logits[0:1], target.unsqueeze(0)).item()
            if not (math.isnan(nll) or math.isinf(nll)):
                nlls.append(nll)
            if i == eval_len - 1:
                break

            next_tok = input_tokens[prefill + i].unsqueeze(0).unsqueeze(0)
            seq_len += 1

            frozen_mask = engine.is_frozen_mask
            mask = torch.ones(1, seq_len, device=device, dtype=torch.long)
            n_eng = frozen_mask.shape[0]
            if n_eng > 0:
                mask[0, :n_eng] = (~frozen_mask).long()
            mask[0, -1] = 1

            n_masked = (mask[0] == 0).sum().item()
            per_step_comp.append(n_masked / seq_len if seq_len > 0 else 0)

            out = model(next_tok, use_cache=True, past_key_values=past, attention_mask=mask)
            past = out.past_key_values
            logits = out.logits[:, -1, :].float()

            lkv = get_layer_kv(past)
            K = torch.stack([lkv[l][0][0, :, -1, :] for l in range(n_layers)]).half().contiguous()
            V = torch.stack([lkv[l][1][0, :, -1, :] for l in range(n_layers)]).half().contiguous()
            Q_new = lkv[-1][0][0, :, -1, :].half().contiguous()
            torch.cuda.synchronize()
            engine.step(Q_new, K, V, logits[0].contiguous())
            torch.cuda.synchronize()

        ppl = math.exp(sum(nlls) / len(nlls)) if nlls else float("inf")
        avg_comp = np.mean(per_step_comp) if per_step_comp else 0
        delta = (ppl / bl_ppl - 1) * 100

        sweep_results.append({"tau": tau, "comp": avg_comp, "ppl": ppl, "delta": delta})
        print(f"    tau={tau:>6.0f}: comp={avg_comp*100:5.1f}%  PPL={ppl:.2f} ({delta:+.1f}%)")
        torch.cuda.empty_cache()

    sweep_results.sort(key=lambda r: r["comp"])

    cal = {}
    for label, target in CAL_TARGETS.items():
        best = min(sweep_results, key=lambda r: abs(r["comp"] - target))
        cal[label] = {"tau": best["tau"], "comp": best["comp"],
                      "ppl": best["ppl"], "delta": best["delta"]}

    labels = list(CAL_TARGETS.keys())
    for i in range(1, len(labels)):
        if cal[labels[i]]["comp"] <= cal[labels[i-1]]["comp"]:
            candidates = [r for r in sweep_results
                          if r["comp"] > cal[labels[i-1]]["comp"]]
            if candidates:
                best = min(candidates, key=lambda r: abs(r["comp"] - CAL_TARGETS[labels[i]]))
                cal[labels[i]] = {"tau": best["tau"], "comp": best["comp"],
                                  "ppl": best["ppl"], "delta": best["delta"]}

    ppls = [cal[l]["ppl"] for l in labels]
    comps = [cal[l]["comp"] for l in labels]
    ppl_mono = all(ppls[i] <= ppls[i+1] for i in range(len(ppls)-1))
    comp_mono = all(comps[i] <= comps[i+1] for i in range(len(comps)-1))

    print(f"    Selected operating points:")
    for label in labels:
        c = cal[label]
        print(f"      {label}: tau={c['tau']:.0f} → comp={c['comp']*100:.1f}% PPL={c['ppl']:.2f} ({c['delta']:+.1f}%)")
    print(f"    Compression monotonic: {'YES' if comp_mono else 'NO'}")
    print(f"    PPL monotonic: {'YES' if ppl_mono else 'WARNING: NO'}")

    cal["baseline_ppl"] = bl_ppl
    cal["sweep"] = sweep_results
    return cal


def cleanup_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def generate_baseline(model, tokenizer, prompt, max_new_tokens=200):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    prompt_len = inputs["input_ids"].shape[1]
    t0 = time.time()
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
    )
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    n_gen = out.shape[1] - prompt_len
    text = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)
    return {
        "text": text,
        "n_generated": n_gen,
        "time_s": elapsed,
        "tok_per_sec": n_gen / elapsed if elapsed > 0 else 0,
        "compression": 0.0,
        "method": "baseline",
    }


@torch.no_grad()
def generate_asrkf(model, tokenizer, prompt, max_new_tokens=200,
                   tau=0.5, k_softness=2.0, sliding_window=32, model_info=None):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]
    prompt_len = input_ids.shape[1]
    total_len = prompt_len + max_new_tokens + 64
    n_layers = model_info["n_layers"]
    n_heads = model_info["n_heads"]
    d_k = model_info["d_k"]

    engine = ASRKFCacheEngine(
        max_seq_len=total_len, n_layers=n_layers, n_heads=n_heads,
        d_k=d_k, tau=tau, k_softness=k_softness,
        sliding_window=sliding_window, d_v=d_k,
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

        if step % 10 == 0 or step == max_new_tokens - 1:
            timeline.append({
                "step": step, "seq_len": engine.seq_len,
                "active": engine.n_active, "frozen": engine.n_frozen,
                "compression": engine.compression_ratio,
            })

    elapsed = time.time() - t0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return {
        "text": text,
        "n_generated": len(gen_ids),
        "time_s": elapsed,
        "tok_per_sec": len(gen_ids) / elapsed if elapsed > 0 else 0,
        "compression": engine.compression_ratio,
        "total_tokens": engine.seq_len,
        "active": engine.n_active,
        "frozen": engine.n_frozen,
        "timeline": timeline,
        "method": "asrkf",
        "tau": tau,
    }


@torch.no_grad()
def generate_h2o(model, tokenizer, prompt, max_new_tokens=200,
                 budget=192, recent_window=64, model_info=None):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]
    prompt_len = input_ids.shape[1]
    n_layers = model_info["n_layers"]

    out = model(input_ids, use_cache=True, output_attentions=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :]

    seq_len = prompt_len
    cumulative_attn = torch.zeros(prompt_len, device=DEVICE)
    for layer_attn in out.attentions:
        cumulative_attn += layer_attn[0].sum(dim=(0, 1)).to(cumulative_attn.dtype)
    cumulative_attn /= n_layers

    gen_ids = []
    n_virtually_evicted = 0
    t0 = time.time()

    for step in range(max_new_tokens):
        tok = logits.argmax(dim=-1, keepdim=True)
        gen_ids.append(tok.item())
        if tok.item() == tokenizer.eos_token_id:
            break

        seq_len += 1
        mask = torch.ones(1, seq_len, device=DEVICE, dtype=torch.long)

        if seq_len > budget:
            heavy_budget = budget - recent_window
            if heavy_budget > 0 and seq_len > recent_window:
                scores = cumulative_attn[:seq_len - 1].clone()
                if seq_len - 1 > recent_window:
                    candidate_scores = scores[:seq_len - 1 - recent_window]
                    _, top_idx = candidate_scores.topk(
                        min(heavy_budget, len(candidate_scores))
                    )
                    mask[0, :seq_len - 1 - recent_window] = 0
                    mask[0, top_idx] = 1
                mask[0, max(0, seq_len - 1 - recent_window):] = 1
            n_virtually_evicted = (mask[0] == 0).sum().item()

        out = model(
            tok, past_key_values=past, use_cache=True,
            attention_mask=mask, output_attentions=True,
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :]

        new_attn = torch.zeros(1, device=DEVICE)
        for layer_attn in out.attentions:
            new_attn_layer = layer_attn[0, :, 0, :].sum(dim=0)
            if len(new_attn_layer) <= len(cumulative_attn):
                cumulative_attn[:len(new_attn_layer)] += new_attn_layer.to(
                    cumulative_attn.dtype) / n_layers
            else:
                extra = torch.zeros(
                    len(new_attn_layer) - len(cumulative_attn), device=DEVICE
                )
                cumulative_attn = torch.cat([cumulative_attn, extra])
                cumulative_attn[:len(new_attn_layer)] += new_attn_layer.to(
                    cumulative_attn.dtype) / n_layers

    elapsed = time.time() - t0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    total = prompt_len + len(gen_ids)
    comp = n_virtually_evicted / total if total > 0 else 0.0

    return {
        "text": text,
        "n_generated": len(gen_ids),
        "time_s": elapsed,
        "tok_per_sec": len(gen_ids) / elapsed if elapsed > 0 else 0,
        "compression": comp,
        "total_tokens": total,
        "active": total - n_virtually_evicted,
        "evicted": n_virtually_evicted,
        "method": "h2o",
        "budget": budget,
    }


@torch.no_grad()
def generate_streamingllm(model, tokenizer, prompt, max_new_tokens=200,
                          n_sink=4, window_size=188, model_info=None):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]
    prompt_len = input_ids.shape[1]

    out = model(input_ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :]

    gen_ids = []
    seq_len = prompt_len
    n_virtually_evicted = 0
    t0 = time.time()

    for step in range(max_new_tokens):
        tok = logits.argmax(dim=-1, keepdim=True)
        gen_ids.append(tok.item())
        if tok.item() == tokenizer.eos_token_id:
            break

        seq_len += 1
        budget = n_sink + window_size

        mask = torch.ones(1, seq_len, device=DEVICE, dtype=torch.long)
        if seq_len > budget:
            mask[0, :] = 0
            mask[0, :min(n_sink, seq_len)] = 1
            mask[0, max(0, seq_len - window_size):] = 1
            n_virtually_evicted = (mask[0] == 0).sum().item()

        out = model(
            tok, past_key_values=past, use_cache=True,
            attention_mask=mask,
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :]

    elapsed = time.time() - t0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    total = prompt_len + len(gen_ids)
    comp = n_virtually_evicted / total if total > 0 else 0.0

    return {
        "text": text,
        "n_generated": len(gen_ids),
        "time_s": elapsed,
        "tok_per_sec": len(gen_ids) / elapsed if elapsed > 0 else 0,
        "compression": comp,
        "total_tokens": total,
        "active": total - n_virtually_evicted,
        "evicted": n_virtually_evicted,
        "method": "streamingllm",
        "n_sink": n_sink,
        "window_size": window_size,
    }


def load_wikitext2():
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join([t for t in ds["text"] if t.strip()])
    return text


@torch.no_grad()
def compute_perplexity_baseline(model, tokenizer, tokens,
                                prefill_len=PPL_PREFILL_LEN,
                                eval_len=PPL_EVAL_LEN):
    total_len = prefill_len + eval_len
    if tokens.shape[0] < total_len:
        eval_len = tokens.shape[0] - prefill_len - 1
        total_len = prefill_len + eval_len
    input_tokens = tokens[:total_len].to(DEVICE)

    CHUNK_SIZE = 512
    nlls = []
    past = None

    start = 0
    while start < prefill_len:
        end = min(start + CHUNK_SIZE, prefill_len)
        chunk = input_tokens[start:end].unsqueeze(0)
        out = model(chunk, use_cache=True, past_key_values=past)
        past = out.past_key_values
        start = end

    logits = out.logits[:, -1:, :].float()

    eval_start = prefill_len
    while eval_start < total_len:
        eval_end = min(eval_start + CHUNK_SIZE, total_len)
        chunk_tokens = input_tokens[eval_start:eval_end]
        chunk_len = chunk_tokens.shape[0]

        target = chunk_tokens[0]
        nll = F.cross_entropy(logits[0, -1:], target.unsqueeze(0)).item()
        if not (math.isnan(nll) or math.isinf(nll)):
            nlls.append(nll)

        chunk_input = chunk_tokens.unsqueeze(0)
        out = model(chunk_input, use_cache=True, past_key_values=past)
        past = out.past_key_values
        chunk_logits = out.logits[0].float()

        for j in range(1, chunk_len):
            if eval_start + j >= total_len:
                break
            target = chunk_tokens[j]
            nll = F.cross_entropy(chunk_logits[j-1:j], target.unsqueeze(0)).item()
            if not (math.isnan(nll) or math.isinf(nll)):
                nlls.append(nll)

        logits = out.logits[:, -1:, :].float()
        eval_start = eval_end

        if len(nlls) % 2000 == 0 and len(nlls) > 0:
            print(f"      ... {len(nlls)} tokens scored, running PPL={math.exp(sum(nlls)/len(nlls)):.2f}")

    if not nlls:
        return float("inf")
    ppl = math.exp(sum(nlls) / len(nlls))
    return ppl


@torch.no_grad()
def compute_perplexity_asrkf(model, tokenizer, tokens, tau, model_info,
                             prefill_len=PPL_PREFILL_LEN, eval_len=PPL_EVAL_LEN):
    n_layers = model_info["n_layers"]
    n_heads = model_info["n_heads"]
    d_k = model_info["d_k"]

    actual_eval = min(eval_len, tokens.shape[0] - prefill_len - 1)
    total_len = prefill_len + actual_eval + 64

    engine = ASRKFCacheEngine(
        max_seq_len=total_len, n_layers=n_layers, n_heads=n_heads,
        d_k=d_k, tau=tau, k_softness=2.0, sliding_window=32, d_v=d_k,
    )

    input_tokens = tokens[:prefill_len + actual_eval].to(DEVICE)

    prefill_ids = input_tokens[:prefill_len].unsqueeze(0)
    out = model(prefill_ids, use_cache=True)
    past = out.past_key_values
    lkv = get_layer_kv(past)

    for pos in range(prefill_len):
        K = torch.stack([lkv[l][0][0, :, pos, :] for l in range(n_layers)]).half().contiguous()
        V = torch.stack([lkv[l][1][0, :, pos, :] for l in range(n_layers)]).half().contiguous()
        Q = lkv[-1][0][0, :, pos, :].half().contiguous()
        engine.step(Q, K, V)
    torch.cuda.synchronize()

    nlls = []
    per_step_comp = []
    logits = out.logits[:, -1, :].float()
    seq_len = prefill_len
    t0 = time.time()

    for i in range(actual_eval):
        target = input_tokens[prefill_len + i]
        nll = F.cross_entropy(logits[0:1], target.unsqueeze(0)).item()
        if not (math.isnan(nll) or math.isinf(nll)):
            nlls.append(nll)

        if i == actual_eval - 1:
            break

        next_tok = input_tokens[prefill_len + i].unsqueeze(0).unsqueeze(0)
        seq_len += 1

        frozen_mask = engine.is_frozen_mask
        mask = torch.ones(1, seq_len, device=DEVICE, dtype=torch.long)
        n_eng = frozen_mask.shape[0]
        if n_eng > 0:
            mask[0, :n_eng] = (~frozen_mask).long()
        mask[0, -1] = 1

        n_masked = (mask[0] == 0).sum().item()
        per_step_comp.append(n_masked / seq_len)

        out = model(next_tok, use_cache=True, past_key_values=past,
                     attention_mask=mask)
        past = out.past_key_values
        logits = out.logits[:, -1, :].float()

        lkv = get_layer_kv(past)
        K = torch.stack([lkv[l][0][0, :, -1, :] for l in range(n_layers)]).half().contiguous()
        V = torch.stack([lkv[l][1][0, :, -1, :] for l in range(n_layers)]).half().contiguous()
        Q = lkv[-1][0][0, :, -1, :].half().contiguous()

        torch.cuda.synchronize()
        engine.step(Q, K, V, logits[0].contiguous())
        torch.cuda.synchronize()

        if (i + 1) % 2000 == 0:
            elapsed = time.time() - t0
            running_ppl = math.exp(sum(nlls) / len(nlls))
            avg_c = np.mean(per_step_comp)
            print(f"      ... {i+1}/{actual_eval} tokens, PPL={running_ppl:.2f}, "
                  f"comp={avg_c*100:.1f}%, {(i+1)/elapsed:.1f} tok/s")

    if not nlls:
        return float("inf"), 0.0
    ppl = math.exp(sum(nlls) / len(nlls))
    avg_comp = np.mean(per_step_comp) if per_step_comp else 0.0
    return ppl, avg_comp


@torch.no_grad()
def compute_perplexity_h2o(model, tokenizer, tokens, budget, recent_window,
                           model_info, prefill_len=PPL_PREFILL_LEN,
                           eval_len=PPL_EVAL_LEN):
    n_layers = model_info["n_layers"]
    actual_eval = min(eval_len, tokens.shape[0] - prefill_len - 1)
    input_tokens = tokens[:prefill_len + actual_eval].to(DEVICE)

    prefill_ids = input_tokens[:prefill_len].unsqueeze(0)
    out = model(prefill_ids, use_cache=True, output_attentions=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :].float()

    cumulative_attn = torch.zeros(prefill_len, device=DEVICE)
    for layer_attn in out.attentions:
        cumulative_attn += layer_attn[0].sum(dim=(0, 1)).to(cumulative_attn.dtype)
    cumulative_attn /= n_layers

    nlls = []
    per_step_comp = []
    seq_len = prefill_len
    t0 = time.time()

    for i in range(actual_eval):
        target = input_tokens[prefill_len + i]
        nll = F.cross_entropy(logits[0:1], target.unsqueeze(0)).item()
        if not (math.isnan(nll) or math.isinf(nll)):
            nlls.append(nll)

        if i == actual_eval - 1:
            break

        next_tok = input_tokens[prefill_len + i].unsqueeze(0).unsqueeze(0)
        seq_len += 1

        mask = torch.ones(1, seq_len, device=DEVICE, dtype=torch.long)
        if seq_len > budget:
            heavy_budget = budget - recent_window
            if heavy_budget > 0 and seq_len > recent_window:
                scores = cumulative_attn[:seq_len - 1].clone()
                n_candidates = max(0, seq_len - 1 - recent_window)
                if n_candidates > 0:
                    candidate_scores = scores[:n_candidates]
                    n_keep = min(heavy_budget, len(candidate_scores))
                    _, top_idx = candidate_scores.topk(n_keep)
                    mask[0, :n_candidates] = 0
                    mask[0, top_idx] = 1
                mask[0, max(0, seq_len - recent_window):] = 1

        n_masked = (mask[0] == 0).sum().item()
        per_step_comp.append(n_masked / seq_len if seq_len > 0 else 0)

        out = model(
            next_tok, past_key_values=past, use_cache=True,
            attention_mask=mask, output_attentions=True,
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :].float()

        for layer_attn in out.attentions:
            new_attn = layer_attn[0, :, 0, :].sum(dim=0).to(cumulative_attn.dtype)
            if len(new_attn) > len(cumulative_attn):
                extra = torch.zeros(len(new_attn) - len(cumulative_attn), device=DEVICE)
                cumulative_attn = torch.cat([cumulative_attn, extra])
            cumulative_attn[:len(new_attn)] += new_attn / n_layers

        if (i + 1) % 2000 == 0:
            elapsed = time.time() - t0
            running_ppl = math.exp(sum(nlls) / len(nlls))
            avg_c = np.mean(per_step_comp)
            print(f"      ... {i+1}/{actual_eval} tokens, PPL={running_ppl:.2f}, "
                  f"comp={avg_c:.1%}, {(i+1)/elapsed:.1f} tok/s")

    if not nlls:
        return float("inf"), 0.0
    ppl = math.exp(sum(nlls) / len(nlls))
    avg_comp = np.mean(per_step_comp) if per_step_comp else 0.0
    return ppl, avg_comp


@torch.no_grad()
def compute_perplexity_streamingllm(model, tokenizer, tokens, n_sink,
                                     window_size, model_info,
                                     prefill_len=PPL_PREFILL_LEN,
                                     eval_len=PPL_EVAL_LEN):
    actual_eval = min(eval_len, tokens.shape[0] - prefill_len - 1)
    input_tokens = tokens[:prefill_len + actual_eval].to(DEVICE)

    prefill_ids = input_tokens[:prefill_len].unsqueeze(0)
    out = model(prefill_ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[:, -1, :].float()

    nlls = []
    per_step_comp = []
    seq_len = prefill_len
    t0 = time.time()
    total_budget = n_sink + window_size

    for i in range(actual_eval):
        target = input_tokens[prefill_len + i]
        nll = F.cross_entropy(logits[0:1], target.unsqueeze(0)).item()
        if not (math.isnan(nll) or math.isinf(nll)):
            nlls.append(nll)

        if i == actual_eval - 1:
            break

        next_tok = input_tokens[prefill_len + i].unsqueeze(0).unsqueeze(0)
        seq_len += 1

        mask = torch.ones(1, seq_len, device=DEVICE, dtype=torch.long)
        if seq_len > total_budget:
            mask[0, :] = 0
            mask[0, :min(n_sink, seq_len)] = 1
            mask[0, max(0, seq_len - window_size):] = 1

        n_masked = (mask[0] == 0).sum().item()
        per_step_comp.append(n_masked / seq_len if seq_len > 0 else 0)

        out = model(
            next_tok, past_key_values=past, use_cache=True,
            attention_mask=mask,
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :].float()

        if (i + 1) % 2000 == 0:
            elapsed = time.time() - t0
            running_ppl = math.exp(sum(nlls) / len(nlls))
            avg_c = np.mean(per_step_comp)
            print(f"      ... {i+1}/{actual_eval} tokens, PPL={running_ppl:.2f}, "
                  f"comp={avg_c:.1%}, {(i+1)/elapsed:.1f} tok/s")

    if not nlls:
        return float("inf"), 0.0
    ppl = math.exp(sum(nlls) / len(nlls))
    avg_comp = np.mean(per_step_comp) if per_step_comp else 0.0
    return ppl, avg_comp


@torch.no_grad()
def run_compression_scaling(model, tokenizer, model_info, cal,
                            tau_labels, lengths=SCALING_LENGTHS):
    prompt = (
        "Write a very long, detailed essay covering the entire history of computing "
        "from the invention of the abacus through modern artificial intelligence. "
        "Include key figures, technological breakthroughs, and their societal impact. "
        "Cover mechanical calculators, Babbage's Analytical Engine, vacuum tubes, "
        "transistors, integrated circuits, personal computers, the internet, "
        "smartphones, cloud computing, and AI. Be thorough and detailed."
    )

    n_layers = model_info["n_layers"]
    n_heads = model_info["n_heads"]
    d_k = model_info["d_k"]

    results = {}
    for tau_label in tau_labels:
        tau_val = cal[tau_label]["tau"]
        tau_results = []
        for target_len in lengths:
            print(f"      Scaling: tau={tau_label} ({tau_val:.0f}), target={target_len} tokens...")
            total_len = target_len + 256

            engine = ASRKFCacheEngine(
                max_seq_len=total_len, n_layers=n_layers, n_heads=n_heads,
                d_k=d_k, tau=tau_val, k_softness=2.0,
                sliding_window=32, d_v=d_k,
            )

            inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
            input_ids = inputs["input_ids"]
            prompt_len = input_ids.shape[1]

            out = model(input_ids, use_cache=True)
            past = out.past_key_values
            lkv = get_layer_kv(past)

            for pos in range(prompt_len):
                K = torch.stack([lkv[l][0][0, :, pos, :]
                                 for l in range(n_layers)]).half().contiguous()
                V = torch.stack([lkv[l][1][0, :, pos, :]
                                 for l in range(n_layers)]).half().contiguous()
                Q = lkv[-1][0][0, :, pos, :].half().contiguous()
                engine.step(Q, K, V)
            torch.cuda.synchronize()

            logits = out.logits[:, -1, :]
            gen_tokens = 0
            timeline = []
            t0 = time.time()

            for step in range(target_len):
                tok = logits.argmax(dim=-1, keepdim=True)
                if tok.item() == tokenizer.eos_token_id:
                    break
                gen_tokens += 1

                out = model(tok, use_cache=True, past_key_values=past)
                past = out.past_key_values
                logits = out.logits[:, -1, :]

                lkv = get_layer_kv(past)
                K = torch.stack([lkv[l][0][0, :, -1, :]
                                 for l in range(n_layers)]).half().contiguous()
                V = torch.stack([lkv[l][1][0, :, -1, :]
                                 for l in range(n_layers)]).half().contiguous()
                Q = lkv[-1][0][0, :, -1, :].half().contiguous()

                torch.cuda.synchronize()
                engine.step(Q, K, V, logits[0].float().contiguous())
                torch.cuda.synchronize()

                if (step + 1) % 100 == 0 or step == target_len - 1:
                    timeline.append({
                        "generated": gen_tokens,
                        "seq_len": engine.seq_len,
                        "active": engine.n_active,
                        "frozen": engine.n_frozen,
                        "compression": engine.compression_ratio,
                    })

            elapsed = time.time() - t0
            tau_results.append({
                "target_len": target_len,
                "actual_generated": gen_tokens,
                "seq_len": engine.seq_len,
                "active": engine.n_active,
                "frozen": engine.n_frozen,
                "compression": engine.compression_ratio,
                "tok_per_sec": gen_tokens / elapsed if elapsed > 0 else 0,
                "timeline": timeline,
            })
            print(f"        Generated {gen_tokens} tokens, "
                  f"compression={engine.compression_ratio:.1%}")
            torch.cuda.empty_cache()

        results[tau_label] = tau_results

    return results


def plot_perplexity(ppl_results, model_short_names, save=True):
    fig, axes = plt.subplots(1, len(ppl_results), figsize=(7 * len(ppl_results), 5),
                             squeeze=False)

    for col, (model_name, data) in enumerate(ppl_results.items()):
        ax = axes[0, col]
        short = model_short_names[model_name]
        baseline_ppl = data.get("Baseline", 0)

        asrkf_comps, asrkf_ppls = [], []
        for key in data:
            if key.startswith("ASR-KF") and isinstance(data[key], (int, float)):
                asrkf_ppls.append(data[key])
        asrkf_comp_data = data.get("ASR-KF_comp", {})
        for key in ["ASR-KF Light", "ASR-KF Moderate", "ASR-KF Aggressive"]:
            if key in data and isinstance(data[key], (int, float)):
                comp = asrkf_comp_data.get(key, 0)
                asrkf_comps.append(comp * 100)
                asrkf_ppls.append(data[key])

        if not asrkf_comps:
            for key in data:
                if key.startswith("ASR-KF") and isinstance(data[key], (int, float)):
                    asrkf_ppls.append(data[key])

        h2o_curve = data.get("H2O_curve", [])
        h2o_comps = [p["compression"] * 100 for p in h2o_curve]
        h2o_ppls = [p["ppl"] for p in h2o_curve]

        sllm_curve = data.get("StreamingLLM_curve", [])
        sllm_comps = [p["compression"] * 100 for p in sllm_curve]
        sllm_ppls = [p["ppl"] for p in sllm_curve]

        ax.axhline(y=baseline_ppl, color=COLORS["baseline"], linestyle="--",
                   linewidth=1.5, label=f"Baseline ({baseline_ppl:.2f})", alpha=0.7)

        if h2o_comps:
            ax.plot(h2o_comps, h2o_ppls, "o-", color=COLORS["h2o"],
                    linewidth=2, markersize=6, label="H2O")
        if sllm_comps:
            ax.plot(sllm_comps, sllm_ppls, "s-", color=COLORS["streaming"],
                    linewidth=2, markersize=6, label="StreamingLLM")

        if asrkf_comps:
            ax.plot(asrkf_comps, asrkf_ppls[:len(asrkf_comps)], "D-",
                    color=COLORS["asrkf_moderate"], linewidth=2.5,
                    markersize=8, label="ASR-KF-EGR", zorder=5)
            for c, p in zip(asrkf_comps, asrkf_ppls):
                ax.annotate(f"{p:.1f}", (c, p), textcoords="offset points",
                           xytext=(5, 8), fontsize=7, fontweight="bold")

        ax.set_xlabel("Average Compression (%)")
        ax.set_ylabel("Perplexity")
        ax.set_title(short)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

    fig.suptitle("PPL vs Compression: ASR-KF-EGR vs H2O vs StreamingLLM (WikiText-2)",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(EVAL_DIR, "fig_ppl_vs_compression.png"),
                    dpi=150, bbox_inches="tight")
        fig.savefig(os.path.join(EVAL_DIR, "fig_ppl_vs_compression.pdf"),
                    bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig_ppl_vs_compression")


def plot_compression_scaling(scaling_results, model_short_names, save=True):
    n_models = len(scaling_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5), squeeze=False)

    for col, (model_name, tau_data) in enumerate(scaling_results.items()):
        ax = axes[0, col]
        short = model_short_names[model_name]

        for tau_label, results in tau_data.items():
            lengths = [r["target_len"] for r in results]
            comps = [r["compression"] * 100 for r in results]
            color = (COLORS["asrkf_light"] if "Light" in tau_label
                     else COLORS["asrkf_moderate"] if "Moderate" in tau_label
                     else COLORS["asrkf_aggressive"])
            ax.plot(lengths, comps, "o-", label=f"tau={tau_label}",
                    linewidth=2, markersize=8, color=color)

        ax.set_xlabel("Generated Token Count")
        ax.set_ylabel("Compression (%)")
        ax.set_title(short)
        ax.legend()
        ax.set_xticks(SCALING_LENGTHS)
        ax.set_xticklabels([f"{l // 1000}K" for l in SCALING_LENGTHS])
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.set_ylim(-5, 100)

    fig.suptitle("Compression Ratio at Different Generation Lengths", fontsize=14, y=1.02)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(EVAL_DIR, "fig_compression_scaling.png"))
        fig.savefig(os.path.join(EVAL_DIR, "fig_compression_scaling.pdf"))
    plt.close(fig)
    print("  Saved fig_compression_scaling")


def plot_full_eval_summary(full_results, model_short_names, save=True):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = list(full_results.keys())
    short_names = [model_short_names[m] for m in models]

    ax = axes[0]
    methods = ["Baseline", "ASR-KF Light", "ASR-KF Moderate", "ASR-KF Aggressive"]
    x = np.arange(len(models))
    width = 0.2
    for i, method in enumerate(methods):
        toks = []
        for m in models:
            if method == "Baseline":
                toks.append(full_results[m].get("baseline_tok_s", 0))
            else:
                label = method.replace("ASR-KF ", "")
                run = full_results[m].get("asrkf_runs", {}).get(label, {})
                toks.append(run.get("tok_per_sec", 0))
        color_key = ("baseline" if method == "Baseline"
                     else "asrkf_light" if "Light" in method
                     else "asrkf_moderate" if "Moderate" in method
                     else "asrkf_aggressive")
        ax.bar(x + i * width - 1.5 * width, toks, width, label=method,
               color=COLORS[color_key], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylabel("Tokens/s")
    ax.set_title("(a) Decoding Throughput")
    ax.legend(fontsize=7)

    ax = axes[1]
    for model_name in models:
        short = model_short_names[model_name]
        scaling = full_results[model_name].get("scaling", {})
        for label, ls in [("Light", "--"), ("Moderate", "-"), ("Aggressive", ":")]:
            if label in scaling:
                lengths = [r["target_len"] for r in scaling[label]]
                comps = [r["compression"] * 100 for r in scaling[label]]
                color_key = f"asrkf_{label.lower()}"
                ax.plot(lengths, comps, f"o{ls}", label=f"{label}",
                        color=COLORS[color_key], linewidth=2, markersize=6)
    ax.set_xlabel("Generated Tokens")
    ax.set_ylabel("Compression (%)")
    ax.set_title("(b) Compression Stability at Scale")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.grid(True, alpha=0.3)

    fig.suptitle("ASR-KF-EGR Evaluation Summary",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(EVAL_DIR, "fig_full_eval_summary.png"),
                    dpi=150, bbox_inches="tight")
        fig.savefig(os.path.join(EVAL_DIR, "fig_full_eval_summary.pdf"),
                    bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig_full_eval_summary")


def _save_checkpoint(results, model_name):
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_clean(v) for v in obj]
        elif isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return obj.tolist()
        elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return str(obj)
        return obj
    short = model_name.split("/")[-1]
    path = os.path.join(EVAL_DIR, f"checkpoint_{short}.json")
    with open(path, "w") as f:
        json.dump(_clean(results), f, indent=2, default=str)
    print(f"    >> Checkpoint saved: {path}")


def evaluate_model(model_name, model, tokenizer, model_info, wikitext_tokens,
                   skip_to=1):
    short = model_name.split("/")[-1]
    print(f"\n{'='*70}")
    print(f"  EVALUATING: {model_name}")
    print(f"{'='*70}")

    checkpoint_path = os.path.join(EVAL_DIR, f"checkpoint_{short}.json")
    if skip_to > 1 and os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            results = json.load(f)
        print(f"  Loaded checkpoint (skipping to step {skip_to})")
    else:
        results = {"model": model_name, "model_info": model_info}

    tau_labels = list(CAL_TARGETS.keys())

    if skip_to <= 1:
        print("\n  [1/4] Calibrating tau on WikiText-2 validation set...")
        cal = calibrate_tau(model, tokenizer, model_info)
        results["calibration"] = {k: v for k, v in cal.items() if k != "sweep"}
        _save_checkpoint(results, model_name)
    else:
        print("  [1/4] Calibration — loaded from checkpoint")

    cal = {}
    for label in tau_labels:
        cal[label] = results["calibration"].get(label, {})
    cal["baseline_ppl"] = results["calibration"].get("baseline_ppl", 0)

    if skip_to <= 2:
        print(f"\n  [2/4] Full eval: baseline + ASR-KF-EGR at {'/'.join(tau_labels)}...")
        eval_prompt = (
            "Write a comprehensive tutorial on building a web application from scratch. "
            "Cover setting up Node.js, creating REST APIs with Express, database design "
            "with PostgreSQL, frontend with React, and JWT authentication. "
            "Provide code examples for each section."
        )
        print("    Running baseline...")
        bl = generate_baseline(model, tokenizer, eval_prompt, max_new_tokens=500)
        results["baseline_tok_s"] = bl["tok_per_sec"]
        results["baseline_result"] = {k: v for k, v in bl.items() if k != "text"}
        print(f"      {bl['n_generated']} tokens, {bl['tok_per_sec']:.1f} tok/s")

        asrkf_runs = {}
        for tau_label in tau_labels:
            tau_val = cal[tau_label]["tau"]
            print(f"    Running ASR-KF-EGR (tau={tau_label}={tau_val:.1f})...")
            r = generate_asrkf(model, tokenizer, eval_prompt, max_new_tokens=500,
                               tau=tau_val, model_info=model_info)
            asrkf_runs[tau_label] = {k: v for k, v in r.items() if k != "text"}
            asrkf_runs[tau_label]["text_preview"] = r["text"][:200]
            print(f"      {r['n_generated']} tokens, {r['compression']:.1%} compression, "
                  f"{r['tok_per_sec']:.1f} tok/s")
            if tau_label == "Moderate":
                results["asrkf_moderate_tok_s"] = r["tok_per_sec"]
            torch.cuda.empty_cache()
        results["asrkf_runs"] = asrkf_runs
        _save_checkpoint(results, model_name)
    else:
        print("  [2/4] Throughput — loaded from checkpoint")

    if skip_to <= 3:
        print(f"\n  [3/4] Perplexity on WikiText-2 test set ({PPL_EVAL_LEN} tokens)...")
        ppl_results = {}

        print("    Computing baseline perplexity...")
        ppl_bl = compute_perplexity_baseline(model, tokenizer, wikitext_tokens)
        ppl_results["Baseline"] = ppl_bl
        print(f"      Baseline PPL: {ppl_bl:.2f}")

        asrkf_comp_data = {}
        for tau_label in tau_labels:
            tau_val = cal[tau_label]["tau"]
            print(f"    Computing ASR-KF-EGR ({tau_label}, tau={tau_val:.1f}) perplexity...")
            ppl, comp = compute_perplexity_asrkf(
                model, tokenizer, wikitext_tokens, tau=tau_val, model_info=model_info)
            key = f"ASR-KF {tau_label}"
            ppl_results[key] = ppl
            asrkf_comp_data[key] = comp
            print(f"      PPL: {ppl:.2f} (avg compression: {comp:.1%})")
            torch.cuda.empty_cache()
        ppl_results["ASR-KF_comp"] = asrkf_comp_data

        h2o_curve = []
        sllm_curve = []
        for budget in BASELINE_BUDGETS:
            recent_w = max(32, int(budget * H2O_RECENT_RATIO))
            print(f"    Computing H2O perplexity (budget={budget}, recent={recent_w})...")
            ppl_h2o, comp_h2o = compute_perplexity_h2o(
                model, tokenizer, wikitext_tokens,
                budget=budget, recent_window=recent_w, model_info=model_info,
            )
            h2o_curve.append({"budget": budget, "ppl": ppl_h2o, "compression": comp_h2o})
            print(f"      H2O PPL: {ppl_h2o:.2f} (avg compression: {comp_h2o:.1%})")
            torch.cuda.empty_cache()

            sllm_window = budget - STREAMING_N_SINK
            print(f"    Computing StreamingLLM perplexity (sink={STREAMING_N_SINK}, window={sllm_window})...")
            ppl_sllm, comp_sllm = compute_perplexity_streamingllm(
                model, tokenizer, wikitext_tokens,
                n_sink=STREAMING_N_SINK, window_size=sllm_window,
                model_info=model_info,
            )
            sllm_curve.append({"budget": budget, "ppl": ppl_sllm, "compression": comp_sllm})
            print(f"      StreamingLLM PPL: {ppl_sllm:.2f} (avg compression: {comp_sllm:.1%})")
            torch.cuda.empty_cache()

            ppl_results["H2O_curve"] = h2o_curve
            ppl_results["StreamingLLM_curve"] = sllm_curve
            results["perplexity"] = ppl_results
            _save_checkpoint(results, model_name)

        results["perplexity"] = ppl_results
        _save_checkpoint(results, model_name)
    else:
        print("  [3/4] Perplexity — loaded from checkpoint")

    if skip_to <= 4:
        print("\n  [4/4] Compression scaling at 1K, 2K, 4K tokens...")
        scaling = run_compression_scaling(model, tokenizer, model_info, cal, tau_labels)
        results["scaling"] = scaling
        _save_checkpoint(results, model_name)
    else:
        print("  [6/6] Scaling — loaded from checkpoint")

    return results


def main():
    torch.manual_seed(SEED)
    print("=" * 70)
    print("  ASR-KF-EGR: Comprehensive Evaluation Suite")
    print("=" * 70)

    print(f"\n  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"  Output directory: {EVAL_DIR}")

    print("\n  Loading WikiText-2 test set...")
    wikitext_text = load_wikitext2()

    all_results = {}
    model_short_names = {}

    for model_name in MODEL_CANDIDATES:
        try:
            model, tokenizer, model_info = load_model(model_name)
            short = model_name.split("/")[-1]
            model_short_names[model_name] = short

            wt_tokens = tokenizer.encode(wikitext_text, return_tensors="pt",
                                          truncation=True,
                                          max_length=PPL_PREFILL_LEN + PPL_EVAL_LEN + 256)
            if isinstance(wt_tokens, torch.Tensor):
                wt_tokens = wt_tokens.squeeze(0)
            else:
                wt_tokens = wt_tokens[0]

            results = evaluate_model(
                model_name, model, tokenizer, model_info, wt_tokens,
                skip_to=SKIP_TO,
            )
            all_results[model_name] = results

            cleanup_model(model)
            del tokenizer
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"\n  FAILED to evaluate {model_name}: {e}")
            import traceback
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            continue

    if not all_results:
        print("\n  ERROR: No models could be evaluated!")
        return

    print(f"\n{'='*70}")
    print("  GENERATING PLOTS")
    print(f"{'='*70}")

    ppl_data = {m: all_results[m]["perplexity"] for m in all_results if "perplexity" in all_results[m]}
    if ppl_data:
        plot_perplexity(ppl_data, model_short_names)

    scaling_data = {m: all_results[m]["scaling"] for m in all_results if "scaling" in all_results[m]}
    if scaling_data:
        plot_compression_scaling(scaling_data, model_short_names)

    plot_full_eval_summary(all_results, model_short_names)

    print("\n  Saving raw results...")

    def clean_for_json(obj):
        if isinstance(obj, dict):
            return {k: clean_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_for_json(v) for v in obj]
        elif isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return obj.tolist()
        elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return str(obj)
        return obj

    json_results = clean_for_json(all_results)
    with open(os.path.join(EVAL_DIR, "full_eval_results.json"), "w") as f:
        json.dump(json_results, f, indent=2, default=str)
    print("  Saved full_eval_results.json")

    print(f"\n{'='*70}")
    print("  EVALUATION SUMMARY")
    print(f"{'='*70}")

    for model_name, res in all_results.items():
        short = model_short_names[model_name]
        print(f"\n  Model: {short}")
        print(f"  {'─'*50}")

        cal = res.get("calibration", {})
        for label in ["Light", "Moderate", "Aggressive"]:
            c = cal.get(label, {})
            print(f"  tau_{label}: {c.get('tau', 0):.0f} (target comp: {c.get('comp', 0)*100:.1f}%)")

        print(f"\n  Compression & Throughput:")
        print(f"    {'Method':<25} {'Compression':>12} {'tok/s':>8}")
        print(f"    {'─'*47}")
        print(f"    {'Baseline':<25} {'0.0%':>12} {res.get('baseline_tok_s', 0):>8.1f}")
        for tau_label in ["Light", "Moderate", "Aggressive"]:
            run = res.get("asrkf_runs", {}).get(tau_label, {})
            print(f"    {f'ASR-KF {tau_label}':<25} "
                  f"{run.get('compression', 0)*100:>11.1f}% "
                  f"{run.get('tok_per_sec', 0):>8.1f}")

        print(f"\n  WikiText-2 Perplexity (PPL vs Compression):")
        ppl = res.get("perplexity", {})
        asrkf_comps = ppl.get("ASR-KF_comp", {})
        print(f"    {'Method':<25} {'PPL':>8} {'Compression':>12}")
        print(f"    {'─'*47}")
        bl_ppl = ppl.get("Baseline", 0)
        print(f"    {'Baseline':<25} {bl_ppl:>8.2f} {'0.0%':>12}")
        for key in ppl:
            if key.startswith("ASR-KF") and key != "ASR-KF_comp" and isinstance(ppl[key], (int, float)):
                comp = asrkf_comps.get(key, 0)
                print(f"    {key:<25} {ppl[key]:>8.2f} {comp*100:>11.1f}%")
        for label, curve_key in [("H2O", "H2O_curve"), ("StreamingLLM", "StreamingLLM_curve")]:
            curve = ppl.get(curve_key, [])
            for pt in curve:
                name = f"{label} (B={pt['budget']})"
                print(f"    {name:<25} {pt['ppl']:>8.2f} {pt['compression']*100:>11.1f}%")

        print(f"\n  Compression Scaling (Moderate):")
        scaling = res.get("scaling", {}).get("Moderate", [])
        for s in scaling:
            print(f"    {s['target_len']:>5} tokens: {s['compression']*100:.1f}% compression, "
                  f"{s.get('tok_per_sec', 0):.1f} tok/s")

    print(f"\n  All results saved to: {EVAL_DIR}/")
    print(f"  Files: fig_*.png/pdf, full_eval_results.json")
    print(f"{'='*70}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None,
                        help="Run only this model (e.g. 'Qwen/Qwen2.5-7B-Instruct')")
    parser.add_argument("--skip-to", type=int, default=1,
                        help="Skip to step N (1=calibration, 2=throughput, 3=PPL, 4=scaling)")
    args = parser.parse_args()
    if args.model:
        MODEL_CANDIDATES = [args.model]
    SKIP_TO = args.skip_to
    main()
