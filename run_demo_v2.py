#!/usr/bin/env python3

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import time, gc, warnings
warnings.filterwarnings("ignore")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from asrkf_cuda._C import ASRKFCacheEngine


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
    p50 = torch.quantile(st, 0.50).item()
    p75 = torch.quantile(st, 0.75).item()
    p90 = torch.quantile(st, 0.90).item()

    print(f"  Score cal: min={st.min():.4f} P50={p50:.4f} P75={p75:.4f} "
          f"P90={p90:.4f} max={st.max():.4f}")
    return {"p50": p50, "p75": p75, "p90": p90, "mean": st.mean().item()}


@torch.no_grad()
def run_with_cache(model, tokenizer, prompt, n_layers, n_heads, d_k,
                   max_new_tokens=500, tau=0.5, k_softness=2.0, sliding_window=32):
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
    stats_log = []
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

        if step % 50 == 0 or step == max_new_tokens - 1:
            stats_log.append((step, engine.n_active, engine.n_frozen,
                              engine.seq_len, engine.compression_ratio))

    elapsed = time.time() - t0
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return {
        "text": text, "n_gen": len(gen_ids), "time_s": elapsed,
        "tok_s": len(gen_ids) / elapsed if elapsed > 0 else 0,
        "total": engine.seq_len, "active": engine.n_active,
        "frozen": engine.n_frozen, "comp": engine.compression_ratio,
        "timeline": stats_log, "tau": tau,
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


def test_model(model_name, prompts, max_tokens=500):
    print(f"\n{'='*70}")
    print(f"  MODEL: {model_name}")
    print(f"{'='*70}")

    print("Loading...")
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
    print(f"  GPU: {torch.cuda.memory_allocated()/1024**2:.0f} MB")

    cal = calibrate(model, tok)

    all_results = []

    for pi, prompt in enumerate(prompts):
        print(f"\n--- Prompt {pi+1}: {prompt[:60]}... ---")

        bl = run_baseline(model, tok, prompt, max_tokens)
        print(f"  Baseline: {bl['n_gen']} tokens, {bl['tok_s']:.1f} tok/s")
        print(f"    Text: {bl['text'][:150]}...")

        for tau_label, tau in [("P75", cal["p75"]), ("P90", cal["p90"])]:
            r = run_with_cache(model, tok, prompt, n_layers, n_heads, d_k,
                               max_new_tokens=max_tokens, tau=tau,
                               k_softness=2.0, sliding_window=32)

            base_mb = r["total"] * kv_bytes / 1024**2
            comp_mb = r["active"] * kv_bytes / 1024**2

            print(f"\n  ASR-KF-EGR (tau={tau_label}={tau:.4f}):")
            print(f"    {r['n_gen']} tokens, {r['tok_s']:.1f} tok/s")
            print(f"    Tokens: {r['total']} total -> {r['active']} active, "
                  f"{r['frozen']} frozen")
            print(f"    Compression: {r['comp']:.1%}")
            print(f"    KV Memory: {base_mb:.2f}MB -> {comp_mb:.2f}MB "
                  f"(saved {base_mb-comp_mb:.2f}MB)")
            print(f"    Text: {r['text'][:150]}...")

            if r["timeline"]:
                print(f"    Timeline:")
                for step, act, frz, seq, c in r["timeline"]:
                    print(f"      Step {step:4d}: {act:4d} active, "
                          f"{frz:4d} frozen, {c:.1%} compression")

            all_results.append({
                "model": model_name, "prompt_id": pi,
                "tau_label": tau_label, "tau": tau,
                **r, "baseline_tok_s": bl["tok_s"],
                "kv_base_mb": base_mb, "kv_comp_mb": comp_mb,
            })

        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return all_results


def main():
    torch.manual_seed(42)

    prompts = [
        ("Write a comprehensive tutorial on building a web application from scratch. "
         "Cover setting up Node.js, creating REST APIs with Express, database design "
         "with PostgreSQL, frontend with React, and JWT authentication. "
         "Provide code examples for each section."),

        ("Implement a complete binary search tree in Python with insert, delete, search, "
         "and in-order traversal. Include type hints, docstrings, and test cases. "
         "Then implement an AVL tree that extends it with self-balancing rotations."),

        ("Compare and contrast the following database systems for a high-traffic "
         "e-commerce application: PostgreSQL, MongoDB, CassandraDB, and Redis. "
         "For each, analyze: consistency model, scalability, query patterns, "
         "operational complexity, and cost. Provide a final recommendation with "
         "justification and architecture diagram description."),
    ]

    results_tiny = test_model("TinyLlama/TinyLlama-1.1B-Chat-v1.0", prompts, max_tokens=500)

    results_qwen = test_model("Qwen/Qwen2.5-3B-Instruct", prompts, max_tokens=500)

    all_results = results_tiny + results_qwen
    print(f"\n\n{'='*90}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*90}")
    print(f"{'Model':<30} {'Prompt':>3} {'Tau':>6} {'Total':>5} {'Active':>6} "
          f"{'Frozen':>6} {'Comp%':>6} {'KV Save':>8} {'tok/s':>6}")
    print(f"{'-'*90}")
    for r in all_results:
        mname = r["model"].split("/")[-1][:29]
        print(f"{mname:<30} {r['prompt_id']+1:>3} {r['tau_label']:>6} "
              f"{r['total']:>5} {r['active']:>6} {r['frozen']:>6} "
              f"{r['comp']:>5.1%} {r['kv_base_mb']-r['kv_comp_mb']:>7.2f}MB "
              f"{r['tok_s']:>5.1f}")

    print(f"\nDone!")


if __name__ == "__main__":
    main()
