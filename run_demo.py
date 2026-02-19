#!/usr/bin/env python3

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import time
import gc
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from asrkf_cuda._C import ASRKFCacheEngine


def gpu_mem_mb():
    return torch.cuda.memory_allocated() / 1024**2


def get_layer_kv(past_kv):
    return [(layer[0], layer[1]) for layer in past_kv]


def calibrate_scores(model, tokenizer, device="cuda"):
    print("\n--- Score Calibration ---")

    sample = (
        "The transformer architecture was introduced in 2017. It relies on "
        "self-attention mechanisms to process sequences in parallel. Each layer "
        "computes query, key, and value projections, then performs scaled dot-product "
        "attention. The key innovation is that attention allows each token to attend "
        "to all other tokens in the sequence, enabling long-range dependencies. "
        "Modern large language models like GPT and LLaMA stack dozens of these layers "
        "with billions of parameters, achieving remarkable performance on a wide "
        "variety of natural language tasks."
    )

    inputs = tokenizer(sample, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)

    past = outputs.past_key_values
    layers_kv = get_layer_kv(past)
    n_layers = len(layers_kv)
    seq_len = layers_kv[0][0].shape[2]
    n_heads = layers_kv[0][0].shape[1]
    d_k = layers_kv[0][0].shape[3]

    print(f"  Sample: {seq_len} tokens, {n_layers} layers, {n_heads} KV heads, d_k={d_k}")

    Q = layers_kv[-1][0][0, :, -1, :].float()

    scores = []
    for pos in range(seq_len - 1):
        K_j = layers_kv[0][0][0, :, pos, :].float()
        dot = torch.sum(Q * K_j).item()
        score = abs(dot) / (d_k ** 0.5) / n_heads
        scores.append(score)

    scores_t = torch.tensor(scores)
    percentiles = [10, 25, 50, 75, 90, 95, 99]
    pvals = [torch.quantile(scores_t, p / 100).item() for p in percentiles]

    print(f"  Score distribution (n={len(scores)}):")
    print(f"    min={scores_t.min().item():.4f}, max={scores_t.max().item():.4f}, "
          f"mean={scores_t.mean().item():.4f}, std={scores_t.std().item():.4f}")
    for p, v in zip(percentiles, pvals):
        print(f"    P{p:2d} = {v:.4f}")

    return {
        "p25": pvals[1],
        "p50": pvals[2],
        "p75": pvals[3],
        "mean": scores_t.mean().item(),
        "scores": scores,
    }


class ASRKFDemo:
    def __init__(self, model_name, device="cuda"):
        self.device = device
        self.model_name = model_name

        print(f"\n{'='*70}")
        print(f"  ASR-KF-EGR CUDA Demo: {model_name}")
        print(f"{'='*70}")

        print(f"Loading model...")
        mem_before = gpu_mem_mb()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, device_map=device,
            attn_implementation="eager",
        )
        self.model.eval()
        mem_after = gpu_mem_mb()

        mc = self.model.config
        self.n_layers = mc.num_hidden_layers
        self.n_heads = getattr(mc, "num_key_value_heads", mc.num_attention_heads)
        self.d_k = mc.hidden_size // mc.num_attention_heads

        print(f"  {self.n_layers}L / {mc.num_attention_heads}H (KV: {self.n_heads}) / d_k={self.d_k}")
        print(f"  Model memory: {mem_after - mem_before:.0f} MB")

    @torch.no_grad()
    def generate_with_cache(self, prompt, max_new_tokens=500, tau=0.5,
                            k_softness=2.0, sliding_window=32):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        prompt_len = input_ids.shape[1]
        total_len = prompt_len + max_new_tokens + 64

        engine = ASRKFCacheEngine(
            max_seq_len=total_len,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_k=self.d_k,
            tau=tau,
            k_softness=k_softness,
            sliding_window=sliding_window,
            d_v=self.d_k,
        )

        t0 = time.time()
        outputs = self.model(input_ids, use_cache=True)
        past = outputs.past_key_values
        torch.cuda.synchronize()
        prefill_time = time.time() - t0

        layers_kv = get_layer_kv(past)
        for pos in range(prompt_len):
            K_layers = torch.stack([
                layers_kv[l][0][0, :, pos, :] for l in range(self.n_layers)
            ], dim=0).half().contiguous()
            V_layers = torch.stack([
                layers_kv[l][1][0, :, pos, :] for l in range(self.n_layers)
            ], dim=0).half().contiguous()
            Q_i = layers_kv[-1][0][0, :, pos, :].half().contiguous()

            engine.step(Q_i, K_layers, V_layers)

        torch.cuda.synchronize()

        logits = outputs.logits[:, -1, :]
        generated_ids = []
        step_stats = []
        t0 = time.time()

        for step in range(max_new_tokens):
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated_ids.append(next_token.item())

            if next_token.item() == self.tokenizer.eos_token_id:
                break

            outputs = self.model(next_token, use_cache=True, past_key_values=past)
            past = outputs.past_key_values
            logits = outputs.logits[:, -1, :]

            layers_kv = get_layer_kv(past)
            K_layers = torch.stack([
                layers_kv[l][0][0, :, -1, :] for l in range(self.n_layers)
            ], dim=0).half().contiguous()
            V_layers = torch.stack([
                layers_kv[l][1][0, :, -1, :] for l in range(self.n_layers)
            ], dim=0).half().contiguous()
            Q_i = layers_kv[-1][0][0, :, -1, :].half().contiguous()

            torch.cuda.synchronize()
            stats = engine.step(Q_i, K_layers, V_layers, logits[0].float().contiguous())
            torch.cuda.synchronize()

            step_stats.append({
                "n_active": engine.n_active,
                "n_frozen": engine.n_frozen,
                "seq_len": engine.seq_len,
                "compression": engine.compression_ratio,
            })

        torch.cuda.synchronize()
        decode_time = time.time() - t0

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        n_gen = len(generated_ids)

        final_active = engine.n_active
        final_frozen = engine.n_frozen
        final_seq = engine.seq_len
        final_comp = engine.compression_ratio

        return {
            "text": generated_text,
            "prompt_len": prompt_len,
            "n_generated": n_gen,
            "prefill_ms": prefill_time * 1000,
            "decode_ms": decode_time * 1000,
            "tok_per_sec": n_gen / decode_time if decode_time > 0 else 0,
            "total_tokens": final_seq,
            "active": final_active,
            "frozen": final_frozen,
            "compression": final_comp,
            "step_stats": step_stats,
            "tau": tau,
            "k_softness": k_softness,
            "sliding_window": sliding_window,
        }

    @torch.no_grad()
    def generate_baseline(self, prompt, max_new_tokens=500):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        t0 = time.time()
        output = self.model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
        )
        torch.cuda.synchronize()
        gen_time = time.time() - t0
        n_gen = output.shape[1] - inputs["input_ids"].shape[1]
        text = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
        return {
            "text": text,
            "n_generated": n_gen,
            "time_ms": gen_time * 1000,
            "tok_per_sec": n_gen / gen_time if gen_time > 0 else 0,
        }


def print_result(result, label=""):
    kv_bytes_per_token = 2
    print(f"\n  [{label}] tau={result['tau']}, k_soft={result['k_softness']}, "
          f"window={result['sliding_window']}")
    print(f"  Tokens: {result['total_tokens']} total, "
          f"{result['active']} active, {result['frozen']} frozen")
    print(f"  Compression: {result['compression']:.1%}")
    print(f"  Generated {result['n_generated']} tokens in {result['decode_ms']:.0f}ms "
          f"({result['tok_per_sec']:.1f} tok/s)")
    print(f"  Text: {result['text'][:200]}{'...' if len(result['text']) > 200 else ''}")

    stats = result["step_stats"]
    if stats:
        interval = max(1, len(stats) // 10)
        print(f"  Compression timeline:")
        for i, s in enumerate(stats):
            if i % interval == 0 or i == len(stats) - 1:
                print(f"    Step {i:4d}: active={s['n_active']:4d}, "
                      f"frozen={s['n_frozen']:4d}, comp={s['compression']:.1%}")


def run_demo():
    torch.manual_seed(42)

    demo = ASRKFDemo("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

    cal = calibrate_scores(demo.model, demo.tokenizer)

    long_prompt = (
        "Write a comprehensive tutorial on building a web application from scratch. "
        "Cover the following topics in detail: 1) Setting up the development environment "
        "with Node.js and npm. 2) Creating a REST API with Express.js including routing, "
        "middleware, and error handling. 3) Database design with PostgreSQL including "
        "schema design, migrations, and query optimization. 4) Frontend development with "
        "React including component architecture, state management, and hooks. "
        "5) Authentication and authorization with JWT tokens. 6) Deployment to cloud "
        "platforms. Provide code examples for each section."
    )

    print(f"\n{'='*70}")
    print(f"  Long Generation Test (500 tokens)")
    print(f"{'='*70}")

    print("\n--- Baseline (no compression) ---")
    baseline = demo.generate_baseline(long_prompt, max_new_tokens=500)
    print(f"  Generated {baseline['n_generated']} tokens in {baseline['time_ms']:.0f}ms "
          f"({baseline['tok_per_sec']:.1f} tok/s)")
    print(f"  Text: {baseline['text'][:200]}...")

    tau_configs = [
        ("Aggressive (P75)", cal["p75"], 1.5, 16),
        ("Moderate (P50)",   cal["p50"], 2.0, 32),
        ("Conservative (P25)", cal["p25"], 3.0, 64),
    ]

    results = []
    for label, tau, k_soft, window in tau_configs:
        result = demo.generate_with_cache(
            long_prompt, max_new_tokens=500,
            tau=tau, k_softness=k_soft, sliding_window=window,
        )
        print_result(result, label)
        results.append((label, result))
        torch.cuda.empty_cache()

    code_prompt = (
        "Implement a complete red-black tree in Python with the following operations: "
        "insert, delete, search, in-order traversal, and rebalancing. Include detailed "
        "docstrings and type hints. Show test cases at the end."
    )

    print(f"\n{'='*70}")
    print(f"  Code Generation Test (500 tokens)")
    print(f"{'='*70}")

    baseline2 = demo.generate_baseline(code_prompt, max_new_tokens=500)
    print(f"\n--- Baseline ---")
    print(f"  Generated {baseline2['n_generated']} tokens in {baseline2['time_ms']:.0f}ms")
    print(f"  Text: {baseline2['text'][:200]}...")

    best_tau = cal["p50"]
    result2 = demo.generate_with_cache(
        code_prompt, max_new_tokens=500,
        tau=best_tau, k_softness=2.0, sliding_window=32,
    )
    print_result(result2, f"ASR-KF-EGR (tau={best_tau:.4f})")

    kv_bytes_per_token = 2 * demo.n_layers * demo.n_heads * demo.d_k * 2

    print(f"\n{'='*70}")
    print(f"  KV MEMORY ANALYSIS")
    print(f"{'='*70}")
    print(f"  Model: {demo.model_name}")
    print(f"  KV bytes per token: {kv_bytes_per_token:,} bytes "
          f"({kv_bytes_per_token/1024:.1f} KB)")

    for label, r in results:
        base_mb = r["total_tokens"] * kv_bytes_per_token / 1024**2
        comp_mb = r["active"] * kv_bytes_per_token / 1024**2
        saved_mb = base_mb - comp_mb
        print(f"\n  {label}:")
        print(f"    Seq length:    {r['total_tokens']} tokens")
        print(f"    Baseline KV:   {base_mb:.2f} MB")
        print(f"    Compressed KV: {comp_mb:.2f} MB")
        print(f"    Saved:         {saved_mb:.2f} MB ({r['compression']:.1%})")

    print(f"\n  --- Projected savings at scale ---")
    for seq_len in [2048, 4096, 8192, 16384, 32768]:
        base_mb = seq_len * kv_bytes_per_token / 1024**2
        if results:
            comp_ratio = results[1][1]["compression"]
            comp_mb = base_mb * (1 - comp_ratio)
            print(f"    {seq_len:>6} tokens: {base_mb:>7.1f}MB -> {comp_mb:>7.1f}MB "
                  f"(save {base_mb - comp_mb:.1f}MB, {comp_ratio:.1%} compression)")

    del demo
    gc.collect()
    torch.cuda.empty_cache()

    free_gb = (torch.cuda.get_device_properties(0).total_memory -
               torch.cuda.memory_allocated()) / 1024**3
    print(f"\n\nFree GPU memory: {free_gb:.1f} GB")

    if free_gb > 8:
        print(f"\nLoading Qwen2.5-3B-Instruct for larger model test...")
        try:
            demo2 = ASRKFDemo("Qwen/Qwen2.5-3B-Instruct")
            cal2 = calibrate_scores(demo2.model, demo2.tokenizer)

            print(f"\n{'='*70}")
            print(f"  Qwen2.5-3B: Long Generation (500 tokens)")
            print(f"{'='*70}")

            baseline3 = demo2.generate_baseline(long_prompt, max_new_tokens=500)
            print(f"\n--- Baseline ---")
            print(f"  Generated {baseline3['n_generated']} tokens "
                  f"({baseline3['tok_per_sec']:.1f} tok/s)")
            print(f"  Text: {baseline3['text'][:200]}...")

            r3 = demo2.generate_with_cache(
                long_prompt, max_new_tokens=500,
                tau=cal2["p50"], k_softness=2.0, sliding_window=32,
            )
            print_result(r3, f"ASR-KF-EGR (tau={cal2['p50']:.4f})")

            kv_bpt = 2 * demo2.n_layers * demo2.n_heads * demo2.d_k * 2
            base_mb = r3["total_tokens"] * kv_bpt / 1024**2
            comp_mb = r3["active"] * kv_bpt / 1024**2
            print(f"\n  Qwen2.5-3B KV Memory: {base_mb:.2f}MB -> {comp_mb:.2f}MB "
                  f"(saved {base_mb - comp_mb:.2f}MB, {r3['compression']:.1%})")

            del demo2
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Qwen2.5-3B failed: {e}")

    print(f"\n{'='*70}")
    print(f"  Demo complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    run_demo()
