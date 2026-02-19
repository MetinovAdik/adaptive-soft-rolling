#!/usr/bin/env python3

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import warnings
warnings.filterwarnings("ignore")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from asrkf_cuda.python.hf_integration import ASRKFHFCache


def test_basic_generate(model, tokenizer, cache, prompt, max_tokens=50):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    cache.reset()

    output = model.generate(
        **inputs,
        past_key_values=cache,
        max_new_tokens=max_tokens,
        do_sample=False,
        use_cache=True,
    )
    text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True)
    return text


def main():
    torch.manual_seed(42)

    print("Loading Qwen2.5-3B-Instruct...")
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()

    mc = model.config
    n_layers = mc.num_hidden_layers
    n_kv_heads = getattr(mc, "num_key_value_heads", mc.num_attention_heads)
    d_k = mc.hidden_size // mc.num_attention_heads
    print(f"  {n_layers}L / {n_kv_heads} KV heads / d_k={d_k}")

    print("\n=== Test 1: Basic generation with ASRKFHFCache ===")
    cache = ASRKFHFCache.from_model(model, max_seq_len=1024, tau=50.0)

    try:
        text = test_basic_generate(model, tokenizer, cache, "Hello, world!", max_tokens=20)
        print(f"  Output: {text}")
        print(f"  Stats: {cache.get_stats_summary()}")
        print("  PASSED")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()

    print("\n=== Test 2: Long generation (500 tokens) ===")
    cache2 = ASRKFHFCache.from_model(model, max_seq_len=2048, tau=50.0)

    prompt = (
        "Write a comprehensive tutorial on building a web application from scratch "
        "with Node.js and React. Include code examples."
    )

    try:
        text = test_basic_generate(model, tokenizer, cache2, prompt, max_tokens=500)
        print(f"  Output: {text[:200]}...")
        print(f"  Stats: {cache2.get_stats_summary()}")
        print(f"  Compression: {cache2.compression_ratio:.1%}")

        timeline = cache2.get_compression_timeline()
        if timeline:
            print("  Timeline:")
            interval = max(1, len(timeline) // 5)
            for i, s in enumerate(timeline):
                if i % interval == 0 or i == len(timeline) - 1:
                    print(f"    Step {s['step']:4d}: {s['active']:4d} active, "
                          f"{s['frozen']:4d} frozen, {s['compression']:.1%}")
        print("  PASSED")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()

    print("\n=== Test 3: Baseline vs ASR-KF-EGR quality comparison ===")
    short_prompt = "The capital of France is"

    inputs = tokenizer(short_prompt, return_tensors="pt").to("cuda")
    baseline_out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    baseline_text = tokenizer.decode(baseline_out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)

    cache3 = ASRKFHFCache.from_model(model, max_seq_len=256, tau=50.0)
    cache_text = test_basic_generate(model, tokenizer, cache3, short_prompt, max_tokens=30)

    print(f"  Baseline: {baseline_text}")
    print(f"  ASR-KF:   {cache_text}")
    print(f"  Match: {baseline_text.strip() == cache_text.strip()}")
    print(f"  Compression: {cache3.compression_ratio:.1%}")

    print("\nDone!")


if __name__ == "__main__":
    main()
