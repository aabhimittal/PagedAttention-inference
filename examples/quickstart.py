"""Minimal end-to-end usage of the PagedAttention engine.

    python -m examples.quickstart
"""
from pagedattn import EngineConfig, LLMEngine, SamplingParams
from pagedattn.config import CacheConfig, ModelConfig, SchedulerConfig
from pagedattn.tokenizer import ByteTokenizer


def main():
    tok = ByteTokenizer()
    cfg = EngineConfig(
        model=ModelConfig(vocab_size=tok.vocab_size, hidden_size=128, num_layers=4,
                          num_heads=8, num_kv_heads=2, seed=0),
        cache=CacheConfig(block_size=16, num_gpu_blocks=512, num_cpu_blocks=512),
        scheduler=SchedulerConfig(max_num_seqs=64, max_num_batched_tokens=2048),
    )
    engine = LLMEngine(cfg)

    print("NOTE: weights are randomly initialised, so generated text is not")
    print("meaningful. This demo exercises the *serving machinery* (paging,")
    print("batching, sampling); correctness of the cache is proven in tests/.\n")

    prompts = [
        "PagedAttention manages the KV cache like ",
        "Continuous batching improves throughput because ",
        "The block table maps logical to physical ",
    ]
    params = SamplingParams(temperature=0.8, top_k=40, max_tokens=32, seed=0)

    # Submit all requests; the scheduler batches them with continuous batching.
    for i, p in enumerate(prompts):
        engine.add_request(tok.encode(p), params, request_id=f"req-{i}")

    collected = {}
    while engine.has_unfinished():
        for out in engine.step():
            collected[out.request_id] = out

    for i, p in enumerate(prompts):
        out = collected[f"req-{i}"]
        print(f"[{out.request_id}] finish={out.finish_reason} "
              f"prompt_len={len(out.prompt_token_ids)} gen={len(out.output_token_ids)}")
        print("   prompt :", repr(p))
        print("   output :", repr(tok.decode(out.output_token_ids)))


if __name__ == "__main__":
    main()
