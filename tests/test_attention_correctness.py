"""The PagedAttention kernel must equal dense attention over gathered KV."""
import numpy as np

from pagedattn.attention import dense_attention, gather_kv, paged_attention, write_kv_to_cache


def _alloc_cache(num_blocks, block_size, num_kv_heads, head_dim):
    shape = (num_blocks, block_size, num_kv_heads, head_dim)
    return np.zeros(shape, np.float32), np.zeros(shape, np.float32)


def test_paged_equals_dense_prefill():
    rng = np.random.default_rng(0)
    block_size, num_heads, num_kv_heads, head_dim = 4, 6, 2, 8
    T = 23  # not a multiple of block_size -> exercises a partial last block
    scale = 1.0 / np.sqrt(head_dim)
    nqpkv = num_heads // num_kv_heads

    q = rng.standard_normal((T, num_heads, head_dim)).astype(np.float32)
    k = rng.standard_normal((T, num_kv_heads, head_dim)).astype(np.float32)
    v = rng.standard_normal((T, num_kv_heads, head_dim)).astype(np.float32)

    # A deliberately shuffled, non-contiguous block table.
    num_blocks_needed = (T + block_size - 1) // block_size
    key_cache, value_cache = _alloc_cache(32, block_size, num_kv_heads, head_dim)
    block_table = [7, 3, 19, 0, 28, 11][:num_blocks_needed]
    slot_mapping = [(block_table[p // block_size], p % block_size) for p in range(T)]
    write_kv_to_cache(key_cache, value_cache, slot_mapping, k, v)

    # Sanity: gather returns exactly what we wrote.
    gk, gv = gather_kv(key_cache, value_cache, block_table, T)
    np.testing.assert_array_equal(gk, k)
    np.testing.assert_array_equal(gv, v)

    paged = paged_attention(q, key_cache, value_cache, block_table, T, scale, nqpkv)
    dense = dense_attention(q, k, v, scale, nqpkv)
    np.testing.assert_allclose(paged, dense, rtol=1e-5, atol=1e-6)


def test_paged_equals_dense_decode_step():
    rng = np.random.default_rng(1)
    block_size, num_heads, head_dim = 8, 4, 16
    scale = 1.0 / np.sqrt(head_dim)
    T = 30

    q_all = rng.standard_normal((T, num_heads, head_dim)).astype(np.float32)
    k = rng.standard_normal((T, num_heads, head_dim)).astype(np.float32)
    v = rng.standard_normal((T, num_heads, head_dim)).astype(np.float32)

    key_cache, value_cache = _alloc_cache(16, block_size, num_heads, head_dim)
    block_table = [5, 2, 9, 14]
    slot_mapping = [(block_table[p // block_size], p % block_size) for p in range(T)]
    write_kv_to_cache(key_cache, value_cache, slot_mapping, k, v)

    # Decode: only the final query token, attending to the whole context.
    paged = paged_attention(q_all[-1:], key_cache, value_cache, block_table, T, scale)
    dense = dense_attention(q_all, k, v, scale)[-1:]
    np.testing.assert_allclose(paged, dense, rtol=1e-5, atol=1e-6)
