"""Paged decode attention in Triton: one query token per sequence, K/V read through a block table.

Grown from the T3b PagedAttention exercise (single head, one fixed seq_len) into what the engine needs:
  * multi-head with GQA: query head h reads KV head h // (H / H_kv)
  * a different context length per sequence (the loop runs over that sequence's blocks only)
  * the engine's cache layout, (num_blocks, block_size, H_kv, D), in fp16/bf16/fp32
  * fp32 accumulation with an online (flash) softmax: running max m, running sum l, rescaled acc

Grid: one program per (sequence, query head). Each program walks the sequence's logical blocks; for
logical block j it looks up the physical block in the block table (the gather, i.e. the C++
BlockManager::slot on the GPU), loads that block's K/V tile, and folds it into the running softmax.

This is the shape of vLLM's paged_attention_v1 without its optimizations: v1 assigns a thread group per
key and a warp per block and keeps partial results in shared memory, and v2 also splits long contexts
across programs and reduces the partitions afterwards.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, block_tables_ptr, context_lens_ptr, out_ptr,
    scale, max_blocks,
    stride_qb, stride_qh,                     # q: (B, H, D), last dim contiguous
    stride_kb, stride_ks, stride_kh,          # cache: (num_blocks, BLOCK_SIZE, H_kv, D), last dim contiguous
    stride_ob, stride_oh,
    N_REP: tl.constexpr, BLOCK_SIZE: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)                      # sequence
    h = tl.program_id(1)                      # query head
    kvh = h // N_REP                          # GQA: the KV head this query head reads

    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < D
    q = tl.load(q_ptr + b * stride_qb + h * stride_qh + d_off, mask=d_mask, other=0.0).to(tl.float32)

    ctx = tl.load(context_lens_ptr + b)

    m = tl.full([1], float("-inf"), dtype=tl.float32)
    l = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    slot = tl.arange(0, BLOCK_SIZE)
    # Loop over the batch's widest table; blocks past this sequence's context are fully masked, so their
    # loads move no memory and their scores are -inf (alpha = 1, p = 0: the running state is unchanged).
    # (A data-dependent bound, range(tl.cdiv(ctx, BLOCK_SIZE)), also compiles, but the CPU interpreter
    # used by the tests cannot run it.)
    for j in range(0, max_blocks):
        pos = j * BLOCK_SIZE + slot
        pos_mask = pos < ctx
        # gather: logical block j of sequence b -> physical block (table padding is masked by pos_mask)
        phys = tl.load(block_tables_ptr + b * max_blocks + j).to(tl.int64)
        offs = phys * stride_kb + slot[:, None] * stride_ks + kvh * stride_kh + d_off[None, :]
        kv_mask = pos_mask[:, None] & d_mask[None, :]
        k = tl.load(k_cache_ptr + offs, mask=kv_mask, other=0.0).to(tl.float32)     # (BLOCK_SIZE, BLOCK_D)
        v = tl.load(v_cache_ptr + offs, mask=kv_mask, other=0.0).to(tl.float32)

        s = tl.sum(k * q[None, :], axis=1) * scale                                  # (BLOCK_SIZE,)
        s = tl.where(pos_mask, s, float("-inf"))

        m_new = tl.maximum(m, tl.max(s, axis=0))
        alpha = tl.exp(m - m_new)
        p = tl.exp(s - m_new)
        l = l * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m = m_new

    out = acc / l
    tl.store(out_ptr + b * stride_ob + h * stride_oh + d_off, out.to(out_ptr.dtype.element_ty), mask=d_mask)


def paged_decode_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                           block_tables: torch.Tensor, context_lens: torch.Tensor) -> torch.Tensor:
    """q (B, H, D); k_cache, v_cache (num_blocks, block_size, H_kv, D); block_tables (B, max_blocks) int;
    context_lens (B,) int. Returns (B, H, D) = softmax(q K^T / sqrt(D)) V over each sequence's cache."""
    B, H, D = q.shape
    _, block_size, H_kv, _ = k_cache.shape
    assert H % H_kv == 0 and k_cache.stride(-1) == 1 and q.stride(-1) == 1
    assert block_size & (block_size - 1) == 0, "block_size must be a power of two for tl.arange"
    q = q.contiguous()
    block_tables = block_tables.to(torch.int32).contiguous()
    context_lens = context_lens.to(torch.int32).contiguous()
    out = torch.empty_like(q)
    _paged_decode_kernel[(B, H)](
        q, k_cache, v_cache, block_tables, context_lens, out,
        1.0 / D ** 0.5, block_tables.shape[1],
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        out.stride(0), out.stride(1),
        N_REP=H // H_kv, BLOCK_SIZE=block_size, D=D, BLOCK_D=triton.next_power_of_2(D),
    )
    return out
