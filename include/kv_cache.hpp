// kv_cache.hpp — a paged KV cache (PagedAttention core, as in vLLM).
//
// Instead of giving each sequence one big contiguous KV buffer sized for the max
// length (huge waste + fragmentation), KV memory is cut into fixed-size **blocks**
// shared in a pool, and each sequence keeps a **block table** mapping its logical
// positions to physical blocks — exactly like an OS page table maps virtual pages
// to physical frames.
//
// To keep it testable without real attention, each slot stores ONE int (a token id).
// A real cache stores K/V vectors per slot; the bookkeeping is identical.

#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace lt {

// One sequence's state: block_table[i] = physical block holding its i-th logical block.
struct Sequence {
    std::vector<int> block_table;   // logical block index -> physical block id
    int length = 0;                 // number of tokens appended so far
};

class PagedKVCache {
public:
    PagedKVCache(int num_blocks, int block_size)
        : block_size_(block_size),
          slots_(static_cast<std::size_t>(num_blocks) * block_size, -1) {
        // Free list holds every physical block id, initially all free.
        free_blocks_.reserve(num_blocks);
        for (int b = num_blocks - 1; b >= 0; --b) free_blocks_.push_back(b);
    }

    int block_size() const { return block_size_; }
    int num_free_blocks() const { return static_cast<int>(free_blocks_.size()); }

    // Logical position -> flat physical slot. Position `pos` lives in logical block
    // (pos / block_size_) at offset (pos % block_size_); the block table translates
    // logical block -> physical block (same address-translation idea as an OS page
    // table, or Tensor::flat_offset).
    int slot_for(const Sequence& seq, int pos) const {
        return seq.block_table[pos / block_size_] * block_size_ + (pos % block_size_);
    }

    // Read the token stored at a logical position.
    int token_at(const Sequence& seq, int pos) const {
        return slots_[slot_for(seq, pos)];
    }

    // Append one token: if it starts a new logical block, allocate a fresh physical
    // block onto the sequence's block table, then write into the slot for the
    // current position.
    void append(Sequence& seq, int token) {
        if (seq.length % block_size_ == 0) {
            seq.block_table.push_back(allocate_block());
        }
        slots_[slot_for(seq, seq.length)] = token;
        seq.length++;
    }

    // Return every physical block to the free pool and reset the sequence. This is
    // what lets a finished request's memory be reused by the next one — the heart
    // of high-throughput serving.
    void free_sequence(Sequence& seq) {
        for (int b : seq.block_table) {
            free_blocks_.push_back(b);
        }
        seq.block_table.clear();
        seq.length = 0;
    }

private:
    // Pop one physical block from the free list. Throws if the pool is empty —
    // "KV cache full", which the scheduler avoids by reserving blocks at admission.
    int allocate_block() {
        if (free_blocks_.empty()) throw std::runtime_error("out of KV blocks");
        int b = free_blocks_.back();
        free_blocks_.pop_back();
        return b;
    }

    int block_size_;
    std::vector<int> slots_;        // physical storage: one token id per slot
    std::vector<int> free_blocks_;  // free list of physical block ids
};

}  // namespace lt
