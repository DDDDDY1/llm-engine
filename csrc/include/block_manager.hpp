// block_manager.hpp — the serving engine's KV block allocator (control plane only).
//
// kv_cache.hpp is the teaching version: it owns slot storage and allocates one block per append.
// This is the version the engine runs. It owns NO K/V data — the K/V tensors live on the device in
// PyTorch, shaped (num_blocks, block_size, h_kv, head_dim). This class only decides which physical
// block every logical block of every sequence maps to, which is how vLLM splits the work too.
//
//   logical position p of sequence s  ->  block_table(s)[p / block_size], offset p % block_size
//   physical slot                      =  block_id * block_size + offset      ("slot_mapping")
//
// Sequences are named by integer ids chosen by the caller. Allocation is on demand: prefill takes
// blocks for every token the sequence has, and each decode step adds a block only when the newest
// token starts one. Nothing is reserved for future tokens; when the pool runs dry the scheduler
// preempts (see serving_scheduler.hpp).

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lt {

class BlockManager {
public:
    BlockManager(int num_blocks, int block_size) : num_blocks_(num_blocks), block_size_(block_size) {
        if (num_blocks <= 0 || block_size <= 0) throw std::invalid_argument("num_blocks and block_size must be > 0");
        free_.reserve(num_blocks);
        for (int b = num_blocks - 1; b >= 0; --b) free_.push_back(b);   // stack: block 0 handed out first
    }

    int num_blocks() const { return num_blocks_; }
    int block_size() const { return block_size_; }
    int num_free_blocks() const { return static_cast<int>(free_.size()); }

    int blocks_needed(int num_tokens) const { return (num_tokens + block_size_ - 1) / block_size_; }

    // ---- prefill ------------------------------------------------------------------------------------
    bool can_allocate(int num_tokens) const { return blocks_needed(num_tokens) <= num_free_blocks(); }

    // Blocks for all num_tokens tokens of a sequence that holds none. Strong guarantee: on failure the
    // pool is untouched.
    void allocate(int seq_id, int num_tokens) {
        if (has(seq_id)) throw std::logic_error("sequence " + std::to_string(seq_id) + " already holds blocks");
        int n = blocks_needed(num_tokens);
        if (n > num_free_blocks()) throw std::runtime_error("out of KV blocks");
        std::vector<int>& table = tables_[seq_id];
        table.reserve(n);
        for (int i = 0; i < n; ++i) table.push_back(pop());
    }

    // ---- decode -------------------------------------------------------------------------------------
    // A decode step writes position seq_len - 1 (the newest token). It needs a new block exactly when the
    // table cannot hold seq_len tokens.
    bool needs_new_block(int seq_id, int seq_len) const {
        return blocks_needed(seq_len) > static_cast<int>(table(seq_id).size());
    }
    bool can_append(int seq_id, int seq_len) const { return !needs_new_block(seq_id, seq_len) || !free_.empty(); }
    void append_slot(int seq_id, int seq_len) {
        if (!needs_new_block(seq_id, seq_len)) return;
        if (free_.empty()) throw std::runtime_error("out of KV blocks");
        tables_.at(seq_id).push_back(pop());
    }

    // ---- release ------------------------------------------------------------------------------------
    void free(int seq_id) {
        auto it = tables_.find(seq_id);
        if (it == tables_.end()) return;
        for (auto b = it->second.rbegin(); b != it->second.rend(); ++b) free_.push_back(*b);
        tables_.erase(it);
    }

    // ---- lookups ------------------------------------------------------------------------------------
    bool has(int seq_id) const { return tables_.count(seq_id) != 0; }
    const std::vector<int>& table(int seq_id) const {
        static const std::vector<int> empty;
        auto it = tables_.find(seq_id);
        return it == tables_.end() ? empty : it->second;
    }
    int64_t slot(int seq_id, int pos) const {
        const std::vector<int>& t = table(seq_id);
        int blk = pos / block_size_;
        if (pos < 0 || blk >= static_cast<int>(t.size())) throw std::out_of_range("position not backed by a block");
        return static_cast<int64_t>(t[blk]) * block_size_ + pos % block_size_;
    }
    // Slots of positions [begin, end): the slot_mapping for one sequence's tokens in a step.
    std::vector<int64_t> slots(int seq_id, int begin, int end) const {
        std::vector<int64_t> out;
        out.reserve(end > begin ? end - begin : 0);
        for (int p = begin; p < end; ++p) out.push_back(slot(seq_id, p));
        return out;
    }

private:
    int pop() {
        int b = free_.back();
        free_.pop_back();
        return b;
    }

    int num_blocks_;
    int block_size_;
    std::vector<int> free_;                              // free physical block ids (stack)
    std::unordered_map<int, std::vector<int>> tables_;   // seq id -> block table
};

}  // namespace lt
