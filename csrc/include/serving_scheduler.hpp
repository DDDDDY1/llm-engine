// serving_scheduler.hpp — the continuous-batching scheduler the engine runs (control plane).
//
// scheduler.hpp is the teaching version: it reserves each request's worst case up front, so it never
// runs out of blocks but admits fewer requests. This version allocates on demand and preempts, which is
// vLLM's original (v0) policy and what minivllm/scheduler.py implements in Python. The two must make
// the same decisions; tests/test_minivllm.py runs the engine on both.
//
// Each step is either a prefill step or a decode step:
//   1. Prefill first. Admit waiting sequences in FCFS order while the token budget
//      (max_num_batched_tokens), the batch cap (max_num_seqs, counting running ones) and the free
//      blocks allow. Stop at the first one that does not fit.
//   2. Otherwise decode every running sequence. When one needs a block and the pool is empty, preempt
//      the YOUNGEST running sequence (admitted last) and retry; if it is the only one left, preempt it.
// Preemption is recompute: free the blocks, forget the cache, put the sequence at the FRONT of the
// waiting queue; later it is prefilled again over all its tokens.
//
// The scheduler tracks lengths and statuses only. Token ids live with the caller, which runs the model
// on the scheduled ids and reports one sampled token per sequence to postprocess().

#pragma once

#include <algorithm>
#include <deque>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "block_manager.hpp"

namespace lt {

enum class SeqStatus { Waiting, Running, Finished };

struct SeqState {
    int id = 0;
    int len = 0;              // prompt + generated tokens
    int prompt_len = 0;
    int max_tokens = 0;
    bool ignore_eos = false;
    int num_cached = 0;       // leading tokens whose K/V is in the cache
    int num_preemptions = 0;
    SeqStatus status = SeqStatus::Waiting;

    int num_generated() const { return len - prompt_len; }
};

struct SchedulerConfig {
    int max_num_seqs = 16;
    int max_num_batched_tokens = 2048;
};

class ServingScheduler {
public:
    ServingScheduler(int num_blocks, int block_size, SchedulerConfig cfg, int eos_token_id)
        : bm_(num_blocks, block_size), cfg_(cfg), eos_(eos_token_id) {}

    BlockManager& block_manager() { return bm_; }
    const BlockManager& block_manager() const { return bm_; }

    void add(int id, int prompt_len, int max_tokens, bool ignore_eos) {
        if (seqs_.count(id)) throw std::invalid_argument("duplicate sequence id " + std::to_string(id));
        int longest = prompt_len + max_tokens;
        int worst = bm_.blocks_needed(longest);
        if (worst > bm_.num_blocks())
            throw std::invalid_argument("request needs up to " + std::to_string(worst) +
                                        " blocks but the pool has " + std::to_string(bm_.num_blocks()));
        // A preempted sequence is re-prefilled over all its tokens, so it must fit the prefill budget at
        // its longest or it could never be re-admitted.
        if (longest > cfg_.max_num_batched_tokens)
            throw std::invalid_argument("prompt + max_tokens = " + std::to_string(longest) +
                                        " exceeds max_num_batched_tokens = " + std::to_string(cfg_.max_num_batched_tokens));
        SeqState s;
        s.id = id;
        s.len = s.prompt_len = prompt_len;
        s.max_tokens = max_tokens;
        s.ignore_eos = ignore_eos;
        seqs_.emplace(id, s);
        waiting_.push_back(id);
    }

    bool has_work() const { return !waiting_.empty() || !running_.empty(); }

    // Returns (sequence ids to run, is_prefill).
    std::pair<std::vector<int>, bool> schedule() {
        // 1. prefill
        std::vector<int> batch;
        int num_tokens = 0;
        while (!waiting_.empty() && static_cast<int>(running_.size() + batch.size()) < cfg_.max_num_seqs) {
            SeqState& s = seqs_.at(waiting_.front());
            if (num_tokens + s.len > cfg_.max_num_batched_tokens || !bm_.can_allocate(s.len)) break;
            waiting_.pop_front();
            bm_.allocate(s.id, s.len);
            s.status = SeqStatus::Running;
            batch.push_back(s.id);
            num_tokens += s.len;
        }
        if (!batch.empty()) {
            running_.insert(running_.end(), batch.begin(), batch.end());
            return {batch, true};
        }

        // 2. decode
        std::vector<int> scheduled;
        while (!running_.empty()) {
            int id = running_.front();
            running_.pop_front();
            SeqState& s = seqs_.at(id);
            bool evicted_self = false;
            while (!bm_.can_append(id, s.len)) {
                if (!running_.empty()) {
                    int victim = running_.back();       // youngest
                    running_.pop_back();
                    preempt(victim);
                } else {
                    preempt(id);
                    evicted_self = true;
                    break;
                }
            }
            if (!evicted_self) {
                bm_.append_slot(id, s.len);
                scheduled.push_back(id);
            }
        }
        running_.assign(scheduled.begin(), scheduled.end());
        return {scheduled, false};
    }

    // One sampled token per scheduled id. Returns the ids that finished this step.
    std::vector<int> postprocess(const std::vector<int>& ids, const std::vector<int>& tokens) {
        if (ids.size() != tokens.size()) throw std::invalid_argument("ids and tokens differ in length");
        std::vector<int> finished;
        for (size_t i = 0; i < ids.size(); ++i) {
            SeqState& s = seqs_.at(ids[i]);
            s.num_cached = s.len;     // everything fed this step is now cached
            s.len += 1;               // the sampled token
            bool hit_eos = tokens[i] == eos_ && !s.ignore_eos;
            if (hit_eos || s.num_generated() >= s.max_tokens) {
                s.status = SeqStatus::Finished;
                bm_.free(s.id);
                running_.erase(std::find(running_.begin(), running_.end(), s.id));
                finished.push_back(s.id);
            }
        }
        return finished;
    }

    const SeqState& state(int id) const { return seqs_.at(id); }
    // Forget a finished sequence (the caller has collected its output).
    void release(int id) {
        auto it = seqs_.find(id);
        if (it != seqs_.end() && it->second.status == SeqStatus::Finished) seqs_.erase(it);
    }
    std::vector<int> waiting() const { return {waiting_.begin(), waiting_.end()}; }
    std::vector<int> running() const { return {running_.begin(), running_.end()}; }
    int num_preemptions() const { return num_preemptions_; }

private:
    void preempt(int id) {
        SeqState& s = seqs_.at(id);
        bm_.free(id);
        s.status = SeqStatus::Waiting;
        s.num_cached = 0;
        s.num_preemptions += 1;
        num_preemptions_ += 1;
        waiting_.push_front(id);
    }

    BlockManager bm_;
    SchedulerConfig cfg_;
    int eos_;
    std::unordered_map<int, SeqState> seqs_;
    std::deque<int> waiting_;
    std::deque<int> running_;   // admission order, oldest first
    int num_preemptions_ = 0;
};

}  // namespace lt
