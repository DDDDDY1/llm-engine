// scheduler.hpp — a continuous-batching scheduler.
//
// Continuous (iteration-level) batching, as in Orca/vLLM. Static batching gathers N
// requests and runs them all to completion together — so short replies wait for the
// longest one (head-of-line blocking) and the GPU idles as sequences finish. Continuous
// batching re-decides the batch EVERY step: retire finished sequences immediately
// (freeing their KV blocks in the PagedKVCache), and admit waiting requests the moment
// there's room. The batch stays full → far higher throughput.

#pragma once

#include <deque>
#include <utility>
#include <vector>

#include "kv_cache.hpp"

namespace lt {

struct Request {
    int id;
    int prompt_len;   // prompt tokens (consume KV when admitted)
    int gen_len;      // tokens to generate
    Sequence seq;     // this request's KV state (block table)
    int generated = 0;
};

class Scheduler {
public:
    Scheduler(PagedKVCache& cache, int total_blocks)
        : cache_(cache), total_blocks_(total_blocks) {}

    void add_request(Request req) { waiting_.push_back(std::move(req)); }

    bool done() const { return waiting_.empty() && running_.empty(); }
    int num_running() const { return static_cast<int>(running_.size()); }
    int num_waiting() const { return static_cast<int>(waiting_.size()); }
    const std::vector<int>& completed() const { return completed_; }

    // One serving iteration: admit what fits, then decode + retire.
    void step() {
        try_admit();
        decode_and_retire();
    }

private:
    // Blocks needed to hold `num_tokens` tokens = ceil(num_tokens / block_size).
    int blocks_needed(int num_tokens) const {
        int bs = cache_.block_size();
        return (num_tokens + bs - 1) / bs;
    }

    // Admission control: while the FRONT waiting request fits (FIFO — no skipping
    // ahead), reserve its worst-case KV blocks, prefill its prompt into the cache,
    // and move it to running_. Reserving worst-case up front keeps decode from ever
    // running out of blocks — a simplification; real engines overcommit and preempt.
    void try_admit() {
        while (!waiting_.empty()) {
            Request& front = waiting_[0];

            int need = blocks_needed(front.prompt_len + front.gen_len);
            if (committed_blocks_ + need > total_blocks_) break;

            for (int t = 0; t < front.prompt_len; t++) {
                cache_.append(front.seq, t);
            }

            committed_blocks_ += need;
            running_.push_back(std::move(front));
            waiting_.pop_front();
        }
    }

    // Decode one step for every running request, retiring finished ones immediately:
    // their KV blocks go back to the pool and their reservation is released, so the
    // next try_admit can refill the batch.
    void decode_and_retire() {
        std::vector<Request> survivors;
        survivors.reserve(running_.size());
        for (Request& request : running_) {
            cache_.append(request.seq, request.generated);
            request.generated++;
            if (request.generated == request.gen_len) {
                committed_blocks_ -= blocks_needed(request.prompt_len + request.gen_len);
                cache_.free_sequence(request.seq);
                completed_.push_back(request.id);
            } else {
                survivors.push_back(std::move(request));
            }
        }
        running_ = std::move(survivors);
    }

    PagedKVCache& cache_;
    int total_blocks_;
    int committed_blocks_ = 0;       // sum of worst-case blocks over running requests
    std::deque<Request> waiting_;
    std::vector<Request> running_;
    std::vector<int> completed_;     // request ids, in completion order
};

}  // namespace lt
