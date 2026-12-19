// test_serving_scheduler.cpp — spec for the engine's block manager + on-demand/preempting scheduler.
// Drives the scheduler with a fake model that samples token 7 every step.

#include <cstdio>
#include <random>
#include <vector>

#include "serving_scheduler.hpp"

using lt::BlockManager;
using lt::SchedulerConfig;
using lt::SeqStatus;
using lt::ServingScheduler;

static int failures = 0;
#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++failures;                                                  \
        }                                                                \
    } while (0)

struct Step {
    bool prefill;
    std::vector<int> ids;
};

// Run to completion, checking invariants after every schedule().
static std::vector<Step> run(ServingScheduler& s, SchedulerConfig cfg) {
    std::vector<Step> steps;
    for (int guard = 0; s.has_work() && guard < 10000; ++guard) {
        auto [ids, prefill] = s.schedule();
        CHECK(!ids.empty());
        const BlockManager& bm = s.block_manager();
        int used = 0, tokens = 0;
        for (int id : s.running()) used += static_cast<int>(bm.table(id).size());
        CHECK(used + bm.num_free_blocks() == bm.num_blocks());          // no leak, no double count
        CHECK(static_cast<int>(s.running().size()) <= cfg.max_num_seqs);
        for (int id : ids) {
            const auto& st = s.state(id);
            CHECK(st.status == SeqStatus::Running);
            CHECK(static_cast<int>(bm.table(id).size()) * bm.block_size() >= st.len);
            tokens += st.len;
        }
        if (prefill) CHECK(tokens <= cfg.max_num_batched_tokens);
        steps.push_back({prefill, ids});
        s.postprocess(ids, std::vector<int>(ids.size(), 7));
    }
    return steps;
}

int main() {
    // Block manager: on-demand growth at block boundaries, strong guarantee on failure.
    {
        BlockManager bm(3, 4);
        bm.allocate(1, 4);                                  // exactly one full block
        CHECK(bm.table(1).size() == 1);
        CHECK(!bm.needs_new_block(1, 4));
        CHECK(bm.needs_new_block(1, 5));                    // position 4 starts block 2
        bm.append_slot(1, 5);
        CHECK(bm.table(1).size() == 2 && bm.num_free_blocks() == 1);
        CHECK(bm.slot(1, 4) == bm.table(1)[1] * 4);
        bool threw = false;
        try { bm.allocate(2, 9); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw && bm.num_free_blocks() == 1 && !bm.has(2));
        bm.free(1);
        CHECK(bm.num_free_blocks() == 3 && !bm.has(1));
    }

    // Prefill both, then decode both.
    {
        SchedulerConfig cfg{4, 2048};
        ServingScheduler s(16, 4, cfg, 0);
        s.add(1, 3, 3, true);
        s.add(2, 5, 3, true);
        auto steps = run(s, cfg);
        CHECK(steps.size() == 3);
        CHECK(steps[0].prefill && steps[0].ids == std::vector<int>({1, 2}));
        CHECK(!steps[1].prefill && steps[1].ids == std::vector<int>({1, 2}));
        CHECK(s.state(1).status == SeqStatus::Finished && s.state(1).num_generated() == 3);
        CHECK(s.block_manager().num_free_blocks() == 16);
    }

    // Pool too small for both: the youngest is preempted and recomputed, both still finish.
    {
        SchedulerConfig cfg{4, 2048};
        ServingScheduler s(4, 4, cfg, 0);
        s.add(1, 4, 8, true);
        s.add(2, 4, 8, true);
        bool seen = false;
        while (s.has_work()) {
            auto [ids, prefill] = s.schedule();
            if (s.num_preemptions() > 0 && !seen) {
                seen = true;
                CHECK(s.state(2).status == SeqStatus::Waiting);     // youngest evicted
                CHECK(s.state(2).num_cached == 0);
                CHECK(!s.waiting().empty() && s.waiting().front() == 2);
                CHECK(s.state(1).status == SeqStatus::Running);
            }
            s.postprocess(ids, std::vector<int>(ids.size(), 7));
        }
        CHECK(seen);
        CHECK(s.state(1).num_generated() == 8 && s.state(2).num_generated() == 8);
        CHECK(s.block_manager().num_free_blocks() == 4);
    }

    // EOS stops a sequence unless ignore_eos.
    {
        SchedulerConfig cfg{4, 2048};
        ServingScheduler s(16, 4, cfg, 7);
        s.add(1, 3, 5, false);
        s.add(2, 3, 5, true);
        run(s, cfg);
        CHECK(s.state(1).num_generated() == 1);
        CHECK(s.state(2).num_generated() == 5);
    }

    // Continuous batching: a freed slot is refilled while the long request still runs.
    {
        SchedulerConfig cfg{2, 2048};
        ServingScheduler s(64, 4, cfg, 0);
        s.add(1, 3, 2, true);     // short
        s.add(2, 3, 10, true);    // long
        s.add(3, 3, 2, true);
        auto steps = run(s, cfg);
        int first3 = -1, last2 = -1;
        for (int i = 0; i < static_cast<int>(steps.size()); ++i)
            for (int id : steps[i].ids) {
                if (id == 3 && first3 < 0) first3 = i;
                if (id == 2) last2 = i;
            }
        CHECK(first3 >= 0 && first3 < last2);
    }

    // Randomized: invariants hold and everything finishes with no leaked blocks.
    {
        std::mt19937 rng(0);
        auto uni = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
        for (int trial = 0; trial < 200; ++trial) {
            int nb = uni(6, 20);
            SchedulerConfig cfg{uni(1, 6), 64};
            ServingScheduler s(nb, 4, cfg, 0);
            std::vector<int> ids;
            for (int i = 0, n = uni(1, 8); i < n; ++i) {
                int p = uni(1, 12), m = uni(1, 10);
                if (s.block_manager().blocks_needed(p + m) <= nb) { s.add(i, p, m, true); ids.push_back(i); }
            }
            run(s, cfg);
            for (int id : ids) CHECK(s.state(id).status == SeqStatus::Finished &&
                                     s.state(id).num_generated() == s.state(id).max_tokens);
            CHECK(s.block_manager().num_free_blocks() == nb);
        }
    }

    if (failures == 0) {
        std::printf("all serving-scheduler tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
