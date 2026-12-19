// test_scheduler.cpp — full spec for the continuous-batching scheduler.
// Run once 5.1 and 5.2 pass. Checks the end-to-end serving loop and block reuse.

#include <cstdio>

#include "scheduler.hpp"

using lt::PagedKVCache;
using lt::Request;
using lt::Scheduler;

static int failures = 0;
#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++failures;                                                  \
        }                                                                \
    } while (0)

int main() {
    PagedKVCache cache(4, 4);            // 4 blocks
    Scheduler s(cache, 4);

    // Five requests, more than fit at once — continuous batching should stream them.
    s.add_request(Request{1, 4, 4, {}, 0});
    s.add_request(Request{2, 4, 4, {}, 0});
    s.add_request(Request{3, 4, 2, {}, 0});
    s.add_request(Request{4, 4, 2, {}, 0});
    s.add_request(Request{5, 4, 4, {}, 0});

    // Never more than 2 concurrent (each worst-cases to 2 of 4 blocks).
    int guard = 0;
    while (!s.done() && guard++ < 10000) {
        s.step();
        CHECK(s.num_running() <= 2);
    }

    CHECK(s.done());
    CHECK(s.completed().size() == 5);           // everyone finished
    CHECK(cache.num_free_blocks() == 4);        // all KV returned to the pool

    // FIFO admission: request 1 and 2 complete before 5 ever starts.
    const auto& order = s.completed();
    auto pos = [&](int id) {
        for (size_t i = 0; i < order.size(); ++i) if (order[i] == id) return (int)i;
        return -1;
    };
    CHECK(pos(1) < pos(5));
    CHECK(pos(2) < pos(5));

    if (failures == 0) {
        std::printf("all scheduler tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
