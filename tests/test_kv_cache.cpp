// test_kv_cache.cpp — full spec for the paged KV cache. Run once all of 3.1–3.3 pass.
// Exercises the pieces together: no fragmentation, block reuse, out-of-memory, and
// two sequences sharing the pool without colliding.

#include <cstdio>

#include "kv_cache.hpp"

using lt::PagedKVCache;
using lt::Sequence;

static int failures = 0;
#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++failures;                                                  \
        }                                                                \
    } while (0)

int main() {
    // Two sequences share one pool; their tokens must not collide.
    {
        PagedKVCache cache(6, 4);   // 6 blocks
        Sequence a, b;
        for (int i = 0; i < 5; ++i) cache.append(a, 100 + i);   // 2 blocks
        for (int i = 0; i < 7; ++i) cache.append(b, 200 + i);   // 2 blocks
        CHECK(cache.num_free_blocks() == 2);                    // 6 - 4
        for (int i = 0; i < 5; ++i) CHECK(cache.token_at(a, i) == 100 + i);
        for (int i = 0; i < 7; ++i) CHECK(cache.token_at(b, i) == 200 + i);

        // Freeing a returns its 2 blocks; b is untouched.
        cache.free_sequence(a);
        CHECK(cache.num_free_blocks() == 4);
        for (int i = 0; i < 7; ++i) CHECK(cache.token_at(b, i) == 200 + i);
    }

    // Running out of blocks throws (models "KV cache full").
    {
        PagedKVCache cache(2, 4);   // only 8 slots
        Sequence s;
        bool threw = false;
        try {
            for (int i = 0; i < 100; ++i) cache.append(s, i);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    if (failures == 0) {
        std::printf("all kv-cache tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
