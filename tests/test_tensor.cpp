// test_tensor.cpp — minimal sanity tests for the Tensor class. No CUDA needed.
// Exits non-zero on first failure so it doubles as a CI smoke test.

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "tensor.hpp"

using lt::Tensor;

static int failures = 0;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++failures;                                                  \
        }                                                                \
    } while (0)

int main() {
    // shape / numel / contiguity
    Tensor t = Tensor::empty({2, 3, 4});
    CHECK(t.numel() == 24);
    CHECK(t.dim() == 3);
    CHECK(t.is_contiguous());
    CHECK(t.strides()[0] == 12);
    CHECK(t.strides()[1] == 4);
    CHECK(t.strides()[2] == 1);

    // arange + element access
    Tensor a = Tensor::arange(6).reshape({2, 3});
    CHECK(a.at({0, 0}) == 0.0f);
    CHECK(a.at({1, 2}) == 5.0f);
    CHECK(a.at({0, 2}) == 2.0f);

    // transpose is a metadata-only view (shares storage, non-contiguous)
    Tensor at = a.transpose(0, 1);
    CHECK(at.shape()[0] == 3 && at.shape()[1] == 2);
    CHECK(!at.is_contiguous());
    CHECK(at.at({2, 1}) == 5.0f);  // (row=2,col=1) maps back to a(1,2)=5

    // contiguous() materializes the transposed layout correctly
    Tensor atc = at.contiguous();
    CHECK(atc.is_contiguous());
    CHECK(atc.at({2, 1}) == 5.0f);
    CHECK(atc.data()[0] == 0.0f);  // element (0,0) is first in the new contiguous layout

    // views share storage: writing through the view mutates the source
    a.at({0, 1}) = 99.0f;
    CHECK(at.at({1, 0}) == 99.0f);

    // zeros
    Tensor z = Tensor::zeros({5});
    for (int i = 0; i < 5; ++i) CHECK(z.data()[i] == 0.0f);

    if (failures == 0) {
        std::printf("all tensor tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
