// tensor.hpp — strided tensor library.
//
// A PyTorch-style Tensor: reference-counted Storage shared across views, with
// shape/stride/offset metadata making transpose and reshape O(1) zero-copy
// operations. See tests/test_tensor.cpp for the behavioral spec.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace lt {

enum class Device { CPU, CUDA };
enum class DType { F32 };

inline std::size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32: return sizeof(float);
    }
    return 0;
}

// Owning, type-erased byte buffer on a given device. Views share one of these.
struct Storage {
    std::shared_ptr<std::byte> data;
    std::size_t nbytes = 0;
    Device device = Device::CPU;

    static Storage cpu(std::size_t nbytes) {
        Storage s;
        s.nbytes = nbytes;
        s.device = Device::CPU;
        s.data = std::shared_ptr<std::byte>(new std::byte[nbytes],
                                            std::default_delete<std::byte[]>());
        return s;
    }
};

class Tensor {
public:
    Tensor() = default;

    static Tensor empty(std::vector<int64_t> shape, DType dt = DType::F32,
                        Device dev = Device::CPU) {
        if (dev != Device::CPU) {
            throw std::runtime_error("only CPU allocation is implemented in Phase 1");
        }
        Tensor t;
        t.shape_ = std::move(shape);
        t.dtype_ = dt;
        t.device_ = dev;
        t.strides_ = contiguous_strides(t.shape_);
        t.offset_ = 0;
        t.storage_ = Storage::cpu(t.numel() * dtype_size(dt));
        return t;
    }

    static Tensor zeros(std::vector<int64_t> shape, DType dt = DType::F32) {
        Tensor t = empty(std::move(shape), dt);
        std::fill(t.data(), t.data() + t.numel(), 0.0f);
        return t;
    }

    static Tensor arange(int64_t n) {
        Tensor t = empty({n});
        for (int64_t i = 0; i < n; ++i) t.data()[i] = static_cast<float>(i);
        return t;
    }

    // ---- accessors ---------------------------------------------------------
    const std::vector<int64_t>& shape() const { return shape_; }
    const std::vector<int64_t>& strides() const { return strides_; }
    int64_t dim() const { return static_cast<int64_t>(shape_.size()); }
    int64_t size(int64_t d) const { return shape_.at(normalize_dim(d)); }
    DType dtype() const { return dtype_; }
    Device device() const { return device_; }

    int64_t numel() const {
        return std::accumulate(shape_.begin(), shape_.end(), int64_t{1},
                               std::multiplies<int64_t>());
    }

    bool is_contiguous() const { return strides_ == contiguous_strides(shape_); }

    float* data() {
        require_cpu();
        return reinterpret_cast<float*>(storage_.data.get()) + offset_;
    }
    const float* data() const {
        require_cpu();
        return reinterpret_cast<const float*>(storage_.data.get()) + offset_;
    }

    float& at(std::vector<int64_t> idx) {
        require_cpu();
        return reinterpret_cast<float*>(storage_.data.get())[flat_offset(idx)];
    }
    float at(std::vector<int64_t> idx) const {
        require_cpu();
        return reinterpret_cast<const float*>(storage_.data.get())[flat_offset(idx)];
    }

    // Transpose two dims as a metadata-only view: swaps shape/stride entries on a
    // copy that shares storage_. O(1), no data movement; result is non-contiguous.
    Tensor transpose(int64_t a, int64_t b) const {
        Tensor t = *this;
        a = normalize_dim(a); b = normalize_dim(b);
        std::swap(t.shape_[a], t.shape_[b]);
        std::swap(t.strides_[a], t.strides_[b]);
        return t;
    }

    // Reshape a contiguous tensor without copying: same storage, new shape with
    // fresh contiguous strides. Throws if non-contiguous or numel mismatches.
    Tensor reshape(std::vector<int64_t> new_shape) const {
        if (!is_contiguous()) {
            throw std::runtime_error("reshape requires a contiguous tensor");
        }
        Tensor t = *this;
        t.shape_ = std::move(new_shape);
        if (t.numel() != numel()) {
            throw std::runtime_error("reshape: numel mismatch");
        }
        t.strides_ = contiguous_strides(t.shape_);
        return t;
    }

    // Materialize a contiguous copy. If already contiguous, returns *this (shared
    // storage); otherwise copies elements in row-major order, reading the source
    // through its strides.
    Tensor contiguous() const {
        require_cpu();
        if (is_contiguous()) return *this;
        Tensor t = empty(shape_, dtype_, device_);
        std::vector<int64_t> idx(shape_.size(), 0);
        for (int64_t i = 0; i < numel(); ++i) {
            t.data()[i] = at(idx);
            increment_index(idx);
        }
        return t;
    }

private:
    Storage storage_;
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    int64_t offset_ = 0;
    DType dtype_ = DType::F32;
    Device device_ = Device::CPU;

    // Row-major (C-contiguous) strides: stride[i] = product of all dims after i.
    // e.g. shape [2,3,4] -> strides [12,4,1].
    static std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& shape) {
        std::vector<int64_t> s(shape.size(), 0);
        if (shape.empty()) return s;   // scalar: no strides

        s.back() = 1;
        for (std::size_t i = shape.size() - 1; i >= 1; i--) {
            s[i-1] = shape[i] * s[i];
        }
        return s;
    }

    int64_t normalize_dim(int64_t d) const {
        int64_t nd = dim();
        if (d < 0) d += nd;
        if (d < 0 || d >= nd) throw std::out_of_range("dim out of range");
        return d;
    }

    // Multi-index -> flat element offset: off = offset_ + sum_i(idx[i] * strides_[i]).
    int64_t flat_offset(const std::vector<int64_t>& idx) const {
        if (static_cast<int64_t>(idx.size()) != dim()) {
            throw std::runtime_error("index rank mismatch");
        }
        int64_t off = offset_;
        for (std::size_t i = 0; i < idx.size(); ++i) {
            off += idx[i] * strides_[i];
        }
        return off;
    }

    // Odometer-style increment over a multi-index (given — used by contiguous()).
    void increment_index(std::vector<int64_t>& idx) const {
        for (int64_t i = static_cast<int64_t>(idx.size()) - 1; i >= 0; --i) {
            if (++idx[i] < shape_[i]) return;
            idx[i] = 0;
        }
    }

    void require_cpu() const {
        if (device_ != Device::CPU) {
            throw std::runtime_error("data() is CPU-only in Phase 1");
        }
    }
};

inline std::ostream& operator<<(std::ostream& os, const Tensor& t) {
    os << "Tensor(shape=[";
    for (std::size_t i = 0; i < t.shape().size(); ++i) {
        os << t.shape()[i] << (i + 1 < t.shape().size() ? "," : "");
    }
    os << "], contiguous=" << (t.is_contiguous() ? "true" : "false") << ")";
    return os;
}

}  // namespace lt
