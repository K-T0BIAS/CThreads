#pragma once

#include "slice.hpp"
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace cthreads::linalg {

// One item of a NumPy-style index: int, slice, ellipsis or newaxis.
// Slices are signed here (negative start/stop count from the end); step must be >= 1.
class Index {
    public:
        enum class Kind { Int, Slice, Ellipsis, NewAxis };

        Kind kind = Kind::Slice;
        std::ptrdiff_t value = 0; // for Kind::Int
        std::optional<std::ptrdiff_t> start; // for Kind::Slice (nullopt = default)
        std::optional<std::ptrdiff_t> stop;
        std::ptrdiff_t step = 1;

        // implicit: lets ints appear in braced lists, e.g. a[{ALL, 0}]
        // I muts be integral and not bool
        template<typename I, std::enable_if_t<std::is_integral_v<I> && !std::is_same_v<I, bool>, int> = 0>
        Index(I v) : kind(Kind::Int), value(static_cast<std::ptrdiff_t>(v)) {}

        // implicit: existing Slice objects keep working
        Index(const Slice& s) : kind(Kind::Slice) {
            start = static_cast<std::ptrdiff_t>(s.start);
            if (s.stop != Slice::npos) stop = static_cast<std::ptrdiff_t>(s.stop);
            step = static_cast<std::ptrdiff_t>(s.step);
        }

        // signed slice, e.g. Index::slice(-3, std::nullopt)
        static Index slice(
            std::optional<std::ptrdiff_t> start = std::nullopt,
            std::optional<std::ptrdiff_t> stop = std::nullopt,
            std::ptrdiff_t step = 1
        ) {
            if (step < 1) throw std::runtime_error("slice: step must be >= 1");
            Index r; 
            r.kind = Kind::Slice; 
            r.start = start; 
            r.stop = stop; 
            r.step = step;
            return r;
        }
        static Index all() { return Index(); }
        static Index ellipsis() { Index r; r.kind = Kind::Ellipsis; return r; }
        static Index newaxis() { Index r; r.kind = Kind::NewAxis;  return r; }

    private:
        Index() = default;
};

inline const Index ALL      = Index::all();
inline const Index ELLIPSIS = Index::ellipsis();
inline const Index NEWAXIS  = Index::newaxis();

} // namespace cthreads::linalg