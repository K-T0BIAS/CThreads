#pragma once

#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/stl.h>

#include "../headers/linalg/array.hpp"
#include "../headers/linalg/index.hpp"
#include "../headers/linalg/shape.hpp"
#include "../headers/linalg/slice.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

inline std::vector<size_t> shape_dims(const cthreads::linalg::Shape& s) {
    std::vector<size_t> out(s.ndim());
    for (size_t i = 0; i < s.ndim(); ++i) {
        out[i] = s[i];
    }
    return out;
}

inline size_t norm_index(py::ssize_t i, size_t dim) {
    py::ssize_t ii = i;
    if (ii < 0) {
        ii += static_cast<py::ssize_t>(dim);
    }
    if (ii < 0 || static_cast<size_t>(ii) >= dim) {
        throw py::index_error("index out of range");
    }
    return static_cast<size_t>(ii);
}

// Python key -> Index list (int, slice, ..., None, or a tuple/list of these)
inline std::vector<cthreads::linalg::Index> spec_from_py(
    py::handle key,
    const cthreads::linalg::Shape& shape
) {
    using cthreads::linalg::Index;

    py::object obj = py::reinterpret_borrow<py::object>(key);
    py::tuple items = (py::isinstance<py::tuple>(key) || py::isinstance<py::list>(key))
        ? py::tuple(obj)
        : py::make_tuple(obj);

    // count first: '...' needs to know how many axes the other items use
    size_t n_consumed = 0;
    size_t n_ellipsis = 0;
    for (py::handle h : items) {
        if (h.is(py::ellipsis())) {
            ++n_ellipsis;
        } else if (!h.is_none()) {
            ++n_consumed;
        }
    }
    if (n_consumed > shape.ndim() || n_ellipsis > 1) {
        throw py::index_error("invalid index: too many indices or more than one '...'");
    }

    std::vector<Index> spec;
    size_t axis = 0;
    for (py::handle h : items) {
        if (h.is_none()) {
            spec.emplace_back(cthreads::linalg::NEWAXIS);
        } else if (h.is(py::ellipsis())) {
            spec.emplace_back(cthreads::linalg::ELLIPSIS);
            axis += shape.ndim() - n_consumed;
        } else if (py::isinstance<py::int_>(h)) {
            // raises IndexError, which Python's for-loop needs to stop
            spec.emplace_back(norm_index(h.cast<py::ssize_t>(), shape[axis]));
            ++axis;
        } else if (py::isinstance<py::slice>(h)) {
            Index item = Index::slice(0, 0, 1);
            item.start.reset(); // unset = Python's None
            item.stop.reset();
            const py::object start = h.attr("start");
            const py::object stop = h.attr("stop");
            const py::object step = h.attr("step");
            if (!start.is_none()) item.start = start.cast<std::ptrdiff_t>();
            if (!stop.is_none()) item.stop = stop.cast<std::ptrdiff_t>();
            item.step = step.is_none() ? 1 : step.cast<std::ptrdiff_t>();
            spec.push_back(item);
            ++axis;
        } else {
            throw py::type_error("array index must be int, slice, ..., None, or a tuple of those");
        }
    }
    return spec;
}

template<typename T>
inline std::vector<size_t> infer_nested_shape(py::handle obj) {
    std::vector<size_t> sh;
    py::handle cur = obj;
    while (py::isinstance<py::sequence>(cur) && !py::isinstance<py::str>(cur)) {
        py::sequence seq = cur.cast<py::sequence>();
        sh.push_back(static_cast<size_t>(seq.size()));
        if (seq.size() == 0) {
            break;
        }
        cur = seq[0];
    }
    if (sh.empty()) {
        throw py::type_error("from_list: expected a nested sequence");
    }
    return sh;
}

template<typename T>
inline void fill_from_nested(
    cthreads::linalg::Array<T>& a,
    py::handle obj,
    std::vector<size_t>& idx,
    size_t dim
) {
    if (dim == a.ndim()) {
        a(idx) = obj.cast<T>();
        return;
    }
    py::sequence seq = obj.cast<py::sequence>();
    if (static_cast<size_t>(seq.size()) != a.shape()[dim]) {
        throw py::value_error("from_list: nested length does not match shape");
    }
    for (size_t i = 0; i < static_cast<size_t>(seq.size()); ++i) {
        idx[dim] = i;
        fill_from_nested<T>(a, seq[i], idx, dim + 1);
    }
}

template<typename T>
inline py::object to_nested(
    const cthreads::linalg::Array<T>& a,
    std::vector<size_t>& idx,
    size_t dim
) {
    if (dim == a.ndim()) {
        if constexpr (std::is_same_v<T, uint8_t>) {
            return py::bool_(a(idx).item() != 0);
        } else {
            return py::cast(a(idx).item());
        }
    }
    py::list out;
    for (size_t i = 0; i < a.shape()[dim]; ++i) {
        idx[dim] = i;
        out.append(to_nested<T>(a, idx, dim + 1));
    }
    return out;
}

template<typename T>
inline py::object array_getitem(cthreads::linalg::Array<T>& self, py::handle key) {
    using Mask = cthreads::linalg::Array<uint8_t>;
    if (py::isinstance<Mask>(key)) {
        return py::cast(self.masked_select(key.cast<Mask>()));
    }

    const auto spec = spec_from_py(key, self.shape());
    bool full_int = spec.size() == self.ndim();
    for (const auto& item : spec) {
        full_int = full_int && item.kind == cthreads::linalg::Index::Kind::Int;
    }

    auto view = self.index(spec);
    if (full_int) {
        if constexpr (std::is_same_v<T, uint8_t>) {
            return py::bool_(view.item() != 0); // mask[i, j] -> Python bool
        } else {
            return py::cast(view.item()); // a[i, j] -> Python number
        }
    }
    return py::cast(std::move(view));
}

template<typename T>
inline void array_setitem(cthreads::linalg::Array<T>& self, py::handle key, py::handle value) {
    using Arr = cthreads::linalg::Array<T>;
    using Mask = cthreads::linalg::Array<uint8_t>;
    if (py::isinstance<Mask>(key)) {
        auto mask = key.cast<Mask>();
        if (py::isinstance<Arr>(value)) {
            self.masked_scatter(mask, value.cast<Arr>());
        } else {
            self.masked_fill(mask, value.cast<T>());
        }
        return;
    }

    Arr view = self.index(spec_from_py(key, self.shape()));
    if (py::isinstance<Arr>(value)) {
        view = value.cast<Arr>(); // copies elements into the view (same shape)
    } else {
        view = value.cast<T>();   // fills the view
    }
}

inline void require_numpy() {
    try {
        py::module_::import("numpy"); // cached by Python after the first import
    } catch (py::error_already_set& e) {
        if (e.matches(PyExc_ImportError)) {
            throw py::import_error(
                "cthreads: NumPy is needed for this call but is not installed. "
                "Install with: pip install cthreads[numpy]"
            );
        }
        throw;
    }
}

template<typename T>
inline void bind_array(py::module_& m, const char* name) {
    using Arr = cthreads::linalg::Array<T>;
    using Shape = cthreads::linalg::Shape;

    auto cls = py::class_<Arr>(m, name);
    cls.def(py::init([](const std::vector<size_t>& dims) {
            return Arr(Shape(dims));
        }), py::arg("shape"), "Allocate a C-contiguous array of the given shape.")
        .def_static(
            "from_list",
            [](py::object nested) {
                const std::vector<size_t> dims = infer_nested_shape<T>(nested);
                Arr a{Shape(dims)};
                std::vector<size_t> idx(dims.size(), 0);
                fill_from_nested<T>(a, nested, idx, 0);
                return a;
            },
            py::arg("data"),
            "Build from a nested Python list matching the array shape."
        )
        .def_static(
            "from_numpy",
            [](py::object obj) {
                require_numpy(); // friendly error if numpy is missing
                // ensure(): safe casts only (f32 -> f64 is fine, f64 -> f32 is refused),
                // and a non-contiguous input is copied into C order.
                auto in = py::array_t<T, py::array::c_style>::ensure(obj);
                if (!in) {
                    throw py::type_error(
                        "from_numpy: cannot safely convert this input to the array dtype "
                        "(use .astype(...) on the NumPy side first)"
                    );
                }
                // linalg has no 0-d arrays (Shape({}).numel() is 0), so refuse instead of crashing
                if (in.ndim() == 0) {
                    throw py::value_error("from_numpy: 0-d arrays are not supported (use shape (1,))");
                }
                std::vector<size_t> dims(in.ndim());
                for (py::ssize_t d = 0; d < in.ndim(); ++d) {
                    dims[d] = static_cast<size_t>(in.shape(d)); // shape(d) is signed
                }
                Arr a{Shape(dims)};
                // a.data() is writable, in.data() is C-contiguous, so one memcpy is enough
                if (in.size() > 0) {
                    std::memcpy(a.data(), in.data(), static_cast<size_t>(in.size()) * sizeof(T));
                }
                return a;
            },
            py::arg("array"),
            "Build from a NumPy array (always copies, result is C-contiguous)."
        )
        .def(
            "to_numpy",
            [](const Arr& self, bool copy) {
                require_numpy();
                std::vector<py::ssize_t> shape(self.ndim());
                std::vector<py::ssize_t> strides(self.ndim());
                for (size_t d = 0; d < self.ndim(); ++d) {
                    shape[d] = static_cast<py::ssize_t>(self.shape()[d]);
                    // our strides are in elements, NumPy wants bytes
                    strides[d] = static_cast<py::ssize_t>(self.strides()[d] * sizeof(T));
                }
                // The capsule owns a copy of the Array handle. That copy shares the
                // storage (shared_ptr), so the memory lives as long as the NumPy array does.
                py::capsule owner(new Arr(self), [](void* p) { delete static_cast<Arr*>(p); });
                // numpy views the buffer: same memory, no copy (data() already includes the offset)
                // ArrayBool stores uint8 0/1, which has the same byte layout as np.bool_
                using NpT = std::conditional_t<std::is_same_v<T, uint8_t>, bool, T>;
                py::array view(py::dtype::of<NpT>(), shape, strides, self.data(), owner);
                if (copy) {
                    return py::reinterpret_steal<py::object>(
                        PyObject_CallMethod(view.ptr(), "copy", nullptr)
                    );
                }
                return py::object(std::move(view));
            },
            py::arg("copy") = true,
            "Convert to a NumPy array. copy=True (default) is independent, "
            "copy=False shares memory with this array (writes show on both sides)."
        )
        .def(
            "__array__",
            [](py::object self, py::object dtype, py::object copy) {
                // lets np.asarray(arr) / np.array(arr) work without cthreads knowing numpy
                bool force_copy = !copy.is_none() && copy.cast<bool>();
                py::object out = self.attr("to_numpy")(force_copy);
                if (!dtype.is_none()) {
                    out = out.attr("astype")(dtype, py::arg("copy") = false);
                }
                return out;
            },
            py::arg("dtype") = py::none(), py::arg("copy") = py::none()
        )
        .def("to_list", [](const Arr& self) {
            std::vector<size_t> idx(self.ndim(), 0);
            return to_nested<T>(self, idx, 0);
        })
        .def_property_readonly("shape", [](const Arr& self) {
            return shape_dims(self.shape());
        })
        .def_property_readonly("strides", [](const Arr& self) {
            return shape_dims(self.strides());
        })
        .def_property_readonly("ndim", &Arr::ndim)
        .def_property_readonly("numel", [](const Arr& self) {
            return self.shape().numel();
        })
        .def_property_readonly("offset", &Arr::offset)
        .def("is_contiguous", &Arr::is_contiguous)
        .def("__len__", [](const Arr& self) {
            if (self.ndim() == 0) {
                return size_t{0};
            }
            return self.shape()[0];
        })
        .def("__repr__", [name](const Arr& self) {
            std::ostringstream os;
            os << name << "(shape=[";
            const auto dims = shape_dims(self.shape());
            for (size_t i = 0; i < dims.size(); ++i) {
                if (i) {
                    os << ", ";
                }
                os << dims[i];
            }
            os << "], contiguous=" << (self.is_contiguous() ? "True" : "False") << ")";
            return os.str();
        })
        .def("__bool__", [](const Arr&) -> bool {
            throw std::runtime_error("the truth value of an array is ambiguous; use .any() / .all() / .count()");
        })
        .def("__getitem__", &array_getitem<T>)
        .def("__setitem__", &array_setitem<T>)
        .def("view", [](const Arr& self, const std::vector<size_t>& dims) {
            return self.view(Shape(dims));
        })
        .def("reshape", [](const Arr& self, const std::vector<size_t>& dims) {
            return self.reshape(Shape(dims));
        })
        .def("flatten", &Arr::flatten)
        .def("transpose", &Arr::transpose)
        .def("permute", [](const Arr& self, const std::vector<size_t>& axes) {
            return self.permute(Shape(axes));
        })
        .def("squeeze", &Arr::squeeze, py::arg("axis"))
        .def("unsqueeze", &Arr::unsqueeze, py::arg("axis"))
        .def("contiguous", &Arr::contiguous)
        .def("_contiguous", &Arr::_contiguous)
        .def("_view", [](Arr& self, const std::vector<size_t>& dims) {
            self._view(Shape(dims));
        })
        .def("_reshape", [](Arr& self, const std::vector<size_t>& dims) {
            self._reshape(Shape(dims));
        })
        .def("_flatten", &Arr::_flatten)
        .def("_transpose", &Arr::_transpose)
        .def("_permute", [](Arr& self, const std::vector<size_t>& axes) {
            self._permute(Shape(axes));
        })
        .def("_squeeze", &Arr::_squeeze, py::arg("axis"))
        .def("_unsqueeze", &Arr::_unsqueeze, py::arg("axis"))
        .def("masked_select", &Arr::masked_select, py::arg("mask"))
        .def("masked_fill", &Arr::masked_fill, py::arg("mask"), py::arg("value"))
        .def("masked_scatter", &Arr::masked_scatter, py::arg("mask"), py::arg("values"))
        .def("count", &Arr::count_nonzero)
        .def("any", [](const Arr& self) { return self.count_nonzero() != 0; })
        .def("all", [](const Arr& self) { return self.count_nonzero() == self.shape().numel(); })
        .def(py::self == py::self)
        .def(py::self != py::self)
        .def(py::self > py::self)
        .def(py::self < py::self)
        .def(py::self >= py::self)
        .def(py::self <= py::self)
        .def(py::self == T())
        .def(py::self != T())
        .def(py::self > T())
        .def(py::self < T())
        .def(py::self >= T())
        .def(py::self <= T());

    if constexpr (std::is_same_v<T, uint8_t>) {
        cls.def("__and__", &cthreads::linalg::mask_and)
            .def("__or__", &cthreads::linalg::mask_or)
            .def("__xor__", &cthreads::linalg::mask_xor)
            .def("__invert__", &cthreads::linalg::mask_not)
            .def("__rand__", &cthreads::linalg::mask_and)
            .def("__ror__", &cthreads::linalg::mask_or)
            .def("__rxor__", &cthreads::linalg::mask_xor);
    } else {
        cls.def("matmul", &Arr::matmul, py::arg("other"), py::arg("parallel") = false)
            .def("dot", &Arr::dot)
            .def("cross", &Arr::cross)
            .def(py::self + py::self)
            .def(py::self - py::self)
            .def(py::self * py::self)
            .def(py::self / py::self)
            .def(py::self + T())
            .def(py::self - T())
            .def(py::self * T())
            .def(py::self / T())
            .def(-py::self)
            .def("_add", py::overload_cast<const Arr&>(&Arr::_add))
            .def("_sub", py::overload_cast<const Arr&>(&Arr::_sub))
            .def("_mul", py::overload_cast<const Arr&>(&Arr::_mul))
            .def("_div", py::overload_cast<const Arr&>(&Arr::_div))
            .def("_add", py::overload_cast<T>(&Arr::_add))
            .def("_sub", py::overload_cast<T>(&Arr::_sub))
            .def("_mul", py::overload_cast<T>(&Arr::_mul))
            .def("_div", py::overload_cast<T>(&Arr::_div))
            .def("_neg", &Arr::_neg)
            .def("_matmul", &Arr::_matmul)
            .def("_dot", &Arr::_dot)
            .def("_cross", &Arr::_cross);
    }
    cls.attr("__cthreads_internal__") = true;
}

inline void bind_linalg(py::module_& parent) {
    py::module_ m = parent.def_submodule("linalg", "ND arrays (C++ linalg::Array)");
    m.attr("__cthreads_internal__") = true;

    auto shape_cls = py::class_<cthreads::linalg::Shape>(m, "Shape");
    shape_cls
        .def(py::init<const std::vector<size_t>&>(), py::arg("dims"))
        .def(py::init<size_t>(), py::arg("dim"))
        .def("__len__", &cthreads::linalg::Shape::size)
        .def("__getitem__", [](const cthreads::linalg::Shape& s, size_t i) {
            if (i >= s.ndim()) {
                throw py::index_error("Shape index out of range");
            }
            return s[i];
        })
        .def("ndim", &cthreads::linalg::Shape::ndim)
        .def("numel", &cthreads::linalg::Shape::numel)
        .def("strides", [](const cthreads::linalg::Shape& s) {
            return shape_dims(s.strides());
        })
        .def("__eq__", &cthreads::linalg::Shape::operator==)
        .def("__repr__", [](const cthreads::linalg::Shape& s) {
            std::ostringstream os;
            os << "Shape([";
            for (size_t i = 0; i < s.ndim(); ++i) {
                if (i) {
                    os << ", ";
                }
                os << s[i];
            }
            os << "])";
            return os.str();
        });
    shape_cls.attr("__cthreads_internal__") = true;

    auto slice_cls = py::class_<cthreads::linalg::Slice>(m, "Slice");
    slice_cls
        .def(py::init<>())
        .def(py::init<size_t>(), py::arg("stop"))
        .def(py::init<size_t, size_t, size_t>(),
             py::arg("start"), py::arg("stop"), py::arg("step") = 1)
        .def_readwrite("start", &cthreads::linalg::Slice::start)
        .def_readwrite("stop", &cthreads::linalg::Slice::stop)
        .def_readwrite("step", &cthreads::linalg::Slice::step)
        .def("__repr__", [](const cthreads::linalg::Slice& s) {
            std::ostringstream os;
            os << "Slice(" << s.start << ", ";
            if (s.stop == cthreads::linalg::Slice::npos) {
                os << "None";
            } else {
                os << s.stop;
            }
            os << ", " << s.step << ")";
            return os.str();
        });
    slice_cls.attr("__cthreads_internal__") = true;

    bind_array<uint8_t>(m, "ArrayBool");
    bind_array<float>(m, "ArrayF32");
    bind_array<double>(m, "ArrayF64");
    bind_array<int>(m, "ArrayI32");

    // cthreads.linalg.from_numpy(x): picks the array class from x.dtype so the user never has to.
    // Only lossless mappings are done automatically, anything else is refused with a hint.
    m.def(
        "from_numpy",
        [m](py::object obj) {
            require_numpy(); // friendly error if numpy is missing
            py::array arr = py::array::ensure(obj); // accepts ndarray, lists, anything array-like
            if (!arr) {
                throw py::type_error("from_numpy: input is not array-like");
            }
            const char kind = arr.dtype().kind(); // numpy kind code: b, i, u, f, ...
            const py::ssize_t size = arr.dtype().itemsize(); // bytes per element
            const char* cls = nullptr;
            if (kind == 'b') {
                cls = "ArrayBool";
            } else if (kind == 'f' && size <= 4) {
                cls = "ArrayF32"; // float16 / float32
            } else if (kind == 'f' && size == 8) {
                cls = "ArrayF64";
            } else if ((kind == 'i' && size <= 4) || (kind == 'u' && size <= 2)) {
                cls = "ArrayI32"; // int8/16/32 and uint8/16 all fit into int32
            } else {
                throw py::type_error(
                    "from_numpy: dtype " + std::string(py::str(arr.dtype())) +
                    " has no lossless cthreads type (supported: bool, int8-32, uint8-16, "
                    "float16-64). Convert first, e.g. x.astype('float32')"
                );
            }
            return m.attr(cls).attr("from_numpy")(arr); // reuse the per-class converter
        },
        py::arg("array"),
        "Convert a NumPy array to the matching cthreads array class (always copies)."
    );
}
