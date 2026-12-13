import subprocess
import sys
import textwrap
import unittest

import cthreads

L = cthreads.linalg
# (cthreads class, numpy dtype name)
KINDS = [("ArrayF32", "float32"), ("ArrayF64", "float64"), ("ArrayI32", "int32"), ("ArrayBool", "bool")]


def run_without_numpy(code):
    # a child python where "import numpy" always fails
    blocker = "import sys; sys.modules['numpy'] = None\n"
    return subprocess.run([sys.executable, "-c", blocker + textwrap.dedent(code)],
                          capture_output=True, text=True)


class NoNumpyAtImport(unittest.TestCase):
    def test_import_does_not_load_numpy(self):
        r = subprocess.run([sys.executable, "-c",
                            "import sys, cthreads; print('numpy' in sys.modules)"],
                           capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "False", r.stderr)

    def test_helpful_error_when_missing(self):
        r = run_without_numpy("""
            import cthreads
            a = cthreads.linalg.ArrayF32([2, 2])
            for call in (a.to_numpy, lambda: cthreads.linalg.from_numpy([1.0])):
                try:
                    call()
                except ImportError as e:
                    print("OK", "cthreads[numpy]" in str(e))
        """)
        self.assertEqual(r.stdout.count("OK True"), 2, r.stderr)

    def test_everything_else_works_without_numpy(self):
        r = run_without_numpy("""
            import cthreads
            a = cthreads.linalg.ArrayF32.from_list([[1, 2], [3, 4]])
            print(a.matmul(a).to_list())
        """)
        self.assertIn("[[7.0, 10.0], [15.0, 22.0]]", r.stdout, r.stderr)


class NumpyInterop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy
        except ImportError:
            raise unittest.SkipTest("numpy not installed")
        cls.np = numpy

    def test_roundtrip_all_dtypes(self):
        np = self.np
        for cls_name, dt in KINDS:
            cls = getattr(L, cls_name)
            src = (np.arange(24).reshape(2, 3, 4) % 2).astype(dt) if dt == "bool" else np.arange(24).reshape(2, 3, 4).astype(dt)
            a = cls.from_numpy(src)
            self.assertEqual(a.shape, [2, 3, 4], cls_name)
            back = a.to_numpy()
            self.assertEqual(back.dtype, np.dtype(dt), cls_name)
            np.testing.assert_array_equal(back, src)

    def test_auto_dtype_dispatch(self):
        np = self.np
        want = {"bool": "ArrayBool", "float16": "ArrayF32", "float32": "ArrayF32",
                "float64": "ArrayF64", "int8": "ArrayI32", "int16": "ArrayI32",
                "int32": "ArrayI32", "uint8": "ArrayI32", "uint16": "ArrayI32"}
        for dt, cls in want.items():
            a = L.from_numpy(np.ones((2, 3), dtype=dt))
            self.assertIsInstance(a, getattr(L, cls), dt)
            np.testing.assert_array_equal(a.to_numpy().astype(dt), np.ones((2, 3), dtype=dt))

    def test_auto_dispatch_refuses_lossy_dtypes(self):
        np = self.np
        for dt in ("int64", "uint32", "uint64", "complex64", "float128"):
            with self.assertRaises(TypeError, msg=dt):
                L.from_numpy(np.ones(3, dtype=dt))

    def test_auto_dispatch_noncontiguous_and_lists(self):
        np = self.np
        base = np.arange(12, dtype=np.float64).reshape(3, 4)
        np.testing.assert_array_equal(L.from_numpy(base.T).to_numpy(), base.T)
        self.assertIsInstance(L.from_numpy([[1.5, 2.5]]), L.ArrayF64)

    def test_from_numpy_always_copies(self):
        np = self.np
        src = np.ones((3, 3), dtype=np.float32)
        a = L.ArrayF32.from_numpy(src)
        src[:] = 5
        self.assertEqual(a.to_list()[0][0], 1.0)

    def test_non_contiguous_inputs(self):
        np = self.np
        base = np.arange(48, dtype=np.float32).reshape(6, 8)
        for src in (base.T, base[::2, 1::3], np.asfortranarray(base), base[:, ::-1]):
            a = L.ArrayF32.from_numpy(src)
            self.assertTrue(a.is_contiguous)
            np.testing.assert_array_equal(a.to_numpy(), src)

    def test_widening_ok_narrowing_refused(self):
        np = self.np
        a = L.ArrayF64.from_numpy(np.ones(4, dtype=np.float32))   # safe
        self.assertEqual(a.shape, [4])
        with self.assertRaises(TypeError):
            L.ArrayF32.from_numpy(np.ones(4, dtype=np.float64))   # would lose precision

    def test_from_python_list_and_scalars_shapes(self):
        np = self.np
        a = L.ArrayF32.from_numpy([[1, 2], [3, 4]])               # anything array-like
        self.assertEqual(a.shape, [2, 2])

    def test_empty_and_zero_dim(self):
        np = self.np
        e = L.ArrayF32.from_numpy(np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(e.shape, [0, 3])
        self.assertEqual(e.to_numpy().shape, (0, 3))
        with self.assertRaises(ValueError):                       # 0-d: not supported by linalg
            L.ArrayF32.from_numpy(np.float32(3.0))

    def test_to_numpy_copy_is_independent(self):
        np = self.np
        a = L.ArrayF32.from_numpy(np.ones((2, 2), dtype=np.float32))
        n = a.to_numpy()                                          # copy=True
        n[:] = 9
        self.assertEqual(a.to_list()[0][0], 1.0)

    def test_zero_copy_shares_memory(self):
        np = self.np
        a = L.ArrayF32.from_numpy(np.ones((2, 2), dtype=np.float32))
        n = a.to_numpy(copy=False)
        n[0, 0] = 7
        self.assertEqual(a.to_list()[0][0], 7.0)
        self.assertFalse(n.flags["OWNDATA"])

    def test_zero_copy_outlives_the_cthreads_array(self):
        import gc
        np = self.np
        a = L.ArrayF64.from_numpy(np.arange(1000, dtype=np.float64))
        n = a.to_numpy(copy=False)
        del a
        gc.collect()
        junk = [np.random.rand(1000) for _ in range(50)]          # churn the heap
        self.assertEqual(float(n.sum()), 499500.0)
        del junk

    def test_zero_copy_of_views_keeps_strides_and_offset(self):
        np = self.np
        src = np.arange(24, dtype=np.float32).reshape(4, 6)
        a = L.ArrayF32.from_numpy(src)
        t = a.transpose()                                         # strided view
        np.testing.assert_array_equal(t.to_numpy(copy=False), src.T)
        np.testing.assert_array_equal(t.to_numpy(), src.T)
        s = a[1:3]                                                # offset view
        np.testing.assert_array_equal(s.to_numpy(copy=False), src[1:3])
        s2 = a[1:4, 2:5]
        np.testing.assert_array_equal(s2.to_numpy(copy=False), src[1:4, 2:5])

    def test_np_asarray_protocol(self):
        np = self.np
        a = L.ArrayF32.from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3))
        np.testing.assert_array_equal(np.asarray(a), np.arange(6).reshape(2, 3))
        self.assertEqual(np.asarray(a, dtype=np.float64).dtype, np.float64)
        c = np.array(a, copy=True)
        c[:] = 0
        self.assertEqual(a.to_list()[0][1], 1.0)

    def test_matmul_matches_numpy(self):
        np = self.np
        rng = np.random.default_rng(0)
        x = rng.standard_normal((37, 53)).astype(np.float32)
        y = rng.standard_normal((53, 41)).astype(np.float32)
        out = L.ArrayF32.from_numpy(x).matmul(L.ArrayF32.from_numpy(y)).to_numpy()
        np.testing.assert_allclose(out, x @ y, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()