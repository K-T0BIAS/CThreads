"""Indexing: getitem / setitem, slices, negatives, views, errors."""

from __future__ import annotations

from copy import deepcopy

import pytest

from cthreads import linalg

from unit.linalg.helpers import ARRAY_PARAMS, assert_close, cast, filled


# --- single elements ---------------------------------------------------------


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_scalar_index_1d(Array):
    a, data = filled(Array, [4])
    assert a[0] == data[0]
    assert a[3] == data[3]
    assert a[-1] == data[3]
    assert a[-4] == data[0]


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_scalar_index_1d_oob(Array):
    a, _ = filled(Array, [4])
    with pytest.raises(IndexError):
        _ = a[4]
    with pytest.raises(IndexError):
        _ = a[-5]


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_full_index_returns_number(Array):
    a, _ = filled(Array, [2, 3])
    assert isinstance(a[1, 2], (int, float))


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_setitem_1d(Array):
    a, _ = filled(Array, [3])
    a[1] = cast(Array, 99)
    assert a[1] == cast(Array, 99)
    a[-1] = cast(Array, 7)
    assert a[2] == cast(Array, 7)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_tuple_index_2d(Array):
    a, data = filled(Array, [2, 3])
    assert a[0, 0] == data[0][0]
    assert a[0, 2] == data[0][2]
    assert a[1, 1] == data[1][1]
    assert a[-1, -1] == data[1][2]


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_list_index_key(Array):
    # a list key behaves like a tuple here (differs from NumPy)
    a, data = filled(Array, [2, 3])
    assert a[[0, 2]] == data[0][2]


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_setitem_2d(Array):
    a, _ = filled(Array, [2, 3])
    a[1, 0] = cast(Array, 42)
    assert a[1, 0] == cast(Array, 42)
    a[-1, -1] = cast(Array, 8)
    assert a[1, 2] == cast(Array, 8)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_tuple_index_3d(Array):
    a, data = filled(Array, [2, 3, 4])
    assert a[1, 2, 3] == data[1][2][3]
    a[0, 1, 2] = cast(Array, 50)
    assert a[0, 1, 2] == cast(Array, 50)


# --- views and slices --------------------------------------------------------


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_row_index_squeezes(Array):
    a, data = filled(Array, [2, 3])
    row = a[1]
    assert row.shape == [3]
    assert_close(row, data[1], Array)
    row2 = a[-2]
    assert_close(row2, data[0], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_mixed_int_slice_squeezes(Array):
    a, data = filled(Array, [2, 3, 4])
    plane = a[1, :, :]
    assert plane.shape == [3, 4]
    assert_close(plane, data[1], Array)
    col = a[:, 1]
    assert col.shape == [2, 4]
    assert_close(col, [data[0][1], data[1][1]], Array)
    vec = a[0, :, 2]
    assert vec.shape == [3]
    assert_close(vec, [data[0][i][2] for i in range(3)], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_full_slice_is_view(Array):
    a, data = filled(Array, [2, 3])
    b = a[:]
    assert b.shape == [2, 3]
    assert_close(b, data, Array)
    b[0, 0] = cast(Array, 99)
    assert a[0, 0] == cast(Array, 99)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_empty_tuple_is_full_view(Array):
    a, data = filled(Array, [2, 3])
    b = a[()]
    assert b.shape == [2, 3]
    assert_close(b, data, Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_chained_views_write_through(Array):
    a, _ = filled(Array, [3, 4])
    a[1:][0][2:][0] = cast(Array, 99)
    assert a[1, 2] == cast(Array, 99)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_index_into_transpose(Array):
    a, data = filled(Array, [2, 3])
    col = a.transpose()[1]
    assert col.shape == [2]
    assert_close(col, [data[0][1], data[1][1]], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_row_slice_contiguous(Array):
    a, data = filled(Array, [3, 4])
    rows = a[1:3]
    assert rows.shape == [2, 4]
    assert rows.is_contiguous() is True
    assert_close(rows, data[1:3], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_column_slice_strided(Array):
    a, data = filled(Array, [3, 4])
    cols = a[:, 0:4:2]
    assert cols.shape == [3, 2]
    assert cols.is_contiguous() is False
    expected = [[data[i][0], data[i][2]] for i in range(3)]
    assert_close(cols, expected, Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
@pytest.mark.parametrize(
    "key",
    [
        slice(1, 7, 2),
        slice(-3, -1),
        slice(None, -1),
        slice(1, 100),
        slice(-100, 2),
        slice(None, None, 10),
    ],
)
def test_forward_slices_match_list(Array, key):
    a, data = filled(Array, [8])
    b = a[key]
    assert b.shape == [len(data[key])]
    assert_close(b, data[key], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_empty_slice(Array):
    a, _ = filled(Array, [4])
    b = a[2:2]
    assert b.shape == [0]
    assert b.to_list() == []


# --- negative steps ----------------------------------------------------------


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
@pytest.mark.parametrize(
    "key",
    [
        slice(None, None, -1),
        slice(None, None, -2),
        slice(4, 0, -1),
        slice(-1, None, -3),
        slice(100, None, -1),
        slice(None, -100, -1),
        slice(None, None, -10),
    ],
)
def test_negative_step_matches_list(Array, key):
    a, data = filled(Array, [6])
    b = a[key]
    assert b.shape == [len(data[key])]
    assert_close(b, data[key], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
@pytest.mark.parametrize("key", [slice(1, 3, -1), slice(-100, None, -1)])
def test_negative_step_empty(Array, key):
    a, _ = filled(Array, [4])
    assert a[key].to_list() == []


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_negative_step_2d(Array):
    a, data = filled(Array, [2, 3])
    b = a[::-1, ::-1]
    assert b.is_contiguous() is False
    assert_close(b, [row[::-1] for row in data[::-1]], Array)
    assert b[0, 0] == data[1][2]


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_reversed_view_writes_through(Array):
    a, _ = filled(Array, [4])
    a[::-1][0] = cast(Array, 99)
    assert a[3] == cast(Array, 99)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_reversed_view_contiguous_copy(Array):
    a, data = filled(Array, [2, 3])
    c = a[::-1].contiguous()
    assert c.is_contiguous() is True
    assert_close(c, data[::-1], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_zero_step_rejected(Array):
    a, _ = filled(Array, [4])
    with pytest.raises(RuntimeError, match="step"):
        _ = a[::0]


# --- ellipsis and new axis ---------------------------------------------------


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_ellipsis(Array):
    a, data = filled(Array, [2, 3, 4])
    assert a[...].shape == [2, 3, 4]
    assert a[1, ...].shape == [3, 4]
    last = a[..., 1]
    assert last.shape == [2, 3]
    assert_close(last, [[row[1] for row in plane] for plane in data], Array)
    mid = a[1, ..., 2]
    assert mid.shape == [3]
    assert_close(mid, [row[2] for row in data[1]], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_new_axis(Array):
    a, data = filled(Array, [2, 3])
    assert a[None].shape == [1, 2, 3]
    assert a[:, None].shape == [2, 1, 3]
    assert a[..., None].shape == [2, 3, 1]
    row = a[None, 0]
    assert row.shape == [1, 3]
    assert_close(row, [data[0]], Array)


# --- assignment --------------------------------------------------------------


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_fill_row(Array):
    a, data = filled(Array, [2, 3])
    a[0] = cast(Array, 5)
    assert_close(a, [[cast(Array, 5)] * 3, data[1]], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_fill_column(Array):
    a, data = filled(Array, [2, 3])
    a[:, 1] = cast(Array, 5)
    expected = deepcopy(data)
    for row in expected:
        row[1] = cast(Array, 5)
    assert_close(a, expected, Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_fill_block(Array):
    a, data = filled(Array, [3, 3])
    a[1:, 1:] = cast(Array, 5)
    expected = deepcopy(data)
    for i in (1, 2):
        for j in (1, 2):
            expected[i][j] = cast(Array, 5)
    assert_close(a, expected, Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_fill_all_with_ellipsis(Array):
    a, _ = filled(Array, [2, 3])
    a[...] = cast(Array, 5)
    assert_close(a, [[cast(Array, 5)] * 3] * 2, Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_copy_row(Array):
    a, data = filled(Array, [2, 3])
    a[0] = a[1]
    assert_close(a, [data[1], data[1]], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_copy_strided_column(Array):
    a, data = filled(Array, [2, 3])
    a[:, 0] = a[:, 2]
    expected = deepcopy(data)
    for row in expected:
        row[0] = row[2]
    assert_close(a, expected, Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_assign_is_a_copy(Array):
    a, data = filled(Array, [2, 3])
    a[0] = a[1]
    a[1] = cast(Array, 99)
    assert_close(a[0], data[1], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_overlapping_shift(Array):
    a, data = filled(Array, [5])
    a[1:] = a[:-1]
    assert_close(a, [data[0]] + data[:-1], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_overlapping_reverse(Array):
    a, data = filled(Array, [5])
    a[:] = a[::-1]
    assert_close(a, data[::-1], Array)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_assign_shape_mismatch(Array):
    a, data = filled(Array, [2, 3])
    with pytest.raises(ValueError, match="Shape mismatch"):
        a[0] = a[:, 0]
    assert_close(a, data, Array)


# --- iteration ---------------------------------------------------------------


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_iteration(Array):
    a, data = filled(Array, [4])
    assert list(a) == data
    b, rows = filled(Array, [2, 3])
    got = list(b)
    assert len(got) == 2
    for view, row in zip(got, rows):
        assert_close(view, row, Array)


# --- errors ------------------------------------------------------------------


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_too_many_indices(Array):
    a, _ = filled(Array, [2, 3])
    with pytest.raises(IndexError, match="too many indices"):
        _ = a[:, :, :]
    with pytest.raises(IndexError, match="too many indices"):
        a[0, 0, 0] = cast(Array, 1)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_two_ellipses_rejected(Array):
    a, _ = filled(Array, [2, 3])
    with pytest.raises(IndexError):
        _ = a[..., ...]


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_bad_index_type(Array):
    a, _ = filled(Array, [2, 3])
    with pytest.raises(TypeError):
        _ = a["x"]
    with pytest.raises(TypeError):
        _ = a[1.5]
    with pytest.raises(TypeError):
        _ = a[0, (1,)]


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_index_oob_2d(Array):
    a, _ = filled(Array, [2, 3])
    with pytest.raises(IndexError):
        _ = a[2, 0]
    with pytest.raises(IndexError):
        _ = a[0, 3]
    with pytest.raises(IndexError):
        a[0, 3] = cast(Array, 1)
    with pytest.raises(IndexError):
        a[2] = cast(Array, 1)


@pytest.mark.parametrize("Array", ARRAY_PARAMS)
def test_cpp_slice_object_not_valid_key(Array):
    a, _ = filled(Array, [4])
    with pytest.raises(TypeError):
        _ = a[linalg.Slice(2)]