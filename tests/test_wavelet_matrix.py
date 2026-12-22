import pytest

from wavelet_matrix import WaveletMatrix

VALUES = [5, 4, 5, 5, 2, 1, 5, 6, 1, 3, 5, 0]


@pytest.fixture(params=[False, True], ids=["memory", "disk"])
def on_disk(request: pytest.FixtureRequest) -> bool:
    return request.param


@pytest.fixture()
def large_shift(on_disk: bool) -> int:
    # Disk-backed storage supports values up to u128.
    return 100 if on_disk else 500


@pytest.fixture()
def wm_small(on_disk: bool) -> WaveletMatrix:
    return WaveletMatrix(VALUES, on_disk=on_disk)


@pytest.fixture()
def wm_large(on_disk: bool, large_shift: int) -> WaveletMatrix:
    return WaveletMatrix([value << large_shift for value in VALUES], on_disk=on_disk)


def test_on_disk_is_keyword_only() -> None:
    with pytest.raises(TypeError, match="positional argument"):
        WaveletMatrix([1], True)  # type: ignore[call-arg]


def test_large_construction() -> None:
    data = [1 << 500, 2 << 500, 3 << 500, 4 << 500, 5 << 500]
    assert WaveletMatrix(data).values() == data
    with pytest.raises(
        OverflowError,
        match="Values must be u128 or smaller for on-disk WaveletMatrix",
    ):
        WaveletMatrix(data, on_disk=True)


def test_empty(on_disk: bool) -> None:
    """Test WaveletMatrix with empty data"""
    wv_empty = WaveletMatrix([], on_disk=on_disk)

    assert len(wv_empty) == 0
    assert wv_empty.values() == []
    with pytest.raises(IndexError, match="index out of bounds"):
        wv_empty.access(0)
    assert wv_empty.rank(1, 0) == 0
    with pytest.raises(ValueError, match="kth must be greater than 0"):
        wv_empty.select(1, 0)
    with pytest.raises(ValueError, match="kth must be greater than 0"):
        wv_empty.quantile(0, 0, 0)
    with pytest.raises(ValueError, match="k is larger than the range size"):
        wv_empty.topk(0, 0, 1)
    assert wv_empty.range_sum(0, 0) == 0
    assert wv_empty.range_intersection(0, 0, 0, 0) == []
    assert wv_empty.range_freq(0, 0) == 0
    assert wv_empty.range_list(0, 0) == []
    assert wv_empty.range_maxk(0, 0) == []
    assert wv_empty.range_mink(0, 0) == []
    assert wv_empty.prev_value(0, 0) is None
    assert wv_empty.next_value(0, 0) is None


def test_all_zero(on_disk: bool) -> None:
    """Test WaveletMatrix with all zero elements"""
    wv_all_zero = WaveletMatrix([0] * 128, on_disk=on_disk)

    assert len(wv_all_zero) == 128
    assert wv_all_zero.values() == [0] * 128
    assert wv_all_zero.rank(0, 1) == 1
    assert wv_all_zero.select(0, 1) == 0
    assert wv_all_zero.quantile(0, 10, 1) == 0
    assert wv_all_zero.topk(0, 10, 1) == [{"value": 0, "count": 10}]
    assert wv_all_zero.range_sum(0, 10) == 0
    assert wv_all_zero.range_intersection(0, 10, 5, 15) == [
        {"value": 0, "count1": 10, "count2": 10}
    ]
    assert wv_all_zero.range_freq(0, 10) == 10
    assert wv_all_zero.range_list(0, 10) == [{"value": 0, "count": 10}]
    assert wv_all_zero.range_maxk(0, 10, 1) == [{"value": 0, "count": 10}]
    assert wv_all_zero.range_mink(0, 10, 1) == [{"value": 0, "count": 10}]
    assert wv_all_zero.prev_value(0, 10) == 0
    assert wv_all_zero.next_value(0, 10) == 0


def test_values(wm_small, wm_large, large_shift):
    """Test values method"""
    assert wm_small.values() == VALUES
    assert wm_large.values() == [value << large_shift for value in VALUES]


def test_access(wm_small, wm_large, large_shift):
    """Test access method"""
    assert wm_small.access(6) == 5
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.access(12)

    assert wm_large.access(6) == 5 << large_shift
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.access(12)


def test_rank(wm_small, wm_large, large_shift):
    """Test rank method"""
    assert wm_small.rank(5, 8) == 4
    assert wm_small.rank(10, 8) == 0
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.rank(5, 13)

    assert wm_large.rank(5 << large_shift, 8) == 4
    assert wm_large.rank(10 << large_shift, 8) == 0
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.rank(5 << large_shift, 13)


def test_select(wm_small, wm_large, large_shift):
    """Test select method"""
    assert wm_small.select(5, 4) == 6
    assert wm_small.select(5, 6) is None

    assert wm_large.select(5 << large_shift, 4) == 6
    assert wm_large.select(5 << large_shift, 6) is None


def test_quantile(wm_small, wm_large, large_shift):
    """Test quantile method"""
    assert wm_small.quantile(2, 12, 8) == 5
    with pytest.raises(ValueError, match="kth is larger than the range size"):
        wm_small.quantile(2, 12, 13)

    assert wm_large.quantile(2, 12, 8) == 5 << large_shift
    with pytest.raises(ValueError, match="kth is larger than the range size"):
        wm_large.quantile(2, 12, 13)


def test_topk(wm_small, wm_large, large_shift):
    """Test topk method"""
    assert wm_small.topk(1, 10, 2) == [{"value": 5, "count": 3}, {"value": 1, "count": 2}]
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.topk(1, 13, 20)

    assert wm_large.topk(1, 10, 2) == [
        {"value": 5 << large_shift, "count": 3},
        {"value": 1 << large_shift, "count": 2},
    ]
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.topk(1, 13, 20)


def test_range_sum(wm_small, wm_large, large_shift):
    """Test range_sum method"""
    assert wm_small.range_sum(2, 8) == 24
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.range_sum(1, 13)

    assert wm_large.range_sum(2, 8) == 24 << large_shift
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.range_sum(1, 13)


def test_range_intersection(wm_small, wm_large, large_shift):
    """Test range_intersection method"""
    assert wm_small.range_intersection(0, 6, 6, 11) == [
        {"value": 1, "count1": 1, "count2": 1},
        {"value": 5, "count1": 3, "count2": 2},
    ]
    with pytest.raises(IndexError, match="end2 index out of bounds"):
        wm_small.range_intersection(0, 6, 4, 13)

    assert wm_large.range_intersection(0, 6, 6, 11) == [
        {"value": 1 << large_shift, "count1": 1, "count2": 1},
        {"value": 5 << large_shift, "count1": 3, "count2": 2},
    ]
    with pytest.raises(IndexError, match="end2 index out of bounds"):
        wm_large.range_intersection(0, 6, 4, 13)


def test_range_freq(wm_small, wm_large, large_shift):
    """Test range_freq method"""
    assert wm_small.range_freq(1, 9, 4, 6) == 4
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.range_freq(0, 13, 2, 5)

    assert wm_large.range_freq(1, 9, 4 << large_shift, 6 << large_shift) == 4
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.range_freq(0, 13, 2 << large_shift, 5 << large_shift)


def test_range_list(wm_small, wm_large, large_shift):
    """Test range_list method"""
    assert wm_small.range_list(1, 9, 4, 6) == [
        {"value": 4, "count": 1},
        {"value": 5, "count": 3},
    ]
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.range_list(0, 13, 0, 5)

    assert wm_large.range_list(1, 9, 4 << large_shift, 6 << large_shift) == [
        {"value": 4 << large_shift, "count": 1},
        {"value": 5 << large_shift, "count": 3},
    ]
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.range_list(0, 13, 0, 5 << large_shift)


def test_range_maxk(wm_small, wm_large, large_shift):
    """Test range_maxk method"""
    assert wm_small.range_maxk(1, 9, 2) == [
        {"value": 6, "count": 1},
        {"value": 5, "count": 3},
    ]
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.range_maxk(0, 13, 20)

    assert wm_large.range_maxk(1, 9, 2) == [
        {"value": 6 << large_shift, "count": 1},
        {"value": 5 << large_shift, "count": 3},
    ]
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.range_maxk(0, 13, 20)


def test_range_mink(wm_small, wm_large, large_shift):
    """Test range_mink method"""
    assert wm_small.range_mink(1, 9, 2) == [
        {"value": 1, "count": 2},
        {"value": 2, "count": 1},
    ]
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.range_mink(0, 13, 20)

    assert wm_large.range_mink(1, 9, 2) == [
        {"value": 1 << large_shift, "count": 2},
        {"value": 2 << large_shift, "count": 1},
    ]
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.range_mink(0, 13, 20)


def test_prev_value(wm_small, wm_large, large_shift):
    """Test prev_value method"""
    assert wm_small.prev_value(1, 9, 7) == 6
    assert wm_small.prev_value(1, 10, 1) is None
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.prev_value(0, 13)

    assert wm_large.prev_value(1, 9, 7 << large_shift) == 6 << large_shift
    assert wm_large.prev_value(1, 10, 1 << large_shift) is None
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.prev_value(0, 13)


def test_next_value(wm_small, wm_large, large_shift):
    """Test next_value method"""
    assert wm_small.next_value(1, 9, 3) == 4
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_small.next_value(0, 13)

    assert wm_large.next_value(1, 9, 3 << large_shift) == 4 << large_shift
    with pytest.raises(IndexError, match="index out of bounds"):
        wm_large.next_value(0, 13)
