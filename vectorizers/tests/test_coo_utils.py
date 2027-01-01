import numpy as np

from vectorizers.coo_utils import CooArray, coo_sum_duplicates


def test_coo_sum_duplicates_keeps_zero_final_key():
    coo = CooArray(
        row=np.zeros(4, dtype=np.int32),
        col=np.zeros(4, dtype=np.int32),
        val=np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float32),
        key=np.zeros(4, dtype=np.int64),
        ind=np.array([2], dtype=np.int64),
        min=np.zeros(8, dtype=np.int64),
        depth=np.zeros(1, dtype=np.int64),
    )
    coo_sum_duplicates(coo)
    assert coo.ind[0] == 1
    assert coo.val[0] == np.float32(3.0)


def test_coo_sum_duplicates_no_oob_when_full():
    coo = CooArray(
        row=np.array([0, 1], dtype=np.int32),
        col=np.array([0, 1], dtype=np.int32),
        val=np.array([1.0, 4.0], dtype=np.float32),
        key=np.array([0, 5], dtype=np.int64),
        ind=np.array([2], dtype=np.int64),
        min=np.zeros(8, dtype=np.int64),
        depth=np.zeros(1, dtype=np.int64),
    )
    coo_sum_duplicates(coo)
    assert coo.ind[0] == 2
    np.testing.assert_allclose(coo.val[:2], [1.0, 4.0])
