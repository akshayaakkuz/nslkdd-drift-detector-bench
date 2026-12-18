import io

import numpy as np
import pandas as pd
import pytest

from driftbench.data import FLAGS, PROTOCOLS, encode

ROWS = (
    "0,tcp,ftp_data,SF,491,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,0.00,0.00,0.00,"
    "0.00,1.00,0.00,0.00,150,25,0.17,0.03,0.17,0.00,0.00,0.00,0.05,0.00,normal,20\n"
    "0,tcp,private,S0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,123,6,1.00,1.00,0.00,"
    "0.00,0.05,0.07,0.00,255,26,0.10,0.05,0.00,0.00,1.00,1.00,0.00,0.00,neptune,19\n"
)


def frame():
    return pd.read_csv(io.StringIO(ROWS), header=None)


def test_encode_shape_and_labels():
    x, y = encode(frame())
    assert x.shape == (2, 38 + len(PROTOCOLS) + len(FLAGS))
    assert y.tolist() == [0, 1]
    assert np.isfinite(x).all()


def test_one_hot_and_log_scaling():
    x, _ = encode(frame())
    proto = x[:, 38:41]
    flags = x[:, 41:]
    assert proto.tolist() == [[0, 1, 0], [0, 1, 0]]
    assert flags[0, FLAGS.index("SF")] == 1 and flags[1, FLAGS.index("S0")] == 1
    assert flags.sum(axis=1).tolist() == [1, 1]
    assert x[0, 1] == pytest.approx(np.log1p(491))  # src_bytes


def test_encode_rejects_wrong_width():
    with pytest.raises(ValueError):
        encode(frame().iloc[:, :10])
