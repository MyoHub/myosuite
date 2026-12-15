# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any
import unittest

import numpy as np


def dict_numpify(data: dict, u_res=np.uint8, i_res=np.int8, f_res=np.float16) -> dict:
    """
    Convert all data to numpy using specified resolution
    data:   Input dict
    i_res:  int resolution: Skip if none
    f_res:  float resolution: Skip if none
    """
    out = {}
    for key, val in data.items():
        # non iteratables
        if np.isscalar(val):
            if isinstance(val, (bool, np.bool_)):
                val = np.array([val], dtype=np.bool_)
            elif isinstance(val, (np.unsignedinteger,)):
                val = np.array([val], dtype=u_res)
            elif isinstance(val, (int, np.signedinteger)):
                val = np.array([val], dtype=i_res)
            elif isinstance(val, (float, np.floating)):
                val = np.array([val], dtype=f_res)
            elif isinstance(val, str):
                val = [val]

        # numpy
        elif isinstance(val, np.ndarray):
            if np.issubdtype(val.dtype, np.unsignedinteger) and u_res:
                val = val.astype(u_res, copy=False)
            elif np.issubdtype(val.dtype, np.signedinteger) and i_res:
                val = val.astype(i_res, copy=False)
            elif np.issubdtype(val.dtype, np.floating) and f_res:
                val = val.astype(f_res, copy=False)
            elif val.dtype == np.dtype("O"):
                if val.size == 0 or all(
                    x is None or isinstance(x, (int, float, np.number))
                    for x in val.flat
                ):
                    val = np.array(
                        [np.nan if x is None else x for x in val.flat],
                        dtype=f_res or np.float16,
                    ).reshape(val.shape)

        # dict
        elif isinstance(val, dict):
            val = dict_numpify(val, u_res=u_res, i_res=i_res, f_res=f_res)

        # lists/ tuples
        elif "__len__" in dir(val) and len(val) > 0:
            if isinstance(val[0], (bool, np.bool_)):
                val = np.array(val, dtype=np.bool_)
            elif isinstance(val[0], (int, np.integer)):
                val = np.array(val, dtype=i_res)
            elif isinstance(val[0], (float, np.floating)):
                val = np.array(val, dtype=f_res)
            elif not isinstance(val[0], str):
                val = np.array(val)  # let numpy handle it for nested stuctures

        out[key] = val
    return out


def print_dtype(data: dict, name: str = "", delimiter: str = "/") -> None:
    """
    Print dtype of the provided dict
    """
    for key, val in data.items():
        flat_key = key if name == "" else name + delimiter + key

        if isinstance(val, dict):
            print_dtype(data=val, name=flat_key)
        elif "__len__" in dir(val):
            print(flat_key, ":", type(val), "::", type(val[0]))
        else:
            print(flat_key, ":", type(val))


def flatten_dict(data: dict, name: str = "", delimiter: str = "/") -> dict:
    """
    Flatten a dict with keys seperated by the delimiter
    """
    flat_dict = {}

    if not isinstance(data, dict):
        return data

    for key, val in data.items():
        flat_key = key if name == "" else name + delimiter + key
        if isinstance(val, dict):
            flat_dict.update(flatten_dict(data=val, name=flat_key))
        else:
            flat_dict[flat_key] = val
    return flat_dict


def assert_nested_close(
    prm1: Any, prm2: Any, atol: float = 1e-5, rtol: float = 1e-8
) -> bool:
    """Assert nested dicts, sequences, sets, strings, and NumPy arrays match within tolerance.

    Args:
        prm1: First nested value (e.g. ``obs`` or ``info`` before ``pickle``).
        prm2: Second nested value (e.g. ``obs`` or ``info`` after ``pickle``).
        atol: Absolute tolerance for numeric comparisons.
        rtol: Relative tolerance for numeric comparisons.

    Returns:
        ``True`` when all leaves match.
    """
    if prm1 is None and prm2 is None:
        return True
    if isinstance(prm1, dict) and isinstance(prm2, dict):
        assert set(prm1.keys()) == set(prm2.keys()), (
            set(prm1.keys()),
            set(prm2.keys()),
        )
        for key in prm1:
            assert_nested_close(prm1[key], prm2[key], atol=atol, rtol=rtol)
        return True
    if isinstance(prm1, (set, frozenset, str)) or isinstance(
        prm2, (set, frozenset, str)
    ):
        assert prm1 == prm2, (prm1, prm2)
        return True
    if isinstance(prm1, (list, tuple)) and isinstance(prm2, (list, tuple)):
        assert len(prm1) == len(prm2), (len(prm1), len(prm2))
        for p1, p2 in zip(prm1, prm2):
            assert_nested_close(p1, p2, atol=atol, rtol=rtol)
        return True
    if isinstance(prm1, np.ndarray) or isinstance(prm2, np.ndarray):
        arr1, arr2 = np.asarray(prm1), np.asarray(prm2)
        if np.issubdtype(arr1.dtype, np.number) and np.issubdtype(
            arr2.dtype, np.number
        ):
            np.testing.assert_allclose(arr1, arr2, atol=atol, rtol=rtol)
        else:
            assert np.array_equal(arr1, arr2), (arr1, arr2)
        return True
    np.testing.assert_allclose(prm1, prm2, atol=atol, rtol=rtol)
    return True


def demo_dict_util():
    data = {
        "none": None,
        "bool": True,
        "int": 1,
        "float": 1.0,
        "bool_list": [False, True],
        "int_list": [1, 2, 3],
        "float_list": [1.0, 2.0, 3.0],
        "bool_tuple": (False, True),
        "int_tuple": (1, 2, 3),
        "float_tuple": (1.0, 2.0, 3.0),
        "bool_np": np.array([0, 1], dtype=np.bool_),
        "u08_np": np.array([0, 1, 3], dtype=np.uint8),
        "u16_np": np.array([0, 1, 3], dtype=np.uint16),
        "u32_np": np.array([0, 1, 3], dtype=np.uint32),
        "u64_np": np.array([0, 1, 3], dtype=np.uint64),
        "i08_np": np.array([0, 1, 3], dtype=np.int8),
        "i16_np": np.array([0, 1, 3], dtype=np.int16),
        "i32_np": np.array([0, 1, 3], dtype=np.int32),
        "i64_np": np.array([0, 1, 3], dtype=np.int64),
        "f16_np": np.array([0, 1, 3], dtype=np.float16),
        "f32_np": np.array([0, 1, 3], dtype=np.float32),
        "f64_np": np.array([0, 1, 3], dtype=np.float64),
        "f128_np": np.array([0, 1, 3], dtype=getattr(np, "float128", np.longdouble)),
    }
    # data['dict'] = data.copy()

    print("Original data")
    print_dtype(data)

    print("\nFlattened data")
    print_dtype(flatten_dict(data))

    print("\nNumpy-fied data")
    data = dict_numpify(data)
    print_dtype(data)


class TestMain(unittest.TestCase):
    """Check that the dictionary conversion example runs to completion."""

    def test_main(self):
        # Call your function and test its output/assertions
        self.assertEqual(demo_dict_util(), None)


if __name__ == "__main__":
    unittest.main()
