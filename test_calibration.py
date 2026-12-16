# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of calibration.py's frame-set selection and picking (no download, no model).

    env/bin/python -m pytest test_calibration.py
"""

from __future__ import annotations

import pytest

import calibration


def test_libero_tag_unchanged():
    # The tag in existing order.json files and method cache names (qvla_gates_*_1b8584b6.json): must not change.
    assert calibration.tag() == calibration.tag(name="libero") == "1b8584b6"
    assert calibration.tag(name="bucket_sort") == "ad840f30"  # real2sim sweeps' identity


def test_robocasa_groups_by_task():
    eps = [{"tasks": [t], "i": i} for i, t in enumerate("ABAB")]
    assert calibration.RoboCasa.groups(eps) == {"A": [eps[0], eps[2]], "B": [eps[1], eps[3]]}
    assert calibration.BucketSort.groups(eps) == {"all": eps}


def test_use_switches_active_set():
    try:
        calibration.use("bucket_sort")
        assert calibration.tag() == calibration.tag(name="bucket_sort") != calibration.tag(name="libero")
        assert calibration.tag(4) != calibration.tag()  # n is part of the id
    finally:
        calibration.use("libero")
    with pytest.raises(KeyError):
        calibration.use("nope")


def test_pick_deterministic_balanced_prefix():
    s = calibration.FrameSet()
    groups = {"a": [f"a{i}" for i in range(10)], "b": [f"b{i}" for i in range(10)], "c": [f"c{i}" for i in range(3)]}
    assert s.pick(groups, 9) == s.pick(groups, 9)
    six = s.pick(groups, 6)
    assert sorted(x[0] for x in six) == ["a", "a", "b", "b", "c", "c"]
    assert s.pick(groups, 9)[:6] == six
    with pytest.raises(AssertionError):
        s.pick(groups, 30)  # group c runs out
