"""E8 analysis helpers against hand-computed answers (exact McNemar, Holm)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e8_analyze as A  # noqa: E402


def test_mcnemar_all_one_sided():
    # b=5, c=0: only X=5 of Binomial(5,.5) counts -> (1/2)^5 = 0.03125
    assert A.mcnemar_one_sided(5, 0) == 0.03125


def test_mcnemar_hand_values():
    # b=7, c=1, n=8: (C(8,7)+C(8,8)) / 256 = 9/256
    assert A.mcnemar_one_sided(7, 1) == 9 / 256
    # b=3, c=3, n=6: P(X>=3) = (20+15+6+1)/64 = 42/64
    assert A.mcnemar_one_sided(3, 3) == 42 / 64
    # wrong direction: b=0, c=5 -> P(X>=0) = 1
    assert A.mcnemar_one_sided(0, 5) == 1.0


def test_mcnemar_no_discordant_pairs_gives_one():
    a = np.array([True, False, True, False])
    t = A.mcnemar_test(a, a)
    assert (t["b"], t["c"], t["p_raw"]) == (0, 0, 1.0)


def test_mcnemar_test_counts_direction():
    a = np.array([1, 1, 1, 0, 0, 1], bool)
    b = np.array([0, 0, 0, 0, 1, 1], bool)
    t = A.mcnemar_test(a, b)
    assert t["table"] == dict(both=1, a_only=3, b_only=1, neither=1)
    assert t["p_raw"] == (4 + 1) / 16  # n=4, P(X>=3) = (4+1)/16


def test_holm_hand_example():
    # sorted p: .01, .02, .03, .04 -> thresholds .0125 .0167 .025 .05 ; adjusted .04 .06 .06 .06
    adj, rej = A.holm([0.03, 0.01, 0.04, 0.02])
    assert np.allclose(adj, [0.06, 0.04, 0.06, 0.06])
    assert rej == [False, True, False, False]


def test_holm_stops_at_first_failure():
    # .001 passes (<= .05/4); .02 > .05/3 fails; .0001 order does not matter; .03 must not pass after a failure
    adj, rej = A.holm([0.03, 0.001, 0.02, 0.5])
    assert rej == [False, True, False, False]
    assert np.allclose(adj, [0.06, 0.004, 0.06, 0.5])


def test_holm_all_pass_and_cap():
    adj, rej = A.holm([1e-5, 1e-6, 1e-7, 0.01])
    assert all(rej)
    adj2, _ = A.holm([0.6, 0.7])
    assert adj2 == [1.0, 1.0]
