import numpy as np
import pytest

from mrdc.comm import IdealChannel
from mrdc.messages import NeighborMsg


def test_message_age():
    m = NeighborMsg(id=1, state=np.zeros(2), u_prev=np.zeros(2), stamp=0.3)
    assert m.age(1.0) == pytest.approx(0.7)


def test_ideal_channel_delivers_current_neighbour_state():
    states = np.array([[0.0, 0], [1, 0], [5, 0]])
    u = np.array([[0.0, 1], [0, 2], [0, 3]])
    adj = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=bool)
    ch = IdealChannel()
    ch.reset(3, np.random.default_rng(0))
    out = ch.deliver(2.5, states, u, adj)
    assert [m.id for m in out[0]] == [1] and [m.id for m in out[1]] == [0]
    assert out[2] == []  # isolated robot hears nothing
    m = out[0][0]
    assert m.stamp == 2.5 and m.age(2.5) == 0.0  # never stale
    np.testing.assert_array_equal(m.state, states[1])
    np.testing.assert_array_equal(m.u_prev, u[1])
    m.state[0] = 99  # mutating a message must not change the world
    assert states[1, 0] == 1
