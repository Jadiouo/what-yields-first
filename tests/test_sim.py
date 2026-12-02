import numpy as np

from mrdc.comm import CommChannel, IdealChannel
from mrdc.controllers.base import Controller
from mrdc.graph import disk_graph
from mrdc.sim import Simulation, random_positions


class Const(Controller):
    def __init__(self, u):
        self.u = np.asarray(u, float)

    def compute(self, self_id, self_state, neighbor_msgs, t):
        return self.u


def graph(p):
    return disk_graph(p, 100.0)


def test_zero_control_keeps_state():
    x0 = random_positions(6, 5.0, seed=1)
    traj = Simulation(x0, lambda i: Const([0, 0]), graph, dt=0.1).run(20)
    assert traj.states.shape == (21, 6, 2) and traj.actions.shape == (20, 6, 2)
    np.testing.assert_array_equal(traj.states[-1], x0)


def test_constant_velocity_integrates_exactly():
    x0 = np.zeros((3, 2))
    traj = Simulation(x0, lambda i: Const([1.0, -2.0]), graph, dt=0.05).run(40)  # T = 2 s
    np.testing.assert_allclose(traj.states[-1], np.tile([2.0, -4.0], (3, 1)))


def test_speed_saturation_keeps_direction():
    traj = Simulation(np.zeros((1, 2)), lambda i: Const([3.0, 4.0]), graph, dt=1.0, v_max=1.0).run(1)
    np.testing.assert_allclose(traj.actions[0, 0], [0.6, 0.8])  # |u| = 1, same direction
    np.testing.assert_allclose(traj.states[-1, 0], [0.6, 0.8])


class RandomWalk(Controller):
    """Uses only messages + time, plus randomness injected through the channel's rng."""

    def compute(self, self_id, self_state, neighbor_msgs, t):
        return -self_state + (neighbor_msgs[0].state if neighbor_msgs else 0)


class NoisyChannel(IdealChannel):
    """Adds noise from the sim's seeded rng -> checks seed plumbing end to end."""

    def reset(self, n, rng):
        self.rng = rng

    def receive(self, t, receivers, adjacency, states, u_prev):
        out = super().receive(t, receivers, adjacency, states, u_prev)
        for inbox in out:
            for m in inbox:
                m.state[:] += self.rng.normal(0, 0.1, 2)
        return out


def run(seed):
    x0 = random_positions(5, 5.0, seed=3)
    return Simulation(x0, lambda i: RandomWalk(), graph, channel=NoisyChannel(), seed=seed).run(30).states


def test_seed_reproducible_and_different_seeds_differ():
    np.testing.assert_array_equal(run(7), run(7))
    assert not np.allclose(run(7), run(8))


def test_controller_sees_only_neighbours_in_graph():
    seen = {}

    class Spy(Controller):
        def compute(self, self_id, self_state, neighbor_msgs, t):
            seen[self_id] = sorted(m.id for m in neighbor_msgs)
            return np.zeros(2)

    x0 = np.array([[0, 0], [1, 0], [10, 0]], float)
    Simulation(x0, lambda i: Spy(), lambda p: disk_graph(p, 2.0)).step()
    assert seen == {0: [1], 1: [0], 2: []}


def test_each_robot_gets_its_own_controller_instance():
    class Counter(Controller):
        def __init__(self):
            self.calls = 0

        def compute(self, self_id, self_state, neighbor_msgs, t):
            self.calls += 1
            return np.zeros(2)

    sim = Simulation(np.zeros((3, 2)), lambda i: Counter(), graph)
    sim.run(4)
    assert len({id(c) for c in sim.controllers}) == 3
    assert [c.calls for c in sim.controllers] == [4, 4, 4]


def test_shared_single_instance_is_rejected():
    import pytest

    with pytest.raises(TypeError):
        Simulation(np.zeros((2, 2)), Const([0, 0]), graph)
