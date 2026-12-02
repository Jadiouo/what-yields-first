"""mrdc_ros.plant (the robot's own ZOH integrator) and the aligned-grid arithmetic; no rclpy."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "mrdc_ros"))
from mrdc_ros.common import Config, build_scenario  # noqa: E402
from mrdc_ros.plant import NS, ZohPlant  # noqa: E402


def test_zoh_integration_is_exact_and_lazy():
    p = ZohPlant([1.0, 2.0], 1000 * NS, v_max=10.0)
    p.command([1.0, -1.0])
    # looking at the state twice or in small steps gives the same answer as one big step
    p.advance(1000 * NS + NS // 3)
    x = p.advance(1002 * NS)
    assert np.allclose(x, [3.0, 0.0])
    p.command([0.0, 2.0])
    assert np.allclose(p.advance(1004 * NS), [3.0, 4.0])


def test_advance_before_start_is_noop_and_backwards_ignored():
    p = ZohPlant([0.0, 0.0], 1000 * NS, v_max=1.0)
    assert np.allclose(p.advance(900 * NS), [0, 0])  # hello messages before t0
    p.command([1.0, 0.0])
    p.advance(1001 * NS)
    assert np.allclose(p.advance(1000 * NS), [1.0, 0.0])  # no time travel


def test_command_clipped_to_v_max_and_returned():
    p = ZohPlant([0.0, 0.0], 0, v_max=1.0)
    ua = p.command([3.0, 4.0])
    assert np.linalg.norm(ua) == pytest.approx(1.0) and np.allclose(ua, [0.6, 0.8])
    assert np.allclose(p.command([0.3, 0.0]), [0.3, 0.0])


def test_state_is_a_copy():
    p = ZohPlant([0.0, 0.0], 0, v_max=1.0)
    x = p.advance(NS)
    x[0] = 99.0
    assert p.x[0] == 0.0


def test_config_roundtrip_ignores_unknown_keys_and_scenario_overrides(tmp_path):
    cfg = Config(n=6, scenario="crossing", d_safe=0.3, v_max=0.5, comm_radius=2.0, phase_seed=7)
    cfg.save(tmp_path / "c.json")
    import json
    raw = json.loads((tmp_path / "c.json").read_text())
    raw["legacy_field"] = 1
    (tmp_path / "c.json").write_text(json.dumps(raw))
    c2 = Config.load(tmp_path / "c.json")
    assert (c2.d_safe, c2.v_max, c2.comm_radius, c2.phase_seed) == (0.3, 0.5, 2.0, 7)
    sc = build_scenario(c2)
    assert sc.d_safe == 0.3 and sc.v_max == 0.5 and sc.comm_radius == 2.0 and len(sc.x0) == 6


@pytest.mark.parametrize("name", ["swap", "rendezvous", "crossing", "single_through", "corridors"])
def test_all_scenarios_build_through_config(name):
    sc = build_scenario(Config(n=8, scenario=name))
    ctrl = sc.controller(0, 1.0)
    u = ctrl.compute(0, sc.x0[0], [], 0.0)
    assert np.all(np.isfinite(u)) and np.linalg.norm(u) <= sc.v_max + 1e-9


def test_closed_loop_with_plant_matches_zoh_simulation_on_a_grid():
    """Two robots, same controller as the simulator, synchronous ticks, no comm delay:
    the plant-in-the-robot loop must equal the straightforward ZOH recursion."""
    from mrdc.messages import NeighborMsg

    cfg = Config(n=2, scenario="swap", t_c=0.05)
    sc = build_scenario(cfg)
    ctrl = [sc.controller(i, 1.0) for i in range(2)]
    plants = [ZohPlant(sc.x0[i], 0, sc.v_max) for i in range(2)]
    ref = sc.x0.copy()
    for k in range(40):
        t_ns = k * 50_000_000
        xs = [p.advance(t_ns) for p in plants]
        assert np.allclose(xs, ref)
        us = []
        for i in range(2):
            j = 1 - i
            m = [NeighborMsg(j, xs[j], plants[j].u, t_ns / NS)]
            us.append(plants[i].command(ctrl[i].compute(i, xs[i], m, t_ns / NS)))
        ref = ref + np.array(us) * 0.05
