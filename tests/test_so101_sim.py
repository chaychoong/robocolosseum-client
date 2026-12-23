import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from colosseum_client import RobotClientConfig, make_robot
from colosseum_client.robots import so101

ROOT = Path(__file__).parents[1]


@pytest.fixture
def sim(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    monkeypatch.setattr(so101, '_open_follower', so101._open_follower)  # restored after install()
    monkeypatch.setattr(so101.time, 'sleep', lambda _: None)
    import so101_sim
    yield so101_sim
    sys.modules.pop('so101_sim', None)


@pytest.fixture
def config():
    return RobotClientConfig.from_yaml(ROOT / 'configs/robot.so101-sim.yaml.example')


class Env:
    """A scene whose arm reaches every target at once."""
    opened = []

    def __init__(self, cameras, **_):
        self.cameras, self.targets, self.closed = cameras, [], 0
        Env.opened.append(self)

    def observe(self, position):
        views = {'front': 1, 'top': 2, 'wrist_cam': 3}
        return {'agent_pos': np.asarray(position, np.float32),
                'pixels': {role: np.full((480, 640, 3), views[view], np.uint8) for role, view in self.cameras.items()}}

    def reset(self, seed):
        self.seed = seed
        return self.observe([0, -90, 90, 70, -90, 5]), {}

    def step(self, target):
        self.targets.append(target.tolist())
        return self.observe(target), 0., False, False, {'is_success': target[0] < 1}

    def close(self):
        self.closed += 1


@pytest.fixture
def scene():
    Env.opened = []
    return SimpleNamespace(JOINTS=so101.MOTORS, SO101BlueCubeEnv=Env, DEFAULTS={'randomize': {}})


def test_real_driver_runs_on_the_simulated_arm(sim, scene, config, capsys):
    sim.check_config(config)
    sim.install(scene, seed=7, head_camera='top')
    robot = make_robot(config)
    env, = Env.opened
    assert env.seed == 7
    obs = robot.get_observation()
    np.testing.assert_allclose(obs.joints, [0, -90, 90, 70, -90])
    np.testing.assert_allclose(obs.gripper, [5])
    assert obs.images['head_image'][0, 0, 0] == 2 and obs.images['left_image'][0, 0, 0] == 3
    robot.execute([1, -80, 80, 60, -80, 50])
    assert env.targets[0] == [1, -80, 80, 60, -80, 50]
    robot.close()
    np.testing.assert_allclose(env.targets[-1], [0, -90, 90, 70, -90, 5])  # back to the start pose
    assert env.closed == 1
    assert 'cube in the box at the end: yes' in capsys.readouterr().out


def test_relative_target_limits_each_step(sim, scene):
    follower = sim.SimFollower(scene, {'head_image': 'front'}, 5., seed=0)
    follower.send_action({f'{motor}.pos': value for motor, value in zip(so101.MOTORS, [20, -90, 90, 70, -90, 0])})
    assert Env.opened[0].targets == [[5, -90, 90, 70, -90, 0]]


def test_real_station_config_is_refused(sim, config):
    with pytest.raises(ValueError, match='port: simulated'):
        sim.check_config(replace(config, adapter_config={**config.adapter_config, 'port': '/dev/ttyACM0'}))
    with pytest.raises(ValueError, match='robot_type'):
        sim.check_config(replace(config, robot_type='yam'))


def test_router_address_and_credentials_are_dropped(sim, config):
    offline = sim.offline_config(replace(config, url='wss://router.example', api_url='https://router.example',
                                         token='secret', dataset_url='https://huggingface.co/datasets/example/evals',
                                         dataset_token='secret', skip_upload=False))
    assert (offline.url, offline.api_url, offline.dataset_token) == ('ws://127.0.0.1:9', '', '')
    assert offline.token != 'secret' and offline.skip_upload
    assert offline.policy_server_url == config.policy_server_url


def test_unknown_camera_role_is_refused(sim, scene, config):
    sim.install(scene, seed=0)
    with pytest.raises(ValueError, match='exactly these cameras'):
        make_robot(replace(config, cameras={'head_image': 'simulated-head'}))
