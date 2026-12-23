"""Run an offline A/B eval on a simulated SO101: no arm, cameras, Router or upload.

  .venv/bin/python scripts/so101_sim.py configs/robot.so101-sim.yaml \
      ../colosseum-policy-server/configs/local-runtime-so101.yaml --seed 0

The normal SO101 driver, evaluation loop and recorder run unchanged. Only the driver's one hardware
call, so101._open_follower, is replaced by LeRobot's MuJoCo scene (an arm, a blue cube and a green box),
whose state and actions already use so101_follower units. The eval always uses scripts/offline_router.py,
so a simulated result cannot reach the Router. Start the Policy Server first; it needs two SO101 policies.
"""
import argparse
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from colosseum_client.robot_config import RobotClientConfig
from colosseum_client.robots import so101

# https://huggingface.co/spaces/lerobot/so101-blue-cube-mujoco (Apache-2.0). Its env.py is executed,
# so the revision is pinned; read the new code before changing it.
SPACE = 'lerobot/so101-blue-cube-mujoco'
REVISION = '8d537912cafd0633f506639685492734d2b2eff0'
SIMULATED = 'simulated'  # required adapter_config.port, so a real station's config is refused


def load_scene():
    """The Space's env module, downloaded once into the Hugging Face cache."""
    try:
        import gymnasium  # noqa: F401
        import mujoco  # noqa: F401
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError('Install MuJoCo, Gymnasium and huggingface-hub; see "Simulated arm" in docs/so101.md') from exc
    folder = snapshot_download(SPACE, repo_type='space', revision=REVISION)
    spec = importlib.util.spec_from_file_location('so101_blue_cube_env', Path(folder) / 'env.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SimFollower:
    """The parts of LeRobot's SO101Follower that SO101Robot uses. One action is one 1/30 s step."""
    is_calibrated = True

    def __init__(self, scene, cameras, max_relative_target, seed):
        self.joints = scene.JOINTS
        # The operator or max_trial_steps ends a trial, never the scene.
        self.env = scene.SO101BlueCubeEnv(cameras=cameras, episode_length=10**9, hold_after_success=10**9,
                                          randomize=scene.DEFAULTS['randomize'])
        self.observation, _ = self.env.reset(seed=seed)
        self.max_relative_target = max_relative_target
        self.cameras = {role: SimpleNamespace(read_latest=lambda: None) for role in cameras}
        self.config = SimpleNamespace(num_read_retries=0)
        self.bus = SimpleNamespace(is_connected=True, sync_read=self._sync_read)
        self.cube_in_box = False

    def _sync_read(self, name, **_):
        if name != 'Present_Position':
            raise ValueError(f'The simulated arm has no {name}')
        return {joint: float(value) for joint, value in zip(self.joints, self.observation['agent_pos'])}

    def get_observation(self):
        positions = self._sync_read('Present_Position')
        return {**{f'{joint}.pos': value for joint, value in positions.items()}, **self.observation['pixels']}

    def send_action(self, action):
        target = np.array([action[f'{joint}.pos'] for joint in self.joints], dtype=np.float32)
        if self.max_relative_target is not None:
            current = np.asarray(self.observation['agent_pos'])
            target = current + np.clip(target - current, -self.max_relative_target, self.max_relative_target)
        self.observation, _, _, _, info = self.env.step(np.asarray(target, dtype=np.float32))
        self.cube_in_box = bool(info['is_success'])
        return {f'{joint}.pos': float(value) for joint, value in zip(self.joints, target)}

    def disconnect(self):
        if self.bus.is_connected:
            self.bus.is_connected = False
            self.env.close()
            print(f"Simulation: cube in the box at the end: {'yes' if self.cube_in_box else 'no'}", flush=True)


def install(scene, seed, head_camera='front'):
    """Replace the hardware call. The same seed gives sides A and B the same starting scene."""
    views = {'head_image': head_camera, 'left_image': 'wrist_cam'}

    def open_follower(port, robot_id, calibration_dir, cameras, max_relative_target, depth_role=None):
        if set(cameras) != set(views):
            raise ValueError(f'The simulated SO101 has exactly these cameras: {sorted(views)}')
        if depth_role is not None:
            raise ValueError('The simulated SO101 has no depth camera')
        return SimFollower(scene, {role: views[role] for role in cameras}, max_relative_target, seed)
    so101._open_follower = open_follower


def check_config(config):
    if config.robot_type != 'so101' or config.test:
        raise ValueError('The simulation needs robot_type: so101 and test: false')
    if config.adapter_config.get('port') != SIMULATED:
        raise ValueError(f'The simulation needs adapter_config.port: {SIMULATED}; see configs/robot.so101-sim.yaml.example')


def offline_config(config):
    """Drop the Router address and credentials: offline_router connects normally for a run it cannot find."""
    return replace(config, track='open', url='ws://127.0.0.1:9', api_url='', token='unused-offline',
                   dataset_url='', dataset_token='', dataset_token_file='', skip_upload=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config', help='a copy of configs/robot.so101-sim.yaml.example')
    p.add_argument('server_config', help='the Policy Server config, to pick two SO101 policies from')
    p.add_argument('--seed', type=int, default=0, help='starting positions of the cube, box and arm')
    p.add_argument('--head-camera', choices=('front', 'top'), default='front')
    a = p.parse_args()
    config = RobotClientConfig.from_yaml(a.config)
    try:
        check_config(config)
    except ValueError as exc:
        p.error(str(exc))
    install(load_scene(), a.seed, a.head_camera)

    import offline_router
    import record_evals
    offline_router.install(config.evaluation_dir, a.server_config)
    offline_router.ACTIVE = True
    eval_id = record_evals.record(offline_config(config))
    if not eval_id:
        sys.exit('Nothing was recorded.')
    print(f'Recorded {Path(config.evaluation_dir) / eval_id}. Nothing was scored or uploaded.')


if __name__ == '__main__':
    main()
