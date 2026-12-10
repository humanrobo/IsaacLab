# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to play a checkpoint of an RL agent from skrl.

Visit the skrl documentation (https://skrl.readthedocs.io) to see the examples structured in
a more user-friendly way.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from skrl.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help=(
        "Name of the RL agent configuration entry point. Defaults to None, in which case the argument "
        "--algorithm is used to determine the default agent configuration entry point."
    ),
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    help=(
        "Name of the RL algorithm to use (e.g. AMP, DDPG, IPPO, MAPPO, PPO, SAC, TD3, etc.) "
        "when several algorithms exist for the same task. For a more specific selection, use the argument --agent."
    ),
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

parser.add_argument("--manual", action="store_true")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import random
import time

import gymnasium as gym
import skrl
import torch
from packaging import version
import carb
import omni.appwindow

# check for minimum supported skrl version
SKRL_VERSION = "2.0.0"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    # from skrl.utils.runner.torch import Runner
    from isaaclab_tasks.direct.unicycle.rnd_runner import RNDRunner as Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict

from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)

# config shortcuts
if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent
    algorithm = agent_cfg_entry_point.split("_cfg")[0].split("skrl_")[-1].lower()


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, experiment_cfg: dict):
    """Play with skrl agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

        # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    # set the agent and environment seed from command line
    # note: certain randomization occur in the environment initialization so we set the seed here
    experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
    env_cfg.seed = experiment_cfg["seed"]

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # get checkpoint path
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("skrl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, run_dir=f".*_{algorithm}_{args_cli.ml_framework}", other_dirs=["checkpoints"]
        )
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    
    # 10体のロボットにそれぞれ異なる目標速度を設定する
    # target_vs = torch.tensor(
    #     [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
    #     device=env.unwrapped.device,
    # )
    # env.unwrapped.target_v[:] = target_vs
    # env.unwrapped.target_omega[:] = 0.0

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    # get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)  # same as: `wrap_env(env, wrapper="auto")`

    # configure and instantiate the skrl runner
    # https://skrl.readthedocs.io/en/latest/api/utils/runner.html
    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0  # don't log to TensorBoard
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0  # don't generate checkpoints
    runner = Runner(env, experiment_cfg)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)


    keyboard = omni.appwindow.get_default_app_window().get_keyboard()
    input_interface = carb.input.acquire_input_interface()
    pressed_keys = set()

    def keyboard_event(event, *args):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            pressed_keys.add(event.input)
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            pressed_keys.discard(event.input)
        return True

    keyboard_sub = input_interface.subscribe_to_keyboard_events(keyboard, keyboard_event)


    # set agent to evaluation mode
    runner.agent.enable_training_mode(False, apply_to_models=True)

    # reset environment
    obs, _ = env.reset()
    states = env.state()
    timestep = 0

    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            if args_cli.manual:
                # print("[DEBUG] manual =", args_cli.manual)
                v = 0.0
                omega = 0.0

                if carb.input.KeyboardInput.W in pressed_keys:
                    v += 1.0
                if carb.input.KeyboardInput.S in pressed_keys:
                    v -= 1.0
                if carb.input.KeyboardInput.A in pressed_keys:
                    omega += 1.0
                if carb.input.KeyboardInput.D in pressed_keys:
                    omega -= 1.0

                actions = torch.zeros((env.num_envs, 2), device=env.device)
                actions[:, 0] = v
                actions[:, 1] = omega
            else:
                outputs = runner.agent.act(obs, states, timestep=0, timesteps=0)
                if hasattr(env, "possible_agents"):
                    actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
                else:
                    actions = outputs[-1].get("mean_actions", outputs[0])

    # while simulation_app.is_running():
    #     start_time = time.time()
    #     with torch.inference_mode():
            # 5体のロボットにそれぞれ異なる目標角速度を設定する
            # target_omegas = torch.tensor(
            #     [-1.0, -0.5, 0.0, 0.5, 1.0],
            #     device=env.unwrapped.device,
            # )
            # env.unwrapped.target_omega[:5] = target_omegas
            # -----------------------
            #  if args_cli.manual:
            #     if carb.input.KeyboardInput.W in pressed_keys:
            #         env.unwrapped.target_v[:] += 0.01
            #     if carb.input.KeyboardInput.S in pressed_keys:
            #         env.unwrapped.target_v[:] -= 0.01
            #     if carb.input.KeyboardInput.A in pressed_keys:
            #         env.unwrapped.target_omega[:] += 0.02
            #     if carb.input.KeyboardInput.D in pressed_keys:
            #         env.unwrapped.target_omega[:] -= 0.02
            #     if carb.input.KeyboardInput.SPACE in pressed_keys:
            #         env.unwrapped.target_v[:] = 0.0
            #         env.unwrapped.target_omega[:] = 0.0

            #     env.unwrapped.target_v.clamp_(0.0, 1.0)
            #     env.unwrapped.target_omega.clamp_(-1.0, 1.0)
            # -----------------------
            # # 独立カメラ手動移動
            # if args_cli.manual:
            #     camera = env.unwrapped.camera_humanoid
            #     # カメラのワールド座標を取得
            #     cam_pos, cam_quat = camera._view.get_world_poses()
            #     # 移動量
            #     move = 0.03
            #     # env_0のカメラだけ操作
            #     if carb.input.KeyboardInput.W in pressed_keys:
            #         cam_pos[0, 0] += move
            #     if carb.input.KeyboardInput.S in pressed_keys:
            #         cam_pos[0, 0] -= move
            #     if carb.input.KeyboardInput.A in pressed_keys:
            #         cam_pos[0, 1] += move
            #     if carb.input.KeyboardInput.D in pressed_keys:
            #         cam_pos[0, 1] -= move
            #     if carb.input.KeyboardInput.Q in pressed_keys:
            #         cam_pos[0, 2] += move
            #     if carb.input.KeyboardInput.E in pressed_keys:
            #         cam_pos[0, 2] -= move
            #     # カメラ位置を更新
            #     camera._view.set_world_poses(
            #         positions=cam_pos,
            #         orientations=cam_quat,
            #     )
            # # -----------------------

            # # manualでも学習済みポリシーでアクションを生成
            # outputs = runner.agent.act(
            #     obs, states, timestep=0, timesteps=0
            # )

            # if hasattr(env, "possible_agents"):
            #     actions = {
            #         a: outputs[-1][a].get("mean_actions", outputs[0][a])
            #         for a in env.possible_agents
            #     }
            # else:
            #     actions = outputs[-1].get("mean_actions", outputs[0])

            obs, _, _, _, _ = env.step(actions)
            #ゴール達成率確認用
            # obs, rewards, terminated, truncated, infos = env.step(actions)
            
            states = env.state()

            #ゴール達成率確認用
            # episode終了条件を満たした場合はplayを終了する
            # if terminated.any() or truncated.any():
            #     print("Episode finished. Stopping play.")
            #     break

        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()