import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import omni.usd
from pxr import UsdGeom

from cloth_test_env import ClothTestEnv
from cloth_test_env_cfg import ClothTestEnvCfg


def main():
    cfg = ClothTestEnvCfg()
    env = ClothTestEnv(cfg=cfg)

    stage = omni.usd.get_context().get_stage()

    panel_path = "/World/Obstacle/Panel"
    panel_prim = stage.GetPrimAtPath(panel_path)

    print("\n### Pendulum Panel")
    print("Valid:", panel_prim.IsValid())
    print("Type:", panel_prim.GetTypeName())

    if panel_prim.IsValid():
        xformable = UsdGeom.Xformable(panel_prim)
        print(
            "Initial Transform:",
            xformable.ComputeLocalToWorldTransform(0),
        )

    step_count = 0

    while simulation_app.is_running():
        actions = torch.zeros(
            (env.num_envs, 1),
            device=env.device,
        )

        env.step(actions)
        step_count += 1

        if step_count % 30 == 0:
            panel_prim = stage.GetPrimAtPath(panel_path)

            if panel_prim.IsValid():
                xformable = UsdGeom.Xformable(panel_prim)
                transform = xformable.ComputeLocalToWorldTransform(0)

                print(
                    f"Step {step_count}:",
                    "Panel position =",
                    transform.ExtractTranslation(),
                )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()