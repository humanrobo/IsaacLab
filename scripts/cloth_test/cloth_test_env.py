from isaaclab.envs import DirectRLEnv
from cloth_test_env_cfg import ClothTestEnvCfg

import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics


class ClothTestEnv(DirectRLEnv):

    cfg: ClothTestEnvCfg

    def __init__(self, cfg: ClothTestEnvCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

    def _setup_scene(self):

        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions()

        stage = omni.usd.get_context().get_stage()

        # =================================
        # 1. 横ポール（固定）
        # =================================

        pole_path = "/World/Obstacle/Pole"

        pole = UsdGeom.Cylinder.Define(stage, pole_path)
        pole.CreateRadiusAttr().Set(0.025)
        pole.CreateHeightAttr().Set(1.0)
        pole.CreateAxisAttr().Set("X")

        pole_xform = UsdGeom.Xformable(pole.GetPrim())
        pole_xform.AddTranslateOp().Set(
            Gf.Vec3d(0.0, 0.0, 1.3)
        )

        UsdPhysics.CollisionAPI.Apply(pole.GetPrim())

        # =================================
        # 2. 吊り下げ板（剛体）
        # =================================

        panel_path = "/World/Obstacle/Panel"

        panel = UsdGeom.Xform.Define(stage, panel_path)
        panel_prim = panel.GetPrim()

        # 剛体設定
        UsdPhysics.RigidBodyAPI.Apply(panel_prim)

        # 質量
        mass_api = UsdPhysics.MassAPI.Apply(panel_prim)
        mass_api.CreateMassAttr().Set(1.0)

        # 板の中心位置
        panel_xform = UsdGeom.Xformable(panel_prim)
        panel_xform.AddTranslateOp().Set(
            Gf.Vec3d(0.0, 0.0, 0.8)
        )

        # 板の形状
        geometry_path = panel_path + "/Geometry"

        geometry = UsdGeom.Cube.Define(stage, geometry_path)
        geometry.CreateSizeAttr().Set(1.0)

        geometry_xform = UsdGeom.Xformable(geometry.GetPrim())
        geometry_xform.AddScaleOp().Set(
            Gf.Vec3f(0.8, 0.02, 1.0)
        )

        # Collider
        UsdPhysics.CollisionAPI.Apply(geometry.GetPrim())

        # =================================
        # 3. Revolute Joint
        # =================================

        joint_path = "/World/Obstacle/Joint"

        joint = UsdPhysics.RevoluteJoint.Define(
            stage,
            joint_path
        )

        # 板側を接続
        joint.CreateBody1Rel().SetTargets([
            Sdf.Path(panel_path)
        ])

        # 回転軸：X方向
        joint.CreateAxisAttr().Set("X")

        # 回転中心：ワールド座標
        joint.CreateLocalPos0Attr().Set(
            Gf.Vec3f(0.0, 0.0, 1.3)
        )

        # 板側の接続位置（板の上端）
        joint.CreateLocalPos1Attr().Set(
            Gf.Vec3f(0.0, 0.0, 0.5)
        )

        print("Pendulum obstacle created.")

    def _pre_physics_step(self, actions):
        pass

    def _apply_action(self):
        pass

    def _get_observations(self):
        return {}

    def _get_rewards(self):
        return 0.0

    def _get_dones(self):
        return False, False

    def _reset_idx(self, env_ids):
        pass