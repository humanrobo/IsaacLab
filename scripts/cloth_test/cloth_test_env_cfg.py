from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg


@configclass
class ClothTestSceneCfg(InteractiveSceneCfg):

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # cloth = AssetBaseCfg(
    #     prim_path="{ENV_REGEX_NS}/Cloth",
    #     spawn=sim_utils.UsdFileCfg(
    #         usd_path="/home/matsuno/IsaacLab/scripts/cloth_test/hanging_cloth.usda",
    #     ),
    # )


@configclass
class ClothTestEnvCfg(DirectRLEnvCfg):
    decimation = 1
    episode_length_s = 100000.0

    action_space = 1
    observation_space = 1
    state_space = 0

    scene: ClothTestSceneCfg = ClothTestSceneCfg(
        num_envs=1,
        env_spacing=2.0,
    )

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 60.0,
        render_interval=1,
    )