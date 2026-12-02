import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Isaac Sim起動後にインポートする
import isaaclab.sim as sim_utils
import isaaclab.assets as assets
import isaaclab.sim.spawners.materials as materials
import isaaclab.sim.schemas as schemas

print("\n========== Deformable API Check ==========")

print("\n[Mesh]")
for name in [
    "MeshRectangleCfg",
    "MeshCuboidCfg",
]:
    print(name, ":", hasattr(sim_utils, name))

print("\n[Assets]")
for name in [
    "DeformableObject",
    "DeformableObjectCfg",
]:
    print(name, ":", hasattr(assets, name))

print("\n[Materials]")
for name in [
    "DeformableBodyMaterialCfg",
    "SurfaceDeformableBodyMaterialCfg",
    "PhysxSurfaceDeformableBodyMaterialCfg",
]:
    print(name, ":", hasattr(materials, name))

print("\n[Schemas]")
for name in [
    "DeformableBodyPropertiesCfg",
    "PhysxDeformableBodyPropertiesCfg",
    "PhysxSurfaceDeformableBodyCfg",
]:
    print(name, ":", hasattr(schemas, name))

print("\n==========================================")

simulation_app.close()