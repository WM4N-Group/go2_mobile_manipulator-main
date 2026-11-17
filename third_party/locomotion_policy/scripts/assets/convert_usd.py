"""Convert the shared standard-PiPER MJCF once in the Isaac Lab environment."""
import argparse
from pathlib import Path
import sys
import shutil
import tempfile
import xml.etree.ElementTree as ET
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args)
try:
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.asset.importer.mjcf")
    app.app.update()
    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    import policy_contract as spec
    import hashlib
    target = root/"source/locomanipulation_teleop_isaaclab/locomanipulation_teleop_isaaclab/assets/generated"
    # The native mesh converter writes temporary files beside input meshes.
    # Stage on local disk to avoid modifying source assets on the shared filesystem.
    with tempfile.TemporaryDirectory(prefix="go2-mjcf-") as temporary:
        staging = Path(temporary)
        tree = ET.parse(spec.MODEL)
        for index, mesh in enumerate(tree.findall("./asset/mesh")):
            source = (spec.MODEL.parent / mesh.get("file")).resolve()
            mesh.set("name", mesh.get("name", source.stem))
            local_mesh = staging / f"mesh_{index}{source.suffix}"
            shutil.copy2(source, local_mesh)
            mesh.set("file", local_mesh.name)
        staged_model = staging / "go2_piper_standard.xml"
        tree.write(staged_model)
        converter = MjcfConverter(MjcfConverterCfg(asset_path=str(staged_model),
            usd_dir=str(staging / "usd"), usd_file_name="go2_piper_standard.usd", fix_base=False,
            self_collision=True, import_inertia_tensor=True, import_sites=True,
            make_instanceable=True, force_usd_conversion=True))
        if not Path(converter.usd_path).is_file():
            raise RuntimeError(f"MJCF conversion did not produce {converter.usd_path}")
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
        stage = Usd.Stage.Open(converter.usd_path)
        # The importer creates an extra articulation for the empty MJCF worldbody.
        # It is not part of this free-floating robot.
        world_body = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendChild("worldBody"))
        if world_body.IsValid():
            world_body.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            world_body.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        # Sim 5.1 creates an identity articulation container without xform ops.
        # Lab requires explicit translate/orient/scale even for this identity pose.
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Xformable) and not prim.IsInstanceProxy():
                xform = UsdGeom.Xformable(prim)
                if not xform.GetOrderedXformOps():
                    xform.AddTranslateOp().Set(Gf.Vec3d(0))
                    xform.AddOrientOp().Set(Gf.Quatf(1))
                    xform.AddScaleOp().Set(Gf.Vec3f(1))
        stage.GetRootLayer().Save()
        stage = None
        shutil.copytree(staging / "usd", target, dirs_exist_ok=True)
    (target/"model.sha256").write_text(hashlib.sha256(spec.MODEL.read_bytes()).hexdigest()+"\n")
    print(target / "go2_piper_standard.usd")
finally:
    app.app.close()
