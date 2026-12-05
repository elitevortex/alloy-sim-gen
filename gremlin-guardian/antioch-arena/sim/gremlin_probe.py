"""Discovery run for the Gremlin arena: what the SO-101 asset and Isaac APIs expose at runtime."""

import antioch


@antioch.scenario(tags=["gremlin", "probe"], config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def gremlin_probe(run: antioch.ScenarioRun) -> None:
    import traceback

    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid
    from isaacsim.core.experimental.prims import Articulation
    from pxr import Usd, UsdLux, UsdPhysics

    log = antioch.Logger("probe")
    results: dict = {}

    def attempt(name, fn):
        try:
            value = fn()
            results[name] = value if isinstance(value, (str, int, float, bool, list, dict)) else repr(value)[:500]
        except Exception as error:
            results[name] = f"ERROR {type(error).__name__}: {error}"[:500]
            log.info(traceback.format_exc()[-1500:])

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(1500)
    antioch.load_asset("robots/so101-follower", prim_path="/World/so101", version="v2")
    cube = world.scene.add(
        DynamicCuboid(prim_path="/World/cube", name="cube", position=np.array([0.2, 0, 0.02]), size=0.03, mass=0.03)
    )
    world.reset()

    prims = list(Usd.PrimRange(stage.GetPrimAtPath("/World/so101")))
    results["rigid_bodies"] = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    results["joints"] = [str(p.GetPath()) for p in prims if p.IsA(UsdPhysics.Joint)]
    roots = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    results["articulation_roots"] = roots
    robot = Articulation(roots[0])
    results["dof_names"] = list(robot.dof_names)
    attempt("link_names", lambda: list(robot.link_names))
    attempt("limits", lambda: [a.numpy()[0].tolist() for a in robot.get_dof_limits()])
    results["articulation_methods"] = [m for m in dir(robot) if not m.startswith("_")]
    attempt("jacobian_shape", lambda: list(robot.get_jacobian_matrices().numpy().shape))
    attempt("link_poses", lambda: [a.numpy().round(4).tolist() for a in robot.get_link_poses()])
    attempt("world_poses", lambda: [a.numpy().round(4).tolist() for a in robot.get_world_poses()])
    attempt("dof_stiffness", lambda: robot.get_dof_gains()[0].numpy().tolist() if hasattr(robot, "get_dof_gains") else "no get_dof_gains")
    results["cube_methods"] = [m for m in dir(cube) if not m.startswith("_")]

    for _ in range(30):
        world.step(render=False)
    attempt("cube_apply_velocity", lambda: cube.set_linear_velocity(np.array([0.3, 0.0, 0.0])) or "ok")
    for _ in range(30):
        world.step(render=False)
    attempt("cube_pose_after_push", lambda: cube.get_world_pose()[0].round(4).tolist())
    attempt("cube_mass_set", lambda: cube.set_mass(0.2) or cube.get_mass())
    attempt("light_dim", lambda: light.GetIntensityAttr().Set(100) or light.GetIntensityAttr().Get())

    def friction():
        from isaacsim.core.api.materials import PhysicsMaterial

        material = PhysicsMaterial(prim_path="/World/slippery", static_friction=0.05, dynamic_friction=0.05)
        cube.apply_physics_material(material)
        return "ok"

    attempt("cube_friction_material", friction)
    for _ in range(10):
        world.step(render=False)
    results["stepped_after_changes"] = True
    log.info(str(results))
    run.add_results(results)
    run.check("probe completed", True)
