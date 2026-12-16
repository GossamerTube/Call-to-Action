from pathlib import Path
# Keep project paths independent of the Kit working directory.
import os
# Read the requested demo settings.
import sys
# Load only our project modules from the project directory.
import traceback
# Keep diagnostic details when Kit shuts down.
from isaacsim import SimulationApp
# Load the Isaac Sim launcher before any extension.

ROOT = Path(__file__).resolve().parent
# Find the project beside this script.
OUT = ROOT / "phase8"
# Separate all new assets from Phase 7.
OUT.mkdir(exist_ok=True)
# Prepare local storage for the scene and measurements.
GUI = os.getenv("P8_GUI") == "1"
# Show the interactive window only when requested.
app = SimulationApp(dict(headless=not GUI, fast_shutdown=True, width=1280, height=720, multi_gpu=False, extra_args=["--/app/vulkan=false", "--/app/extensions/registryEnabled=false", "--/app/settings/persistent=false"]))
# Use Direct3D 12 without changing the saved Kit configuration.
sys.path.insert(0, str(ROOT))
# Make project imports work from the temporary Kit directory.
import omni.kit.commands
# Access the official URDF importer.
from isaacsim.core.utils.extensions import enable_extension
# Enable the installed importer for this session.

def panda_asset():
    # Convert the bundled robot once without editing its source.
    asset = OUT / "panda.usd"
    # Keep the generated robot and its layers together.
    if not asset.exists():
        # Reuse the same local robot across trials.
        enable_extension("isaacsim.asset.importer.urdf")
        # Use the importer bundled with Isaac Sim 5.1.
        source = Path(r"C:\isaac-sim\exts\isaacsim.asset.importer.urdf\data\urdf\robots\franka_description\robots\panda_arm_hand.urdf")
        # Select the local arm with both fingers.
        ok, config = omni.kit.commands.execute("URDFCreateImportConfig")
        # Request the standard importer settings.
        config.merge_fixed_joints = False
        # Preserve the hand frame used by Lula.
        config.fix_base = True
        # Mount the Panda rigidly at the world origin.
        config.make_default_prim = True
        # Allow a single reference to load the whole robot.
        config.create_physics_scene = False
        # Let the simulation world own the physics scene.
        config.set_parse_mimic(False)
        # Drive both parallel fingers explicitly.
        ok, prim = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=source.as_posix(), import_config=config, dest_path=asset.as_posix())
        # Write the conversion only inside the project.
        if not ok or not asset.exists():
            # Reject a failed conversion.
            raise RuntimeError("Panda import failed")
            # Stop before creating an incomplete scene.
    return asset.as_posix()
    # Use the local file for every trial.

import math
# Convert joint gains and sphere angles.
import numpy as np
# Work with joint targets and camera matrices.
import omni.usd
# Get the active simulation stage.
from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, UsdShade, PhysxSchema, Gf
# Build physical bodies and lights.
from isaacsim.core.api import World
# Step physics independently from rendering.
from isaacsim.core.api.robots import Robot
# Control the imported articulation.
from isaacsim.core.utils.stage import add_reference_to_stage
# Reference the converted Panda.
from isaacsim.sensors.camera import Camera
# Render the overhead and filming views.

HOME = np.array([-1.25, -0.55, 0., -2.35, 0., 1.8, 0.7854, 0.04, 0.04])
# Fold the open hand away from the perception camera.
ARM = "/World/Panda"
# Keep all robot overrides on this reference.
HZ = 120
# Resolve contacts at a fixed physics rate.

def collider(prim, rubber=None):
    # Use short contact distances for centimeter sized objects.
    UsdPhysics.CollisionAPI.Apply(prim)
    # Let PhysX compute physical contact.
    shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    # Adjust the collision envelope.
    shape.CreateContactOffsetAttr(0.001)
    # Detect contacts within one millimeter.
    shape.CreateRestOffsetAttr(0.0)
    # Keep the geometric surface as the resting boundary.
    if rubber is not None:
        # Use the gripping material only on contact surfaces.
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(rubber, materialPurpose="physics")
        # Give the pads and balls friction.

def box(stage, path, center, size, color, rubber=None):
    # Build one scaled box with matching collision geometry.
    cube = UsdGeom.Cube.Define(stage, path)
    # Create the box under its parent.
    cube.CreateSizeAttr(1.0)
    # Use one meter as the unscaled edge.
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    # Locate the box in its parent frame.
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    # Set the three physical dimensions.
    cube.CreateDisplayColorAttr([color])
    # Make the visible geometry match the collider.
    collider(cube.GetPrim(), rubber)
    # Allow contact with the box.

def add_panda(world, stage, rubber):
    # Set the drives and the two physical finger pads.
    add_reference_to_stage(panda_asset(), ARM)
    # Load the local robot.
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ARM)):
        # Inspect each part of the Panda.
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            # Apply gravity compensation to robot links only.
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            # Keep the position drives from sagging.
    root = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(ARM + "/root_joint"))
    # Configure the fixed articulation.
    root.CreateSolverPositionIterationCountAttr(32)
    # Improve finger contact stability.
    root.CreateSolverVelocityIterationCountAttr(4)
    # Resolve friction during lifting.
    for index, value in enumerate(HOME):
        # Set up the seven arm joints and two sliders.
        finger = index >= 7
        # Choose a linear drive for each finger.
        name = "panda_finger_joint" + str(index - 6) if finger else "panda_joint" + str(index + 1)
        # Match the URDF joint names.
        joint = stage.GetPrimAtPath(ARM + "/joints/" + name)
        # Find the drive on the imported joint.
        drive = UsdPhysics.DriveAPI.Apply(joint, "linear" if finger else "angular")
        # Command positions with physical force limits.
        drive.CreateTypeAttr("force")
        # Use force based spring and damping gains.
        drive.CreateTargetPositionAttr(value if finger else math.degrees(value))
        # Start each drive at its home target.
        drive.CreateStiffnessAttr(1800.0 if finger else math.radians(40000))
        # Allow soft finger compression and stiff arm tracking.
        drive.CreateDampingAttr(20.0 if finger else math.radians(1200))
        # Damp motion near each target.
        drive.CreateMaxForceAttr(12.0 if finger or index >= 4 else 87.0)
        # Respect the Panda torque and finger force limits.
    for side, sign in [("left", 1), ("right", -1)]:
        # Place opposite contact pads on the two moving fingers.
        path = ARM + "/panda_" + side + "finger"
        # Use the original finger link frame.
        original = stage.GetPrimAtPath(path + "/collisions")
        # Locate the original convex finger collider.
        if original:
            # Replace the imported collision hull only on this stage.
            original.SetActive(False)
            # Avoid overlapping finger contact surfaces.
        box(stage, path + "/Pad", (0, sign * 0.004, 0.0416), (0.026, 0.008, 0.032), (0.035, 0.04, 0.045), rubber)
        # Center each pad 100 mm below the hand.
    robot = world.scene.add(Robot(prim_path=ARM, name="Panda"))
    # Register the articulation with Isaac Sim.
    robot.set_joints_default_state(positions=HOME.copy())
    # Initialize joint positions on reset.
    return robot
    # Use the articulation controller after reset.

def workbench(stage, rubber):
    # Build the table, drop zone and free moving spheres.
    box(stage, "/World/Table", (0.32, 0, -0.035), (1.04, 1.06, 0.07), (0.12, 0.15, 0.18))
    # Put the tabletop at world Z zero.
    for axis in [0, 1]:
        # Outline the destination with four low rims.
        for sign in [-1, 1]:
            # Build the two opposite edges.
            center = [0.46, -0.18, 0.006]
            # Use the known drop zone center.
            center[axis] += sign * 0.095
            # Leave 18 cm of clear space inside.
            size = [0.20, 0.20, 0.012]
            # Keep the walls low for the open hand.
            size[axis] = 0.01
            # Use a ten millimeter thick rim.
            box(stage, f"/World/Rim{axis}_{sign+1}", center, size, (0.92, 0.58, 0.10))
            # Make the destination visible and physical.
    colors = {"red": (0.85, 0.008, 0.008), "green": (0.008, 0.68, 0.015), "blue": (0.006, 0.035, 0.90)}
    # Match the Phase 7 surface colors.
    objects = [("A", "red", 0.51, 0.165, 0.032), ("B", "red", 0.36, 0.05, 0.022), ("C", "green", 0.55, 0.015, 0.028), ("D", "blue", 0.35, 0.195, 0.026)]
    # Set initial conditions only inside the scene builder.
    for name, color, x, y, radius in objects:
        # Create four independent dynamic bodies.
        path = "/World/Ball" + name
        # Assign a neutral identifier for scoring.
        body = UsdGeom.Xform.Define(stage, path).GetPrim()
        # Keep the visible mesh and collider under one body.
        ball = UsdGeom.Sphere.Define(stage, path + "/Collider")
        # Use an exact spherical collision surface.
        ball.CreateRadiusAttr(radius)
        # Define its physical radius in meters.
        UsdGeom.Xformable(body).AddTranslateOp().Set((x, y, radius + 0.0002))
        # Let gravity settle each ball onto the table.
        ball.MakeInvisible()
        # Render the finer child mesh separately.
        UsdPhysics.RigidBodyAPI.Apply(body)
        # Allow gravity and contact to move the ball.
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.025)
        # Give the simulation a light physical ball.
        collider(ball.GetPrim(), rubber)
        # Resolve contact with the pads and table.
        sphere = UsdGeom.Mesh.Define(stage, path + "/Surface")
        # Use the smooth Phase 7 sphere geometry for RGB and depth.
        points = []
        # Collect surface vertices in local meters.
        normals = []
        # Use radial normals for smooth lighting.
        faces = []
        # Build outward-facing quads between adjacent latitude rings.
        for row in range(49):
            # Sample the sphere from bottom to top.
            latitude = math.pi * (row / 48 - 0.5)
            # Convert the row index into a latitude in radians.
            for column in range(96):
                # Close each horizontal ring after 96 samples.
                angle = 2 * math.pi * column / 96
                # Measure longitude around the world Z axis.
                normal = Gf.Vec3f(math.cos(latitude)*math.cos(angle), math.cos(latitude)*math.sin(angle), math.sin(latitude))
                # Compute the unit direction of this vertex.
                normals.append(normal)
                # Store the smooth outward-facing normal.
                points.append(normal * radius)
                # Scale the direction to the sphere surface.
                if row < 48:
                    # Connect this ring to the next one.
                    a = row * 96 + column
                    # Find the current vertex.
                    b = row * 96 + (column + 1) % 96
                    # Wrap the last column back to the first.
                    faces.extend([a, b, b + 96, a + 96])
                    # Wind each patch toward the outside.
        sphere.CreatePointsAttr(points)
        # Write the actual geometry into the standalone scene.
        sphere.CreateFaceVertexIndicesAttr(faces)
        # Connect the surface without external assets.
        sphere.CreateFaceVertexCountsAttr([4] * (48 * 96))
        # Describe each face as a quadrilateral.
        sphere.CreateSubdivisionSchemeAttr("none")
        # Keep the sampled radius fixed without subdivision shrinkage.
        sphere.CreateNormalsAttr(normals)
        # Set a smooth normal for each vertex.
        sphere.SetNormalsInterpolation("vertex")
        # Interpolate shading between adjacent directions.
        sphere.CreateDisplayColorAttr([colors[color]])
        # Color the visible surface.
    UsdLux.DomeLight.Define(stage, "/World/Fill").CreateIntensityAttr(500.0)
    # Illuminate both sides of the robot.
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    # Add directional lighting.
    key.CreateIntensityAttr(1500.0)
    # Light the upper surfaces.
    key.AddRotateXYZOp().Set((25., -25., 0.))
    # Cast shadows away from the overhead view.

def setup():
    # Create a clean world for one experiment.
    world = World(stage_units_in_meters=1.0, physics_dt=1/HZ, rendering_dt=1/HZ)
    # Run fixed simulation steps in meters.
    stage = omni.usd.get_context().get_stage()
    # Use this standalone session only.
    rubber = UsdShade.Material.Define(stage, "/World/Rubber")
    # Create a physical grip material.
    material = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
    # Expose the friction settings.
    material.CreateStaticFrictionAttr(1.6)
    # Resist sliding while holding a sphere.
    material.CreateDynamicFrictionAttr(1.3)
    # Limit slip during motion.
    material.CreateRestitutionAttr(0.0)
    # Reduce bounce on release.
    workbench(stage, rubber)
    # Build the physical experiment.
    robot = add_panda(world, stage, rubber)
    # Mount the Panda on the table.
    camera = Camera(prim_path="/World/RGBD", resolution=(960, 720))
    # Create a calibrated overhead sensor.
    camera.set_focal_length(2.0)
    # Set a stable physical lens size.
    camera.set_horizontal_aperture(2.4)
    # Use 800 pixels of focal length.
    camera.set_clipping_range(0.05, 10.0)
    # Keep the work surface in view.
    view = Camera(prim_path="/World/Director", resolution=(1280, 720))
    # Provide a separate third person camera.
    view.set_focal_length(1.82)
    # Keep the whole arm and table in the frame.
    view.set_horizontal_aperture(2.4)
    # Use a wide horizontal field of view.
    view.set_clipping_range(0.05, 10.0)
    # Keep both table edges visible.
    world.reset()
    # Initialize all articulations and sensors.
    view.initialize()
    # Connect the third person render product.
    camera.initialize()
    # Connect the overhead render product.
    camera.add_distance_to_image_plane_to_frame()
    # Request optical depth in meters.
    camera.set_world_pose(position=np.array([0.46, 0., 0.73]), orientation=np.array([1., 0., 0., 0.]), camera_axes="usd")
    # Look down along negative world Z.
    eye = (1.42, 0.98, 0.88)
    # View the gripper from a raised front corner.
    rotation = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(0.28, 0, 0.32), Gf.Vec3d(0, 0, 1)).GetInverse().ExtractRotationQuat()
    # Aim toward the work area.
    view.set_world_pose(position=np.array(eye), orientation=np.array([rotation.GetReal(), *rotation.GetImaginary()]), camera_axes="usd")
    # Use the same composition in the GUI and recording.
    if GUI:
        # Show the director camera on screen.
        from omni.kit.viewport.utility import get_active_viewport
        # Access this session's viewport.
        get_active_viewport().set_active_camera("/World/Director")
        # Show the arm and tray together.
    for step in range(60):
        # Allow the balls to settle and the renderer to converge.
        world.step(render=True)
        # Advance real physics before measuring.
    print("P8 HOME", robot.dof_names, robot.get_joint_positions().tolist(), flush=True)
    # Verify joint order and startup pose.
    stage.GetRootLayer().Export(str(OUT / "pick_place.usda"))
    # Save the standalone scene before manipulation.
    rgb = camera.get_rgb(device="cpu")
    # Read the actual current image.
    depth = camera.get_depth(device="cpu").squeeze()
    # Read optical depth for the same view.
    intrinsics = np.asarray(camera.get_intrinsics_matrix(), dtype=float)
    # Use the measured lens calibration.
    transform = np.linalg.inv(np.asarray(camera.get_view_matrix_ros(), dtype=float))
    # Map optical coordinates into world axes.
    pose = np.asarray(UsdGeom.Imageable(camera.prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    # Read the camera frame independently from USD.
    np.testing.assert_allclose(transform, pose @ np.diag([1., -1., -1., 1.]), atol=1e-5)
    # Check camera axis conventions.
    np.testing.assert_allclose(robot.get_world_pose()[0], np.zeros(3), atol=1e-5)
    # Confirm the robot base origin.
    np.testing.assert_allclose(robot.get_world_pose()[1], [1., 0., 0., 0.], atol=1e-5)
    # Confirm aligned robot base axes.
    np.savez_compressed(OUT / "snapshot.npz", rgb=rgb, depth=depth, K=intrinsics, camera_to_world=transform, unit="m", kind="distance_to_image_plane", aligned=True, width=960, height=720)
    # Pass only calibrated camera data to Python 3.12.
    print("P8 SNAPSHOT", rgb.shape, depth.shape, flush=True)
    # Confirm the new observation.
    return world, robot, view
    # Keep this exact world for manipulation.

def main():
    # Run the two Python environments in sequence.
    import json
    # Read the validated measurement.
    import subprocess
    # Keep PyTorch outside Kit.
    from src.phase8_motion import run
    # Load the physical control sequence.
    from src.manipulation import check_stage
    # Check the initial states.
    color = os.getenv("P8_COLOR", "red")
    # Choose a requested color.
    size = os.getenv("P8_SIZE", "largest")
    # Choose which matching ball to pick.
    check_stage(None, "HOME")
    # Begin in the reset posture.
    world, robot, view = setup()
    # Capture a fresh frame without moving the arm.
    from PIL import Image
    # Save a diagnostic image.
    Image.fromarray(view.get_rgb(device="cpu")).save(OUT / "director.png")
    # Inspect camera composition.
    check_stage("HOME", "DETECT")
    # Require a fresh scene for perception.
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    # Select project Python 3.12 explicitly.
    subprocess.run([str(python), "-B", "-E", "-s", "-m", "src.manipulation", str(OUT), color, size], cwd=ROOT, check=True, timeout=90)
    # Stop if the camera pipeline fails.
    check_stage("DETECT", "SELECT")
    # Accept only a successful CNN decision.
    target = json.loads((OUT / "target.json").read_text(encoding="utf-8"))
    # Read the current process result.
    check_stage("SELECT", "LOCALIZE")
    # Require an actual metric measurement.
    run(world, robot, view, target, OUT, HZ, GUI)
    # Run the physical grasp in the same scene.

try:
    # Report any failure before closing the simulation.
    main()
    # Run the requested experiment.
except Exception:
    # Stop immediately when a check fails.
    traceback.print_exc()
    # Keep the exact reason in the console.
    print("P8 STOP", flush=True)
    # Make a failed run visible even with fast shutdown.
finally:
    # Release this session on either outcome.
    app.close()
    # Leave other Isaac Sim sessions untouched.
