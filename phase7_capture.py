from pathlib import Path
# Keep the generated scene and measurements inside this project.
import json
# Write reference geometry separately from the sensor files.
import math
# Set a known second camera rotation for validation.

OUT = Path(__file__).resolve().parent / "phase7"
# Keep every output away from existing Isaac scenes.
WIDTH, HEIGHT = 960, 600
# Render both modalities at exactly the same resolution.


def capture():
    # Use only the Python environment shipped with Isaac Sim 5.1.
    from isaacsim import SimulationApp
    # Load the standalone launcher before importing Kit extensions.
    options = ["--/app/vulkan=false", "--/app/extensions/registryEnabled=false", "--/app/settings/persistent=false"]
    # Use local extensions and avoid saving preferences.
    app = SimulationApp(dict(headless=True, fast_shutdown=True, width=WIDTH, height=HEIGHT, multi_gpu=False, extra_args=options))
    # Create a fresh headless stage.
    try:
        # Close the simulator even if rendering fails.
        import numpy as np
        # Use Isaac's own NumPy for the file exchange.
        import omni.usd
        # Access the new in-memory stage.
        from pxr import Usd, UsdGeom, UsdLux, Gf
        # Create local primitives without downloading assets.
        from isaacsim.core.api import World
        # Set one stage unit to one meter.
        from isaacsim.sensors.camera import Camera
        # Use the installed 5.1 RGB and distance-to-image-plane API.

        OUT.mkdir(exist_ok=True)
        # Create only the dedicated project output directory.
        world = World(stage_units_in_meters=1.0)
        # Use a static Z-up scene in meters.
        stage = omni.usd.get_context().get_stage()
        # Use the standalone stage instead of opening any school project.
        if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
            # Verify the scene scale before reporting meters.
            raise RuntimeError("Stage must use meters.")
            # Stop rather than exporting ambiguous units.
        table = UsdGeom.Cube.Define(stage, "/World/Table")
        # Make a self-contained tabletop.
        table.CreateSizeAttr(1.0)
        # Set dimensions using scale below.
        table.AddTranslateOp().Set((0, 0, -0.035))
        # Place the top surface at world Z zero.
        table.AddScaleOp().Set((3.0, 2.2, 0.07))
        # Cover both camera views with the table.
        table.CreateDisplayColorAttr([(0.115, 0.13, 0.15)])
        # Use a neutral slate background.
        pedestal = UsdGeom.Cylinder.Define(stage, "/World/Stand")
        # Raise one ball to test a shorter optical depth.
        pedestal.CreateRadiusAttr(0.085)
        # Keep the stand narrower than the ball.
        pedestal.CreateHeightAttr(0.29)
        # Make its top touch the near ball.
        pedestal.AddTranslateOp().Set((-0.30, -0.215, 0.145))
        # Align the stand with the near red sphere.
        pedestal.CreateDisplayColorAttr([(0.19, 0.21, 0.235)])
        # Avoid adding a colored distractor.
        colors = {"red": (0.85, 0.008, 0.008), "green": (0.008, 0.68, 0.015), "blue": (0.006, 0.035, 0.90)}
        # Use linear RGB display colors.
        objects = [
        # Define known stage geometry for rendering and later independent checks.
            ("Center", "green", [0.0, 0.0, 0.098], 0.098),
            # Place the green sphere on the first optical axis.
            ("Edge", "blue", [0.755, 0.16, 0.085], 0.085),
            # Test a point close to the right edge.
            ("Near", "red", [-0.30, -0.215, 0.392], 0.102),
            # Put a large red sphere on the stand.
            ("Far", "red", [-0.50, 0.24, 0.074], 0.074),
            # Put a smaller red sphere farther from the camera.
        ]
        # Keep the two reds at distinct positions.
        for name, color, center, radius in objects:
            # Draw every reference sphere as a native USD prim.
            sphere = UsdGeom.Mesh.Define(stage, "/World/" + name)
            # Use a smooth local mesh instead of a coarse default sphere tessellation.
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
            sphere.AddTranslateOp().Set(Gf.Vec3d(*center))
            # Position the sphere in world meters.
            sphere.CreateDisplayColorAttr([colors[color]])
            # Color it for the RGB detector.
        dome = UsdLux.DomeLight.Define(stage, "/World/Fill")
        # Provide even illumination without an environment texture.
        dome.CreateIntensityAttr(500.0)
        # Keep the dim side visible.
        key = UsdLux.DistantLight.Define(stage, "/World/Key")
        # Add directional lighting and shadows.
        key.CreateIntensityAttr(1500.0)
        # Illuminate the visible sides.
        key.AddRotateXYZOp().Set((25.0, -25.0, 0.0))
        # Cast shadows away from the top of each ball.
        camera = Camera(prim_path="/World/RGBD", resolution=(WIDTH, HEIGHT))
        # Use one render product for both aligned channels.
        camera.set_focal_length(2.0)
        # Use a synthetic USD focal setting of 20 to avoid the renderer minimum.
        camera.set_horizontal_aperture(2.4)
        # Use USD aperture 24 for a 20 to 24 ratio and square pixels.
        camera.set_clipping_range(0.05, 10.0)
        # Limit rendering to this tabletop.
        poses = [("front", [0.0, 0.0, 1.65], 0.0), ("moved", [0.065, -0.04, 1.80], 8.0)]
        # Shift, raise and rotate the downward-facing camera.
        world.reset()
        # Initialize standalone rendering.
        camera.initialize()
        # Attach RGB once for both static poses.
        camera.add_distance_to_image_plane_to_frame()
        # Request optical Z in meters rather than radial distance.
        for name, origin, degrees in poses:
            # Capture the same objects from two views.
            half = math.radians(degrees) / 2
            # Use a scalar-first rotation quaternion about world Z.
            orientation = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
            # A zero angle looks along the USD camera's negative Z axis.
            camera.set_world_pose(position=np.array(origin), orientation=orientation, camera_axes="usd")
            # Set the camera pose explicitly in USD convention.
            for step in range(60):
                # Allow the static RGB and depth render products to settle.
                world.step(render=True)
                # Advance rendering without moving any objects.
            if name == "front":
                # Keep the first pose for the interactive scene.
                stage.GetRootLayer().Export(str(OUT / "table.usda"))
                # Export only the new local scene.
            for attempt in range(90):
                # Wait for both render buffers during shader and annotator initialization.
                world.step(render=True)
                # Advance the static scene one frame at a time.
                rgb = camera.get_rgb(device="cpu")
                # Read red, green and blue bytes from the current render.
                depth = camera.get_depth(device="cpu")
                # Read optical depth without advancing to another frame.
                if rgb is not None and depth is not None and depth.size and np.any(depth > 0) and rgb.max() > rgb.min():
                    # Require both annotators to be ready.
                    break
                    # Retain this same-frame pair for validation.
            print("BUFFERS", np.shape(rgb), np.shape(depth), flush=True)
            # Show actual buffer layouts in the capture log.
            if depth is not None and depth.shape == (HEIGHT, WIDTH, 1):
                # Some annotators keep a singleton channel for distance.
                depth = depth[:, :, 0]
                # Drop the channel axis without changing the registered pixel grid.
            if rgb is None or depth is None or rgb.shape != (HEIGHT, WIDTH, 3) or depth.shape != (HEIGHT, WIDTH):
                # Require a complete aligned snapshot.
                raise RuntimeError("Missing or incorrectly shaped Isaac Sim camera buffers.")
                # Do not create a synthetic replacement.
            if rgb.dtype != np.uint8 or not np.any(np.isfinite(depth) & (depth > 0)) or rgb.max() == rgb.min():
                # Reject unusable renders.
                raise RuntimeError("Invalid RGB or depth data.")
                # Stop if the camera did not produce valid measurements.
            intrinsics = np.asarray(camera.get_intrinsics_matrix(), dtype=float)
            # Read the actual pinhole matrix in pixel units.
            transform = np.linalg.inv(np.asarray(camera.get_view_matrix_ros(), dtype=float))
            # Invert the world-to-optical view to map OpenCV points into world space.
            usd_pose = np.array(UsdGeom.Imageable(camera.prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            # Transpose USD row vectors into column-vector form.
            expected = usd_pose @ np.diag([1., -1., -1., 1.])
            # Rotate 180 degrees about X to change optical axes to USD.
            np.testing.assert_allclose(transform, expected, atol=1e-5)
            # Check the installed camera API against the USD prim.
            np.testing.assert_allclose(transform[:3, 3], origin, atol=1e-5)
            # Confirm the second capture really moved.
            file = OUT / (name + ".npz")
            # Separate each static frame from its reference geometry.
            np.savez_compressed(file, rgb=rgb, depth=depth, K=intrinsics, camera_to_world=transform, unit="m", kind="distance_to_image_plane", aligned=True, width=WIDTH, height=HEIGHT)
            # Write arrays and measurement metadata without pickled objects.
            print("CAPTURE", name, rgb.shape, intrinsics, transform, flush=True)
            # Expose calibration and axes in the terminal.
        reference = dict(objects=objects, poses=poses, focal_px=WIDTH * 20 / 24, width=WIDTH, height=HEIGHT)
        # Keep independently specified camera geometry only for scoring.
        (OUT / "reference.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
        # Keep sphere centers out of every sensor input.
        print("CAPTURE COMPLETE", flush=True)
        # Confirm both cameras finished before shutdown.
    except Exception:
        # Report failures before Kit shuts down the interpreter.
        import traceback
        # Preserve the specific API error in the console.
        traceback.print_exc()
        # Show the failing statement even if the native launcher exits early.
        raise
        # Keep the error visible to the caller.
    finally:
        # Release the standalone simulator on every path.
        app.close()
        # Close the headless application.


if __name__ == "__main__":
    # Do not start Isaac Sim on import.
    capture()
    # Run a controlled snapshot session.
