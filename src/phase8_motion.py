import json
# Store the measured outcome separately from the input.
import time
# Measure elapsed wall time.
import numpy as np
# Interpolate joint targets and check errors.
from isaacsim.core.utils.types import ArticulationAction
# Send position commands through Isaac Sim.
from isaacsim.core.utils.xforms import get_world_pose
# Read simulated poses for independent evaluation.
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver, interface_config_loader
# Use NVIDIA's Franka kinematics.
from src.manipulation import DROP, check_joints, check_stage, check_target
# Share the tested validation rules.

def plan(robot, center, radius):
    # Check all arm segments before issuing the first command.
    solver = LulaKinematicsSolver(**interface_config_loader.load_supported_lula_kinematics_solver_config("Franka"))
    # Load the bundled Panda description.
    solver.ccd_max_iterations = 0
    # Refine the previous pose directly to stay on its local IK branch.
    solver.bfgs_max_iterations = 150
    # Allow enough iterations for precise poses.
    solver.bfgs_gradient_norm_termination = 1e-8
    # Converge tightly around nearby solutions.
    props = robot.dof_properties
    # Read actual imported joint limits.
    limits = np.column_stack((props["lower"], props["upper"]))[:7]
    # Keep the seven revolute joint ranges.
    seed = np.array([0., -0.55, 0., -2.35, 0., 1.8, 0.7854])
    # Start IK on the elbow up branch.
    start = robot.get_joint_positions()[:7]
    # Begin at the measured home posture.
    above = np.array([center[0], center[1], 0.19])
    # Clear the surrounding spheres.
    across = np.array([*DROP, 0.19])
    # Keep the ball high over the tray edge.
    release = np.array([*DROP, radius + 0.006])
    # Release just above the table.
    goals = [("APPROACH", above), ("DESCEND", center), ("LIFT", above), ("TRANSFER", across), ("PLACE", release), ("RETREAT", across)]
    # Use vertical moves near the work surface.
    paths = {}
    # Store each verified joint path.
    for stage, goal in goals:
        # Build a short Cartesian path for each movement.
        path = [start]
        # Begin exactly at the previous endpoint.
        count = 1 if stage == "APPROACH" else 24
        # Interpolate in free space only for the first approach.
        for index in range(1, count+1):
            # Sample the straight contact and transfer segments.
            point = goal if count == 1 else previous + (goal-previous)*index/count
            # Compute the desired pad center.
            wrist = point + [0., 0., 0.10]
            # Offset the Panda hand frame above the contact pads.
            joints, ok = solver.compute_inverse_kinematics("panda_hand", wrist, np.array([0., 1., 0., 0.]), warm_start=seed, position_tolerance=0.0004, orientation_tolerance=0.003)
            # Solve a downward pose using the preceding solution.
            seed = check_joints(joints, limits, ok)
            # Reject invalid poses before moving.
            if count > 1 and np.max(np.abs(seed-path[-1])) > 0.15:
                # Avoid abrupt IK branch changes.
                raise ValueError(f"Discontinuous IK at {stage} {index}: {path[-1]} -> {seed}")
                # Stop with the hand at home.
            path.append(seed)
            # Add the next safe joint target.
        paths[stage] = path
        # Save the verified waypoints.
        start = seed
        # Keep continuity at the next stage.
        previous = goal
        # Reuse the last Cartesian endpoint.
    return paths
    # Execute only a complete solution.

def positions():
    # Read evaluation data separately from the plan.
    values = []
    # Collect actual dynamic body centers.
    for name in "ABCD":
        # Inspect the four spheres only for scoring.
        values.append(get_world_pose("/World/Ball"+name)[0])
        # Measure the simulated position.
    return np.array(values)
    # Keep the observations out of the IK solver.

def run(world, robot, view, target, folder, hz, record):
    # Execute the physical trial and save its outcome.
    start = time.perf_counter()
    # Time planning and movement separately from Kit startup.
    center = check_target(target["center"], target["radius"])
    # Recheck the measurement at the process boundary.
    radius = target["radius"]
    # Use the measured metric radius for closing.
    controller = robot.get_articulation_controller()
    # Drive physical joints through Isaac Sim.
    result = dict(target=target, ik=False, grasp=False, lift_m=0., placed=False, error=None, stage="LOCALIZE")
    # Keep failure results even on an early stop.
    tick = 0
    # Count actual physics steps.
    try:
        # Write results even if planning or motion fails.
        paths = plan(robot, center, radius)
        # Resolve the whole path before moving.
        result["ik"] = True
        # Report a complete IK plan.
        print("P8 IK OK", center, flush=True)
        # Expose the measured grasp center.
        initial = positions()
        # Start independent outcome measurement after planning.
        selected = np.argmin(np.linalg.norm(initial-center, axis=1))
        # Associate the measurement with a body for evaluation only.
        result["center_error_m"] = float(np.linalg.norm(initial[selected]-center))
        # Measure localization accuracy.
        opening = 0.04
        # Start with the full finger aperture.
        command = robot.get_joint_positions()[:7]
        # Hold the previous arm command between paths.
        for stage, seconds in [("APPROACH", 2.4), ("DESCEND", 1.25), ("GRASP", 0.7), ("LIFT", 1.25), ("TRANSFER", 2.0), ("PLACE", 1.25), ("RETREAT", 1.25)]:
            # Keep each motion slow and visible.
            check_stage(result["stage"], stage)
            # Forbid skipping control steps.
            result["stage"] = stage
            # Record exactly where an error occurred.
            path = paths.get(stage)
            # Keep the wrist still while closing.
            frames = round(seconds*hz)
            # Convert seconds to physics steps.
            for step in range(1, frames+1):
                # Advance only through dynamic simulation.
                fraction = step/frames
                # Compute progress through this action.
                progress = fraction*fraction*(3-2*fraction)
                # Ease into and out of each motion.
                if path is not None:
                    # Move to the next arm pose.
                    position = progress*(len(path)-1)
                    # Locate the current waypoint interval.
                    index = min(int(position), len(path)-2)
                    # Keep the last pair valid.
                    command = path[index] + (path[index+1]-path[index])*(position-index)
                    # Interpolate between checked joint positions.
                if stage == "GRASP":
                    # Close each finger gently onto the measured ball.
                    opening = 0.04 + (radius-0.003-0.04)*min(1., fraction*1.5)
                    # Allow three millimeters of drive compression.
                if stage == "RETREAT":
                    # Open fully before raising the empty hand.
                    opening = 0.04
                    # Leave the ball free under gravity.
                action = ArticulationAction(joint_positions=np.append(command, [opening, opening]))
                # Command both sliders symmetrically.
                controller.apply_action(action)
                # Apply physical drive targets only.
                tick += 1
                # Track simulation time.
                world.step(render=tick % 4 == 0 and record)
                # Render every fourth physics tick for the camera.
                actual = robot.get_joint_positions()
                # Read back all nine joints.
                if not np.isfinite(actual).all() or np.max(np.abs(actual[:7]-command)) > 0.12:
                    # Detect stalled or invalid motion.
                    raise RuntimeError("Arm tracking error")
                    # Stop advancing physics immediately.
                if stage in ("LIFT", "TRANSFER", "PLACE") and np.mean(actual[7:]) < radius-0.0018:
                    # Detect fingers closing into empty space.
                    raise RuntimeError("Grasp lost")
                    # Stop on grip loss.
            measured = positions()
            # Score the real motion at the stage boundary.
            delta = measured[selected, 2] - initial[selected, 2]
            # Measure actual vertical travel.
            result["lift_m"] = max(result["lift_m"], float(delta))
            # Track the highest measured endpoint.
            print("P8", stage, "fingers", actual[7:], "body", measured[selected], "hand", get_world_pose("/World/Panda/panda_hand")[0], flush=True)
            # Expose contact and height checks.
            if stage == "GRASP" and np.max(np.abs(actual[7:]-radius)) > 0.0018:
                # Check both encoders after closure.
                raise RuntimeError("Grasp failed")
                # Do not attempt to lift an empty grip.
            if stage == "LIFT":
                # Confirm that the object itself rose.
                result["grasp"] = bool(delta > 0.12)
                # Use the measured height to score pickup.
                if not result["grasp"]:
                    # Stop after an unsuccessful test lift.
                    raise RuntimeError("Insufficient lift")
                    # Prevent empty transfer.
            if stage == "PLACE":
                # Release before starting retreat.
                for step in range(hz//2):
                    # Wait for gravity to settle the free ball.
                    controller.apply_action(ArticulationAction(joint_positions=np.append(command, [0.04, 0.04])))
                    # Open without moving the arm.
                    tick += 1
                    # Include release time.
                    world.step(render=tick % 4 == 0 and record)
                    # Allow the released sphere to settle.
        final = measured[selected]
        # Evaluate the ball after the empty hand retracts.
        result["final_m"] = final.tolist()
        # Report the final measured coordinates.
        result["placed"] = bool(np.max(np.abs(final[:2]-DROP))+radius < 0.09 and abs(final[2]-radius) < 0.002)
        # Require the entire sphere inside the rim at table height.
        if not result["placed"]:
            # Treat a missed tray as a failed trial.
            raise RuntimeError("Placement failed")
            # Report the unsuccessful release.
    except Exception as error:
        # Save a reason for every aborted trial.
        result["error"] = str(error)
        # Preserve the exact diagnostic.
        raise
        # Prevent any further steps.
    finally:
        # Persist metrics on success and failure.
        result["seconds"] = tick/hz
        # Report physical time from the fixed clock.
        result["wall_seconds"] = time.perf_counter()-start
        # Include rendering and IK in elapsed time.
        filename = folder / (target["color"] + "_" + target["size"] + ".json")
        # Keep color results separate.
        filename.write_text(json.dumps(result, indent=2), encoding="utf-8")
        # Write the measured result.
        print("P8 RESULT", result, flush=True)
        # Expose failures even during fast shutdown.
