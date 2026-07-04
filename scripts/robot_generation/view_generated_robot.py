"""View one generated robot RSC pickle with the Rise Origin built-in viewer."""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import rise_origin as rs
from rise_origin import rsc
from rise_origin.runtime.viewer import Viewer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / "data" / "env" / "env_baseline.rsct"


def load_robot(path: Path):
    with path.open("rb") as handle:
        robot = pickle.load(handle)
    if not hasattr(robot, "bodies") or not hasattr(robot, "material_references"):
        raise TypeError(f"{path} does not look like a StructureVoxel RSC")
    robot.name = path.stem
    robot.origin_position = (0.0, 0.0, 0.0)
    robot.orientation = (0.0, 0.0, 0.0, 1.0)
    return robot


def load_world(env_path: Path, robot_path: Path) -> rsc.World:
    world = rsc.World()
    world.assemble_from([str(env_path)])
    world.name = f"{robot_path.stem}_view"
    world.entities.append(rs.RSC_EntityVariant(load_robot(robot_path)))
    return world


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load one generated robot .data file and view it in env_baseline.rsct."
    )
    parser.add_argument(
        "robot", type=Path, help="Path to one generated robot .data file."
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=DEFAULT_ENV_PATH,
        help="Path to the environment .rsct file.",
    )
    parser.add_argument(
        "--mode",
        choices=("interactive", "headless", "record"),
        default=os.environ.get("RISE_MODE", "interactive"),
    )
    parser.add_argument("--device", default=os.environ.get("RISE_DEVICE", "cuda:0"))
    parser.add_argument("--output", default="generated_robot.mp4")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples-per-pixel", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.env.exists():
        raise FileNotFoundError(f"Environment file not found: {args.env}")
    if not args.robot.exists():
        raise FileNotFoundError(f"Robot file not found: {args.robot}")

    world = load_world(args.env, args.robot)
    viewer = Viewer(
        "generated_robot_viewer",
        instance=(args.device, world),
        title=args.robot.stem,
        width=args.width,
        height=args.height,
        samples_per_pixel=args.samples_per_pixel,
        camera_position=(0.0, -1.0, 0.45),
        camera_focus=(0.0, 0.0, 0.16),
    )
    if args.mode == "record":
        viewer.run_record(args.output)
    elif args.mode == "headless":
        viewer.run_headless()
    else:
        viewer.run_interactive()
    viewer.wait()


if __name__ == "__main__":
    main()
