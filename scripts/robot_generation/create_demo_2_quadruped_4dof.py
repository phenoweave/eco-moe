from typing import Tuple
import os
import pickle
import numpy as np
from scipy.ndimage import binary_dilation

from rise_origin import RSE_StructureVoxelConstraintType, RS_NULL_INDEX, rsc


def create_demo_2_quadruped_4dof(
    structure_name: str,
    position: Tuple[float, float, float],
    material_name: str,
    orientation: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    voxel_size: float = 0.01,
    is_fixed: bool = False,
) -> Tuple[rsc.entity.StructureVoxel, dict]:
    """
    Build one structure with one body (64x64x64 voxels) and 5 segments:
    - Segment 0: torso box 25x15x10 voxels centered in the body space
    - Segments 1..4: four rectangular legs attached under torso corners
    - Four hip hinge joints (torso to each leg)
    """

    # Body voxel grid size
    x_voxels = 64
    y_voxels = 64
    z_voxels = 22

    # Initialize structure arrays
    is_not_empty = np.zeros((x_voxels, y_voxels, z_voxels), dtype=bool)
    is_rigid = np.zeros((x_voxels, y_voxels, z_voxels), dtype=bool)
    segment_id = np.zeros((x_voxels, y_voxels, z_voxels), dtype=int)
    material_grid = np.full((x_voxels, y_voxels, z_voxels), RS_NULL_INDEX, dtype=int)
    segment_grid = np.full((x_voxels, y_voxels, z_voxels), RS_NULL_INDEX, dtype=int)

    def center_index(n: int) -> float:
        return (n - 1) / 2.0

    def centered_range(total_n: int, box_n: int) -> Tuple[int, int]:
        c = center_index(total_n)
        # print(f"center index: {c}")
        start = int(np.floor(c - (box_n - 1) / 2.0))
        end = start + box_n - 1
        start = max(0, min(start, total_n - box_n))
        end = min(total_n - 1, start + box_n - 1)
        return start, end

    # # Torso dimensions:
    # torso_x, torso_y, torso_z = 23, 19, 8
    # # Legs dimensions:
    # leg_x, leg_y, leg_z = 4, 4, 18

    # Torso dimensions:
    torso_x, torso_y, torso_z = 35, 25, 2
    # Legs dimensions:
    leg_x, leg_y, leg_z = 4, 4, 20

    tx0, tx1 = centered_range(x_voxels, torso_x)
    ty0, ty1 = centered_range(y_voxels, torso_y)
    tz0, tz1 = 19, 20

    for ix in range(tx0, tx1 + 1):
        for iy in range(ty0, ty1 + 1):
            for iz in range(tz0, tz1 + 1):
                material_grid[ix, iy, iz] = 1
                segment_grid[ix, iy, iz] = 1  # Torso segment 1
                # structure arrays
                is_rigid[ix, iy, iz] = True
                segment_id[ix, iy, iz] = 1  # torso labeled as segment 1

    def range_from_center(center_ix: int, length: int, total_n: int) -> Tuple[int, int]:
        start = int(np.floor(center_ix - (length - 1) / 2.0))
        start = max(0, min(start, total_n - length))
        end = start + length - 1
        return start, end

    # Corner centers on the torso bottom face
    c_x = center_index(x_voxels)
    c_y = center_index(y_voxels)
    c_z = center_index(z_voxels)

    # Use exact torso edges for leg placement
    corner_centers = [
        (tx0, ty0),  # front-left
        (tx1, ty0),  # front-right
        (tx0, ty1),  # back-left
        (tx1, ty1),  # back-right
    ]

    # Place leg attachment at the torso's mid-plane along Z
    leg_top_z = 20
    leg_bottom_z = max(0, leg_top_z - (leg_z - 1))

    for leg_idx, (cx_leg, cy_leg) in enumerate(corner_centers, start=1):
        # Keep X placement centered near the torso edge; shift only along Y outward
        lx0, lx1 = range_from_center(cx_leg, leg_x, x_voxels)

        # Compute Y-range adjacent to the torso outer face (shift outward)
        if cy_leg == ty0:
            # Outward in -Y
            ly1 = max(0, ty0 - 1)
            ly0 = max(0, ly1 - (leg_y - 1))
        else:
            # Outward in +Y
            ly0 = min(y_voxels - 1, ty1 + 1)
            ly1 = min(y_voxels - 1, ly0 + (leg_y - 1))
        for ix in range(lx0, lx1 + 1):
            for iy in range(ly0, ly1 + 1):
                for iz in range(leg_bottom_z, leg_top_z + 1):
                    material_grid[ix, iy, iz] = 1
                    segment_grid[ix, iy, iz] = leg_idx + 1  # Legs 2..5
                    # structure arrays
                    is_rigid[ix, iy, iz] = True
                    segment_id[ix, iy, iz] = leg_idx + 1  # legs labeled 2..5

        # Create a 1-voxel dilation layer around rigid voxels as occupied (is_not_empty)
    is_not_empty = binary_dilation(is_rigid, iterations=1)

    # Fill soft voxels (dilated but not rigid)
    for ix in range(x_voxels):
        for iy in range(y_voxels):
            for iz in range(z_voxels):
                if is_not_empty[ix, iy, iz] and not is_rigid[ix, iy, iz]:
                    material_grid[ix, iy, iz] = 0
                    segment_grid[ix, iy, iz] = 0  # Soft matrix

    hip_soft_exclusion_coords = [
        (11, 16, 19),
        (11, 16, 20),
        (11, 17, 18),
        (11, 17, 19),
        (11, 17, 20),
        (11, 18, 17),
        (11, 18, 18),
        (11, 18, 19),
        (11, 18, 20),
        (11, 44, 17),
        (11, 44, 18),
        (11, 44, 19),
        (11, 44, 20),
        (11, 45, 18),
        (11, 45, 19),
        (11, 45, 20),
        (11, 46, 19),
        (11, 46, 20),
        (12, 16, 21),
        (12, 17, 21),
        (12, 18, 21),
        (12, 19, 17),
        (12, 19, 18),
        (12, 19, 19),
        (12, 19, 20),
        (12, 43, 17),
        (12, 43, 18),
        (12, 43, 19),
        (12, 43, 20),
        (12, 44, 21),
        (12, 45, 21),
        (12, 46, 21),
        (13, 16, 21),
        (13, 17, 21),
        (13, 18, 21),
        (13, 19, 17),
        (13, 19, 18),
        (13, 19, 19),
        (13, 19, 20),
        (13, 20, 19),
        (13, 20, 20),
        (13, 21, 19),
        (13, 21, 20),
        (13, 22, 19),
        (13, 22, 20),
        (13, 23, 20),
        (13, 39, 20),
        (13, 40, 19),
        (13, 40, 20),
        (13, 41, 19),
        (13, 41, 20),
        (13, 42, 19),
        (13, 42, 20),
        (13, 43, 17),
        (13, 43, 18),
        (13, 43, 19),
        (13, 43, 20),
        (13, 44, 21),
        (13, 45, 21),
        (13, 46, 21),
        (14, 14, 20),
        (14, 15, 21),
        (14, 16, 21),
        (14, 17, 21),
        (14, 18, 21),
        (14, 19, 17),
        (14, 19, 18),
        (14, 19, 21),
        (14, 20, 18),
        (14, 20, 21),
        (14, 21, 18),
        (14, 21, 21),
        (14, 22, 18),
        (14, 22, 21),
        (14, 23, 21),
        (14, 39, 21),
        (14, 40, 18),
        (14, 40, 21),
        (14, 41, 18),
        (14, 41, 21),
        (14, 42, 18),
        (14, 42, 21),
        (14, 43, 17),
        (14, 43, 18),
        (14, 43, 21),
        (14, 44, 21),
        (14, 45, 21),
        (14, 46, 21),
        (14, 47, 21),
        (14, 48, 20),
        (15, 16, 21),
        (15, 17, 21),
        (15, 18, 21),
        (15, 19, 17),
        (15, 19, 18),
        (15, 19, 21),
        (15, 20, 18),
        (15, 20, 21),
        (15, 21, 18),
        (15, 21, 21),
        (15, 22, 18),
        (15, 22, 21),
        (15, 40, 18),
        (15, 40, 21),
        (15, 41, 18),
        (15, 41, 21),
        (15, 42, 18),
        (15, 42, 21),
        (15, 43, 17),
        (15, 43, 18),
        (15, 43, 21),
        (15, 44, 21),
        (15, 45, 21),
        (15, 46, 21),
        (16, 16, 18),
        (16, 16, 19),
        (16, 16, 20),
        (16, 17, 17),
        (16, 17, 18),
        (16, 17, 19),
        (16, 17, 20),
        (16, 18, 17),
        (16, 18, 18),
        (16, 18, 19),
        (16, 18, 20),
        (16, 19, 18),
        (16, 19, 21),
        (16, 20, 18),
        (16, 20, 21),
        (16, 21, 18),
        (16, 21, 21),
        (16, 22, 18),
        (16, 22, 21),
        (16, 40, 18),
        (16, 40, 21),
        (16, 41, 18),
        (16, 41, 21),
        (16, 42, 18),
        (16, 42, 21),
        (16, 43, 18),
        (16, 43, 21),
        (16, 44, 17),
        (16, 44, 18),
        (16, 44, 19),
        (16, 44, 20),
        (16, 45, 17),
        (16, 45, 18),
        (16, 45, 19),
        (16, 45, 20),
        (16, 46, 18),
        (16, 46, 19),
        (16, 46, 20),
        (17, 18, 19),
        (17, 18, 20),
        (17, 19, 18),
        (17, 19, 21),
        (17, 20, 18),
        (17, 20, 21),
        (17, 21, 18),
        (17, 21, 21),
        (17, 41, 18),
        (17, 41, 21),
        (17, 42, 18),
        (17, 42, 21),
        (17, 43, 18),
        (17, 43, 21),
        (17, 44, 19),
        (17, 44, 20),
        (18, 18, 20),
        (18, 19, 21),
        (18, 43, 21),
        (18, 44, 20),
        (44, 18, 20),
        (44, 19, 21),
        (44, 43, 21),
        (44, 44, 20),
        (45, 16, 19),
        (45, 16, 20),
        (45, 17, 18),
        (45, 17, 19),
        (45, 17, 20),
        (45, 18, 17),
        (45, 18, 18),
        (45, 18, 19),
        (45, 18, 20),
        (45, 19, 18),
        (45, 19, 21),
        (45, 20, 18),
        (45, 20, 21),
        (45, 21, 18),
        (45, 21, 21),
        (45, 41, 18),
        (45, 41, 21),
        (45, 42, 18),
        (45, 42, 21),
        (45, 43, 18),
        (45, 43, 21),
        (45, 44, 17),
        (45, 44, 18),
        (45, 44, 19),
        (45, 44, 20),
        (45, 45, 18),
        (45, 45, 19),
        (45, 45, 20),
        (45, 46, 19),
        (45, 46, 20),
        (46, 16, 21),
        (46, 17, 21),
        (46, 18, 21),
        (46, 19, 17),
        (46, 19, 18),
        (46, 19, 21),
        (46, 20, 18),
        (46, 20, 21),
        (46, 21, 18),
        (46, 21, 21),
        (46, 22, 18),
        (46, 22, 21),
        (46, 40, 18),
        (46, 40, 21),
        (46, 41, 18),
        (46, 41, 21),
        (46, 42, 18),
        (46, 42, 21),
        (46, 43, 17),
        (46, 43, 18),
        (46, 43, 21),
        (46, 44, 21),
        (46, 45, 21),
        (46, 46, 21),
        (47, 16, 21),
        (47, 17, 21),
        (47, 18, 21),
        (47, 19, 17),
        (47, 19, 18),
        (47, 19, 21),
        (47, 20, 18),
        (47, 20, 21),
        (47, 21, 18),
        (47, 21, 21),
        (47, 22, 18),
        (47, 22, 21),
        (47, 40, 18),
        (47, 40, 21),
        (47, 41, 18),
        (47, 41, 21),
        (47, 42, 18),
        (47, 42, 21),
        (47, 43, 17),
        (47, 43, 18),
        (47, 43, 21),
        (47, 44, 21),
        (47, 45, 21),
        (47, 46, 21),
        (48, 14, 20),
        (48, 15, 21),
        (48, 16, 21),
        (48, 17, 21),
        (48, 18, 21),
        (48, 19, 17),
        (48, 19, 18),
        (48, 19, 21),
        (48, 20, 18),
        (48, 20, 21),
        (48, 21, 18),
        (48, 21, 21),
        (48, 22, 18),
        (48, 22, 21),
        (48, 23, 21),
        (48, 39, 21),
        (48, 40, 18),
        (48, 40, 21),
        (48, 41, 18),
        (48, 41, 21),
        (48, 42, 18),
        (48, 42, 21),
        (48, 43, 17),
        (48, 43, 18),
        (48, 43, 21),
        (48, 44, 21),
        (48, 45, 21),
        (48, 46, 21),
        (48, 47, 21),
        (48, 48, 20),
        (49, 16, 21),
        (49, 17, 21),
        (49, 18, 21),
        (49, 19, 17),
        (49, 19, 18),
        (49, 19, 19),
        (49, 19, 20),
        (49, 20, 19),
        (49, 20, 20),
        (49, 21, 19),
        (49, 21, 20),
        (49, 22, 19),
        (49, 22, 20),
        (49, 23, 20),
        (49, 39, 20),
        (49, 40, 19),
        (49, 40, 20),
        (49, 41, 19),
        (49, 41, 20),
        (49, 42, 19),
        (49, 42, 20),
        (49, 43, 17),
        (49, 43, 18),
        (49, 43, 19),
        (49, 43, 20),
        (49, 44, 21),
        (49, 45, 21),
        (49, 46, 21),
        (50, 16, 18),
        (50, 16, 19),
        (50, 16, 20),
        (50, 17, 17),
        (50, 17, 18),
        (50, 17, 19),
        (50, 17, 20),
        (50, 18, 17),
        (50, 18, 18),
        (50, 18, 19),
        (50, 18, 20),
        (50, 44, 17),
        (50, 44, 18),
        (50, 44, 19),
        (50, 44, 20),
        (50, 45, 17),
        (50, 45, 18),
        (50, 45, 19),
        (50, 45, 20),
        (50, 46, 18),
        (50, 46, 19),
        (50, 46, 20),
    ]
    for ix, iy, iz in hip_soft_exclusion_coords:
        material_grid[ix, iy, iz] = RS_NULL_INDEX
        segment_grid[ix, iy, iz] = RS_NULL_INDEX
        is_not_empty[ix, iy, iz] = False

    body_rsc = rsc.entity.StructureVoxelBody.from_grid(
        is_not_empty,
        material_grid=material_grid,
        segment_grid=segment_grid,
        voxel_size=voxel_size,
        relative_origin_position=(0.0, 0.0, 0.0),
        relative_orientation=(0.0, 0.0, 0.0, 1.0),
    )

    # Hip joints: hinge between torso (0) and each leg (1..4)
    def voxel_to_local(ix: int, iy: int, iz: int) -> Tuple[float, float, float]:
        return (
            ix * voxel_size,
            iy * voxel_size,
            iz * voxel_size,
        )

    hip_voxel_anchors = [
        (15.0, 21.6, 22.0),
        (49.0, 21.9, 22.0),
        (15.0, 45.4, 22.0),
        (49.0, 45.35, 22.0),
    ]

    constraint_rscs = []
    for signal_sid, (ax, ay, az) in enumerate(hip_voxel_anchors):
        anchor = voxel_to_local(ax, ay, az)
        # Hinge around local Y axis for hip swing
        if signal_sid < 2:
            # First two joints keep current orientation
            hinge_axis = (0.0, 1.0, 0.0)
        else:
            # Last two joints face opposite direction
            hinge_axis = (0.0, -1.0, 0.0)
        constraint_rscs.append(
            rsc.entity.StructureVoxelConstraint(
                RSE_StructureVoxelConstraintType.RSE_STRUCTURE_VOXEL_HINGE_JOINT,
                a_body_sid=0,
                b_body_sid=0,
                a_segment_bid=1,  # Torso
                b_segment_bid=signal_sid + 2,  # Legs 2..5
                relative_anchor=anchor,
                hinge_signal_sid=signal_sid,
                hinge_relative_axis=hinge_axis,
                hinge_min=-1.5,
                hinge_max=1.5,
                hinge_max_torque=8.0,
            )
        )

    structure_rsc = rsc.entity.StructureVoxel(
        structure_name,
        origin_position=position,
        orientation=orientation,
        material_references=[material_name, "material_1"],
        is_fixed=is_fixed,
        bodies=[body_rsc],
        constraints=constraint_rscs,
        signal=rsc.entity.StructureVoxelSignal(
            hinge_signal_num=4,
        ),
    )

    # Build connections in the same format as sim/builder.py
    # components use segment labels from segment_id (torso=1, legs=2..5)
    # position is in voxel indices; axis is hinge axis in local voxel frame
    connections = []
    for i, (ax, ay, az) in enumerate(hip_voxel_anchors):
        connections.append(
            {
                "components": (1, i + 2),
                "position": np.array([float(ax), float(ay), float(az)], dtype=float),
                "axis": np.array([0.0, (1.0 if i < 2 else -1.0), 0.0], dtype=float),
                "size": float(leg_x * leg_y),
            }
        )

    structure = {
        "is_not_empty": is_not_empty,
        "is_rigid": is_rigid,
        "segment_id": segment_id,
        "connections": connections,
    }

    # print(f"structure: {structure}")
    # print(f"is_not_empty: {is_not_empty}")
    # print(f"is_rigid: {is_rigid}")
    # print(f"segment_id: {segment_id}")

    return structure_rsc, structure


def visualize_body_voxels_plotly(
    body_rsc: rsc.entity.StructureVoxelBody,
    voxel_size: float,
    output_html_path: str,
    title: str | None = None,
) -> None:
    """
    Visualize occupied voxels in a body RSC, colored by segment_bid, and save to HTML.

    Args:
        body_rsc: Body RSC containing voxel grid and segment assignments.
        voxel_size: Size of a single voxel (meters), used to scale coordinates.
        output_html_path: Path to save the interactive HTML visualization.
        title: Optional plot title.
    """
    x_voxels = int(body_rsc.x_voxels)
    y_voxels = int(body_rsc.y_voxels)
    z_voxels = int(body_rsc.z_voxels)

    # Use voxel-space origin (0,0,0) for coordinates

    # Collect points per segment id
    segment_to_points = {}
    for linear_idx, segment_id in enumerate(body_rsc.segment_bid):
        if segment_id == RS_NULL_INDEX:
            continue
        # Recover 3D indices from flattened index
        ix = linear_idx % x_voxels
        iy = (linear_idx // x_voxels) % y_voxels
        iz = linear_idx // (x_voxels * y_voxels)

        x = ix * voxel_size
        y = iy * voxel_size
        z = iz * voxel_size

        if segment_id not in segment_to_points:
            segment_to_points[segment_id] = {"x": [], "y": [], "z": []}
        segment_to_points[segment_id]["x"].append(x)
        segment_to_points[segment_id]["y"].append(y)
        segment_to_points[segment_id]["z"].append(z)

    if not segment_to_points:
        fig = go.Figure()
        fig.update_layout(title=title or "No occupied voxels to display")
        fig.write_html(output_html_path, include_plotlyjs="cdn", auto_open=False)
        return

    # Build a color palette large enough for all segments
    palette = (
        list(plotly_qualitative.Plotly)
        + list(plotly_qualitative.D3)
        + getattr(plotly_qualitative, "Dark24", [])
        + getattr(plotly_qualitative, "Set3", [])
    )

    traces = []
    for idx, segment_id in enumerate(sorted(segment_to_points.keys())):
        color = palette[idx % len(palette)] if palette else None
        pts = segment_to_points[segment_id]
        traces.append(
            go.Scatter3d(
                x=pts["x"],
                y=pts["y"],
                z=pts["z"],
                mode="markers",
                name=f"segment {segment_id}",
                marker=dict(size=3, color=color, opacity=0.9),
            )
        )

    # Add origin point and XYZ unit frame
    # Determine a reasonable axis length based on current geometry extents
    all_x = []
    all_y = []
    all_z = []
    for pts in segment_to_points.values():
        all_x.extend(pts["x"])  # type: ignore[arg-type]
        all_y.extend(pts["y"])  # type: ignore[arg-type]
        all_z.extend(pts["z"])  # type: ignore[arg-type]

    if all_x and all_y and all_z:
        extent_x = max(all_x) - min(all_x)
        extent_y = max(all_y) - min(all_y)
        extent_z = max(all_z) - min(all_z)
        max_extent = max(extent_x, extent_y, extent_z)
    else:
        max_extent = max(x_voxels, y_voxels, z_voxels) * voxel_size

    axis_len = max(2.0 * voxel_size, 0.15 * max_extent)

    # Origin marker
    traces.append(
        go.Scatter3d(
            x=[0.0],
            y=[0.0],
            z=[0.0],
            mode="markers",
            name="origin",
            marker=dict(size=5, color="black", opacity=1.0),
        )
    )

    # XYZ axes lines
    traces.append(
        go.Scatter3d(
            x=[0.0, axis_len],
            y=[0.0, 0.0],
            z=[0.0, 0.0],
            mode="lines+markers+text",
            text=["", "X"],
            textposition="top center",
            name="X axis",
            line=dict(color="red", width=6),
            marker=dict(size=2, color="red"),
        )
    )
    traces.append(
        go.Scatter3d(
            x=[0.0, 0.0],
            y=[0.0, axis_len],
            z=[0.0, 0.0],
            mode="lines+markers+text",
            text=["", "Y"],
            textposition="top center",
            name="Y axis",
            line=dict(color="green", width=6),
            marker=dict(size=2, color="green"),
        )
    )
    traces.append(
        go.Scatter3d(
            x=[0.0, 0.0],
            y=[0.0, 0.0],
            z=[0.0, axis_len],
            mode="lines+markers+text",
            text=["", "Z"],
            textposition="top center",
            name="Z axis",
            line=dict(color="blue", width=6),
            marker=dict(size=2, color="blue"),
        )
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title or "Body voxels by segment",
        scene=dict(
            xaxis=dict(visible=True, showticklabels=True, title="X"),
            yaxis=dict(visible=True, showticklabels=True, title="Y"),
            zaxis=dict(visible=True, showticklabels=True, title="Z"),
            aspectmode="data",
        ),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )

    fig.write_html(output_html_path, include_plotlyjs="cdn", auto_open=False)


def visualize_boolean_voxels_plotly(
    mask: np.ndarray,
    voxel_size: float,
    output_html_path: str,
    title: str | None = None,
) -> None:
    """
    Visualize a 3D boolean voxel mask using Plotly as a point cloud.

    Args:
        mask: Boolean array of shape (x, y, z).
        voxel_size: Size of a single voxel (meters).
        output_html_path: Path to save the HTML visualization.
        title: Optional title.
    """
    assert mask.ndim == 3, "mask must be 3D"
    x_voxels, y_voxels, z_voxels = mask.shape

    ix, iy, iz = np.nonzero(mask)
    if ix.size == 0:
        fig = go.Figure()
        fig.update_layout(title=title or "No voxels to display")
        fig.write_html(output_html_path, include_plotlyjs="cdn", auto_open=False)
        return

    x = ix.astype(float) * voxel_size
    y = iy.astype(float) * voxel_size
    z = iz.astype(float) * voxel_size

    extent_x = float(np.max(x) - np.min(x)) if x.size else 0.0
    extent_y = float(np.max(y) - np.min(y)) if y.size else 0.0
    extent_z = float(np.max(z) - np.min(z)) if z.size else 0.0
    max_extent = max(extent_x, extent_y, extent_z)
    if max_extent == 0.0:
        max_extent = max(x_voxels, y_voxels, z_voxels) * voxel_size
    axis_len = max(2.0 * voxel_size, 0.15 * max_extent)

    traces = [
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="markers",
            name="voxels",
            marker=dict(size=3, color="#1f77b4", opacity=0.9),
        ),
        go.Scatter3d(
            x=[0.0],
            y=[0.0],
            z=[0.0],
            mode="markers",
            name="origin",
            marker=dict(size=5, color="black", opacity=1.0),
        ),
        go.Scatter3d(
            x=[0.0, axis_len],
            y=[0.0, 0.0],
            z=[0.0, 0.0],
            mode="lines+markers+text",
            text=["", "X"],
            textposition="top center",
            name="X axis",
            line=dict(color="red", width=6),
            marker=dict(size=2, color="red"),
        ),
        go.Scatter3d(
            x=[0.0, 0.0],
            y=[0.0, axis_len],
            z=[0.0, 0.0],
            mode="lines+markers+text",
            text=["", "Y"],
            textposition="top center",
            name="Y axis",
            line=dict(color="green", width=6),
            marker=dict(size=2, color="green"),
        ),
        go.Scatter3d(
            x=[0.0, 0.0],
            y=[0.0, 0.0],
            z=[0.0, axis_len],
            mode="lines+markers+text",
            text=["", "Z"],
            textposition="top center",
            name="Z axis",
            line=dict(color="blue", width=6),
            marker=dict(size=2, color="blue"),
        ),
    ]

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title or "Boolean voxel mask",
        scene=dict(
            xaxis=dict(visible=True, showticklabels=True, title="X"),
            yaxis=dict(visible=True, showticklabels=True, title="Y"),
            zaxis=dict(visible=True, showticklabels=True, title="Z"),
            aspectmode="data",
        ),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )

    fig.write_html(output_html_path, include_plotlyjs="cdn", auto_open=False)


if __name__ == "__main__":
    structure_rsc, structure = create_demo_2_quadruped_4dof(
        "demo_2_quadruped_4dof", (0.0, 0.0, 0.0), "material_0"
    )

    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data",
        "robots",
        "demo_2_quadruped_4dof.data",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(structure_rsc, f)
    print(f"Robot RSC saved to: {output_path}")
