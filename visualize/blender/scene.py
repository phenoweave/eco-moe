import os
import bpy
import numpy as np
import blender.generate as generate
import blender.reader as reader
from math import cos, sin, sqrt
from mathutils import Vector
from typing import Callable, Tuple

# from sim.builder import SimBuilder


def _ensure_absolute_path(file_path: str, description: str = "file") -> str:
    """Validate and normalize a filesystem path.

    Converts a non-empty path string to an absolute path. This helper is used
    before reading HDF5 files, opening Blender files, and writing outputs so
    downstream Blender operators always receive absolute paths.

    Args:
        file_path: Path string to validate and convert.
        description: Human-readable path description used in error messages.

    Returns:
        Absolute path string.

    Raises:
        ValueError: If `file_path` is `None` or empty.
        TypeError: If `file_path` is not a string.
    """
    if file_path is None:
        raise ValueError(f"The {description} path cannot be None")

    if not isinstance(file_path, str):
        raise TypeError(
            f"The {description} path must be a string, got {type(file_path).__name__}"
        )

    if not file_path.strip():
        raise ValueError(f"The {description} path cannot be empty")

    # Convert to absolute path
    absolute_path = os.path.abspath(file_path)

    return absolute_path


def _get_structure_entity(
    hdf5_reader: reader.RiseOriginHDF5Reader, entity_name: str | None = None
) -> reader.StructureVoxelEntityRecord:
    """Return a structure entity from a Rise Origin HDF5 reader.

    If `entity_name` is provided, that exact entity is loaded and verified to
    be a `StructureVoxelEntityRecord`. If `entity_name` is omitted, the first
    structure voxel entity in `/entity` is returned. The optional behavior keeps
    older rendering scripts convenient for files that contain one robot, while
    still allowing explicit selection for multi-robot HDF5 files.

    Args:
        hdf5_reader: Open `RiseOriginHDF5Reader` instance.
        entity_name: Optional structure entity name to select.

    Returns:
        Selected structure voxel entity record.

    Raises:
        KeyError: If `entity_name` is missing from the file or no structure
            entity exists when `entity_name` is omitted.
        TypeError: If `entity_name` resolves to a non-structure entity.
    """
    if entity_name is not None:
        entity = hdf5_reader.entity(entity_name)
        if not isinstance(entity, reader.StructureVoxelEntityRecord):
            raise TypeError(f"Entity '{entity_name}' is not a structure voxel record.")
        return entity

    for name in hdf5_reader.entity_names():
        entity = hdf5_reader.entity(name)
        if isinstance(entity, reader.StructureVoxelEntityRecord):
            return entity

    raise KeyError("No structure voxel entity was found in the HDF5 file.")


def setup_scene(
    scene_blend_file_path=None, output_file_path=None, use_gpu: bool = True
):
    """Prepare the active Blender scene for robot rendering.

    Opens an existing `.blend` scene when `scene_blend_file_path` is provided.
    Otherwise, removes Blender's default cube from the current scene. The scene
    is configured to use metric units, the Cycles renderer, PNG image output,
    and optionally GPU rendering.

    Args:
        scene_blend_file_path: Optional `.blend` file to open before rendering.
        output_file_path: Optional image output path assigned to
            `bpy.context.scene.render.filepath`.
        use_gpu: Whether to enable the first available CUDA Cycles device.

    Raises:
        FileNotFoundError: If `scene_blend_file_path` is provided but missing.
        RuntimeError: If `use_gpu` is true and no Cycles device is available.
        TypeError: If path arguments are not strings.
        ValueError: If path arguments are empty.
    """
    if scene_blend_file_path is not None:
        # Ensure absolute path for opening blend file
        abs_blend_path = _ensure_absolute_path(
            scene_blend_file_path, "scene blend file"
        )

        # Check if file exists before trying to open
        if not os.path.exists(abs_blend_path):
            raise FileNotFoundError(f"Scene blend file not found: {abs_blend_path}")

        bpy.ops.wm.open_mainfile(filepath=abs_blend_path)
    else:
        # Get the object by name (default cube is named "Cube")
        cube = bpy.data.objects.get("Cube")

        # Check if the cube exists and delete it
        if cube:
            bpy.data.objects.remove(cube)

    # Set the unit system to 'METRIC'
    bpy.context.scene.unit_settings.system = "METRIC"

    # Set the unit scale to 1 (1 Blender unit = 1 meter)
    bpy.context.scene.unit_settings.scale_length = 1.0

    ## Set up rendering settings
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.render.image_settings.file_format = "PNG"

    if output_file_path is not None:
        # Ensure absolute path for output file
        abs_output_path = _ensure_absolute_path(output_file_path, "output file")

        # Ensure the directory exists
        output_dir = os.path.dirname(abs_output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        bpy.context.scene.render.filepath = abs_output_path

    if use_gpu:
        # Set to use GPU instead of CPU
        bpy.context.preferences.addons["cycles"].preferences.compute_device_type = (
            "CUDA"  # Use 'CUDA' for NVIDIA, 'OPTIX' for OptiX (NVIDIA RTX), or 'OPENCL' for AMD
        )
        bpy.context.preferences.addons["cycles"].preferences.refresh_devices()
        devices = bpy.context.preferences.addons["cycles"].preferences.devices

        if not devices:
            raise RuntimeError("Unsupported device type")

        # Enable all available GPU devices
        bpy.context.scene.cycles.device = "GPU"
        devices[0].use = True  # Enable all detected GPUs


def setup_robot_scene(
    h5_file_path: str,
    frame: int,
    color_domain: str = "poissons_strain",
    color_map: Callable[[np.ndarray], np.ndarray] = None,
    transform: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]] = None,
    mode: str = "voxels",
    opacity: float = 1.0,
    voxel_size: float = 0.01,
    entity_name: str | None = None,
):
    """Create a Blender collection containing a voxel robot frame.

    Reads a Rise Origin 0.2.1 HDF5 file through `RiseOriginHDF5Reader`, selects
    a structure entity, creates a `frame_<frame>` collection, and delegates
    robot mesh generation to `generate.generate_robot`.

    If `entity_name` is omitted, the first structure entity in the file is used.
    Provide `entity_name` when the HDF5 file contains multiple robot structures
    and a specific one should be rendered.

    Args:
        h5_file_path: Path to the Rise Origin HDF5 recorder output.
        frame: Simulation frame index to render.
        color_domain: Voxel color source passed to `generate_robot`.
        color_map: Optional function mapping scalar color values to RGB colors.
        transform: Optional function that transforms positions and
            orientations before mesh creation.
        mode: Robot rendering mode passed to `generate_robot`.
        opacity: Object opacity in the generated materials.
        voxel_size: Voxel size used for generated geometry.
        entity_name: Optional structure entity name to render.

    Raises:
        FileNotFoundError: If `h5_file_path` does not exist.
        KeyError: If no usable structure entity is found.
        TypeError: If `entity_name` selects a non-structure entity.
    """
    # Ensure absolute path for h5 file
    abs_h5_path = _ensure_absolute_path(h5_file_path, "h5 file")

    # Check if file exists
    if not os.path.exists(abs_h5_path):
        raise FileNotFoundError(f"H5 file not found: {abs_h5_path}")

    with reader.RiseOriginHDF5Reader(abs_h5_path) as r:
        structure_record = _get_structure_entity(r, entity_name)
        frame_collection = bpy.data.collections.new(f"frame_{frame}")
        bpy.context.scene.collection.children.link(frame_collection)

        generate.generate_robot(
            frame_collection,
            structure_record,
            frame,
            color_domain=color_domain,
            color_map=color_map,
            transform=transform,
            mode=mode,
            opacity=opacity,
            voxel_size=voxel_size,
        )


def setup_robot_abstract_scene(
    h5_file_path: str,
    frame: int,
    transform: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]] = None,
    opacity: float = 1.0,
    voxel_size: float = 0.01,
    draw_shell: bool = True,
    draw_bone: bool = True,
    draw_node: bool = True,
    draw_edge: bool = True,
    entity_name: str | None = None,
):
    """Create an abstract robot visualization for one simulation frame.

    Loads a structure entity from a Rise Origin HDF5 file and creates an
    abstract visualization with optional shell, bone, rigid-body node, and
    joint-edge layers. This is a higher-level diagnostic render than
    `setup_robot_scene`.

    If `entity_name` is omitted, the first structure entity in the file is used.
    Provide `entity_name` to select a specific robot from multi-entity files.

    Args:
        h5_file_path: Path to the Rise Origin HDF5 recorder output.
        frame: Simulation frame index to render.
        transform: Optional function that transforms positions and
            orientations before mesh creation.
        opacity: Object opacity in the generated materials.
        voxel_size: Voxel size used for generated geometry.
        draw_shell: Whether to render the soft-body shell layer.
        draw_bone: Whether to render rigid body segment geometry.
        draw_node: Whether to render rigid body center-of-mass nodes.
        draw_edge: Whether to render joint edges between rigid bodies.
        entity_name: Optional structure entity name to render.

    Raises:
        FileNotFoundError: If `h5_file_path` does not exist.
        KeyError: If no usable structure entity is found.
        TypeError: If `entity_name` selects a non-structure entity.
    """
    # Ensure absolute path for h5 file
    abs_h5_path = _ensure_absolute_path(h5_file_path, "h5 file")

    # Check if file exists
    if not os.path.exists(abs_h5_path):
        raise FileNotFoundError(f"H5 file not found: {abs_h5_path}")

    with reader.RiseOriginHDF5Reader(abs_h5_path) as r:
        structure_record = _get_structure_entity(r, entity_name)
        frame_collection = bpy.data.collections.new(f"frame_{frame}")
        bpy.context.scene.collection.children.link(frame_collection)

        generate.generate_robot_abstract(
            frame_collection,
            structure_record,
            frame,
            transform=transform,
            opacity=opacity,
            voxel_size=voxel_size,
            draw_shell=draw_shell,
            draw_bone=draw_bone,
            draw_node=draw_node,
            draw_edge=draw_edge,
        )


def setup_robot_abstract_scene_with_joint(
    h5_file_path: str,
    frame: int,
    transform: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]] = None,
    opacity: float = 1.0,
    voxel_size: float = 0.01,
    entity_name: str | None = None,
):
    """Create an abstract robot visualization that always includes joints.

    Loads a structure entity from a Rise Origin HDF5 file and delegates to
    `generate.generate_robot_abstract_with_joint`. This helper is intended for
    quick inspection of body segmentation, rigid body centers, and joint
    topology at a single simulation frame.

    If `entity_name` is omitted, the first structure entity in the file is used.
    Provide `entity_name` to select a specific robot from multi-entity files.

    Args:
        h5_file_path: Path to the Rise Origin HDF5 recorder output.
        frame: Simulation frame index to render.
        transform: Optional function that transforms positions and
            orientations before mesh creation.
        opacity: Object opacity in the generated materials.
        voxel_size: Voxel size used for generated geometry.
        entity_name: Optional structure entity name to render.

    Raises:
        FileNotFoundError: If `h5_file_path` does not exist.
        KeyError: If no usable structure entity is found.
        TypeError: If `entity_name` selects a non-structure entity.
    """
    # Ensure absolute path for h5 file
    abs_h5_path = _ensure_absolute_path(h5_file_path, "h5 file")

    # Check if file exists
    if not os.path.exists(abs_h5_path):
        raise FileNotFoundError(f"H5 file not found: {abs_h5_path}")

    with reader.RiseOriginHDF5Reader(abs_h5_path) as r:
        structure_record = _get_structure_entity(r, entity_name)
        frame_collection = bpy.data.collections.new(f"frame_{frame}")
        bpy.context.scene.collection.children.link(frame_collection)

        generate.generate_robot_abstract_with_joint(
            frame_collection,
            structure_record,
            frame,
            transform=transform,
            opacity=opacity,
            voxel_size=voxel_size,
        )


# def setup_robot_structure_scene(
#     builder: SimBuilder,
#     transform: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]] = None,
#     shell_color=(0, 0, 1),
#     voxel_size: float = 0.01,
# ):
#     robot_structure_collection = bpy.data.collections.new(f"robot_structure")
#     bpy.context.scene.collection.children.link(robot_structure_collection)
#     generate.generate_robot_structure(
#         robot_structure_collection,
#         builder,
#         transform=transform,
#         shell_color=shell_color,
#         voxel_size=voxel_size,
#     )


def setup_diagonal_camera(center: Tuple[float, float, float], distance: float):
    """Add an active camera looking at a point from the diagonal direction.

    Places a new camera at `(distance, distance, distance) / sqrt(3)` relative
    to `center`, rotates it to face `center`, and assigns it as the active
    scene camera.

    Args:
        center: World-space target point the camera should look at.
        distance: Distance from `center` to the camera.
    """
    # Ensure center is a Vector
    center_vector = Vector(center)

    # Calculate camera position at a diagonal direction from the center
    camera_position = center_vector + Vector((distance, distance, distance)) / sqrt(3)

    # Add a new camera object
    bpy.ops.object.camera_add(location=camera_position)

    # Get reference to the newly added camera
    camera = bpy.context.object

    # Set camera to look at the center point
    direction = camera_position - center_vector
    rot_quat = direction.to_track_quat("Z", "Y")

    # Apply the rotation to the camera
    camera.rotation_euler = rot_quat.to_euler()

    # Set the camera as the active camera
    bpy.context.scene.camera = camera


def setup_azimuth_camera(
    center: Tuple[float, float, float],
    distance: float,
    azimuth: float,
    elevation: float,
):
    """Add an active camera from spherical azimuth/elevation coordinates.

    Computes a camera position around `center` using the provided distance,
    azimuth, and elevation angles in radians. The camera is rotated to look at
    `center` and assigned as the active scene camera.

    Args:
        center: World-space target point the camera should look at.
        distance: Distance from `center` to the camera.
        azimuth: Horizontal camera angle in radians.
        elevation: Vertical camera angle in radians.
    """
    # Ensure center is a Vector
    center_vector = Vector(center)

    # Calculate the camera position based on azimuth and elevation angles
    x = center_vector.x + distance * cos(elevation) * cos(azimuth)
    y = center_vector.y + distance * cos(elevation) * sin(azimuth)
    z = center_vector.z + distance * sin(elevation)

    camera_position = Vector((x, y, z))

    # Add a new camera object at the calculated position
    bpy.ops.object.camera_add(location=camera_position)

    # Get reference to the newly added camera
    camera = bpy.context.object

    # Set the camera to look at the center point
    direction = camera_position - center_vector
    rot_quat = direction.to_track_quat("Z", "Y")

    # Apply the rotation to the camera
    camera.rotation_euler = rot_quat.to_euler()

    # Set the camera as the active camera
    bpy.context.scene.camera = camera


def main_collection():
    """Return the active scene's root collection.

    Returns:
        The root `bpy.types.Collection` for the active scene.
    """
    return bpy.context.scene.collection


def render():
    """Render the current scene to the configured still-image output path."""
    bpy.ops.render.render(write_still=True)


def save(scene_blend_file_path):
    """Save the current Blender scene to a `.blend` file.

    Converts the target path to an absolute path, creates the parent directory
    when needed, and writes the active Blender scene with
    `bpy.ops.wm.save_as_mainfile`.

    Args:
        scene_blend_file_path: Destination `.blend` file path.

    Raises:
        TypeError: If `scene_blend_file_path` is not a string.
        ValueError: If `scene_blend_file_path` is empty.
    """
    # Ensure absolute path for saving blend file
    abs_blend_path = _ensure_absolute_path(scene_blend_file_path, "scene blend file")

    # Ensure the directory exists
    save_dir = os.path.dirname(abs_blend_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    bpy.ops.wm.save_as_mainfile(filepath=abs_blend_path)
