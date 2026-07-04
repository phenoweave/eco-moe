from __future__ import annotations

from typing import Any

import h5py
import numpy as np


_TIME_FIELDS = ("step", "time_point")

_VOXEL_FIELDS = (
    "voxel_num",
    "voxel_offset",
    "body_sid",
    "voxel_sid",
    "segment_bid",
    "index_xyz",
    "connectivity",
    "is_surface",
    "is_rigid",
    "material",
    "expansion",
    "orientation",
    "position",
    "ppp_offset",
    "nnn_offset",
    "linear_velocity",
    "angular_velocity",
    "poissons_strain",
)

_LINK_FIELDS = (
    "link_num",
    "link_offset",
    "voxel_neg_sid",
    "voxel_pos_sid",
    "is_failed",
    "strain",
    "stress",
)

_RIGID_BODY_FIELDS = (
    "rigid_body_num",
    "rigid_body_offset",
    "rigid_body_sid",
    "body_sid",
    "segment_bid",
    "mass",
    "orientation",
    "com",
    "linear_velocity",
    "angular_velocity",
)

_JOINT_FIELDS = (
    "joint_num",
    "joint_offset",
    "rigid_body_a_sid",
    "rigid_body_b_sid",
    "type",
    "position",
    "axis",
    "hinge_signal_sid",
    "hinge_min",
    "hinge_max",
    "hinge_angle",
    "hinge_torque",
    "prismatic_signal_sid",
    "prismatic_min",
    "prismatic_max",
    "prismatic_distance",
    "prismatic_force",
)

_RGB_FIELDS = ("pixel",)

_CAMERA_STATE_FIELDS = (
    "position",
    "orientation",
    "focus_distance",
    "field_of_view",
)

_VECTOR_WIDTHS = {
    "index_xyz": 3,
    "orientation": 4,
    "position": 3,
    "ppp_offset": 3,
    "nnn_offset": 3,
    "linear_velocity": 3,
    "angular_velocity": 3,
    "poissons_strain": 3,
    "com": 3,
    "axis": 3,
}

_STRUCTURE_FRAME_GROUPS = {"voxel", "link", "rigid_body", "joint"}
_CAMERA_FRAME_GROUPS = {"rgb", "camera_state"}


def _reshape_vector_field(name: str, value: np.ndarray) -> np.ndarray:
    width = _VECTOR_WIDTHS.get(name)
    if width is None:
        return value
    if value.ndim == 1 and value.size % width == 0:
        return value.reshape(-1, width)
    return value


def _filter_frame_data(
    frame_data: dict[str, np.ndarray], mask: np.ndarray
) -> dict[str, np.ndarray]:
    item_count = len(mask)
    return {
        key: (
            value[mask]
            if isinstance(value, np.ndarray) and value.shape[:1] == (item_count,)
            else value
        )
        for key, value in frame_data.items()
    }


class _FrameGroup:
    def __init__(
        self,
        group: h5py.Group,
        fields: tuple[str, ...],
        *,
        count_field: str | None = None,
        offset_field: str | None = None,
    ):
        self.group = group
        self.fields = fields
        self.count_field = count_field
        self.offset_field = offset_field
        self._validate()

    def _validate(self) -> None:
        missing = [field for field in self.fields if field not in self.group]
        if missing:
            missing_text = ", ".join(missing)
            raise KeyError(f"{self.group.name} is missing datasets: {missing_text}")

    @property
    def frame_count(self) -> int:
        if self.count_field is not None:
            return len(self.group[self.count_field])
        first_field = self.fields[0]
        return len(self.group[first_field])

    def dataset(self, name: str) -> h5py.Dataset:
        if name not in self.fields:
            raise KeyError(f"{name!r} is not a dataset in {self.group.name}")
        return self.group[name]

    def read_dataset(self, name: str) -> np.ndarray:
        return _reshape_vector_field(name, self.dataset(name)[:])

    def read(self, frame_index: int | None = None) -> dict[str, np.ndarray]:
        if frame_index is None:
            return {field: self.read_dataset(field) for field in self.fields}

        self._validate_frame_index(frame_index)
        if self.count_field is None:
            return {
                field: _reshape_vector_field(field, self.group[field][frame_index])
                for field in self.fields
            }

        count = int(self.group[self.count_field][frame_index])
        offset = int(self.group[self.offset_field][frame_index])
        item_slice = slice(offset, offset + count)

        data = {
            self.count_field: np.asarray(count),
            self.offset_field: np.asarray(offset),
        }
        for field in self.fields:
            if field in (self.count_field, self.offset_field):
                continue
            data[field] = _reshape_vector_field(field, self.group[field][item_slice])
        return data

    def frame(self, frame_index: int) -> dict[str, np.ndarray]:
        return self.read(frame_index)

    def _validate_frame_index(self, frame_index: int) -> None:
        if frame_index < 0 or frame_index >= self.frame_count:
            raise IndexError(
                f"frame index {frame_index} is out of range for {self.group.name} "
                f"with {self.frame_count} frames"
            )

    def __getattr__(self, name: str) -> np.ndarray:
        if name in self.fields:
            return self.read_dataset(name)
        raise AttributeError(name)


class StructureVoxelEntityRecord:
    def __init__(self, name: str, group: h5py.Group):
        self.name = name
        self.group = group
        self.frames = group["frames"]
        self.time = _FrameGroup(self.frames["time"], _TIME_FIELDS)
        self.voxel = self._optional_frame_group(
            "voxel",
            _VOXEL_FIELDS,
            count_field="voxel_num",
            offset_field="voxel_offset",
        )
        self.link = self._optional_frame_group(
            "link",
            _LINK_FIELDS,
            count_field="link_num",
            offset_field="link_offset",
        )
        self.rigid_body = self._optional_frame_group(
            "rigid_body",
            _RIGID_BODY_FIELDS,
            count_field="rigid_body_num",
            offset_field="rigid_body_offset",
        )
        self.joint = self._optional_frame_group(
            "joint",
            _JOINT_FIELDS,
            count_field="joint_num",
            offset_field="joint_offset",
        )

    def _optional_frame_group(
        self,
        name: str,
        fields: tuple[str, ...],
        *,
        count_field: str,
        offset_field: str,
    ) -> _FrameGroup | None:
        if name not in self.frames:
            return None
        return _FrameGroup(
            self.frames[name],
            fields,
            count_field=count_field,
            offset_field=offset_field,
        )

    @property
    def frame_count(self) -> int:
        return self.time.frame_count

    def read_time_steps(self) -> tuple[np.ndarray, np.ndarray]:
        time = self.time.read()
        return time["step"], time["time_point"]

    def read_voxel_data(self, frame_index: int | None = None) -> dict[str, np.ndarray]:
        return self._require_group("voxel").read(frame_index)

    def read_link_data(self, frame_index: int | None = None) -> dict[str, np.ndarray]:
        return self._require_group("link").read(frame_index)

    def read_rigid_body_data(
        self, frame_index: int | None = None
    ) -> dict[str, np.ndarray]:
        return self._require_group("rigid_body").read(frame_index)

    def read_joint_data(self, frame_index: int | None = None) -> dict[str, np.ndarray]:
        return self._require_group("joint").read(frame_index)

    def read_frame(
        self, frame_index: int, bodies: list[int] | None = None
    ) -> dict[str, Any]:
        self.time._validate_frame_index(frame_index)
        data: dict[str, Any] = {"time": self.time.frame(frame_index)}

        if self.voxel is not None:
            data["voxel"] = self.voxel.frame(frame_index)
        if self.link is not None:
            data["link"] = self.link.frame(frame_index)
        if self.rigid_body is not None:
            data["rigid_body"] = self.rigid_body.frame(frame_index)
        if self.joint is not None:
            data["joint"] = self.joint.frame(frame_index)

        if bodies is not None:
            self._filter_bodies(data, bodies)

        return data

    def _filter_bodies(self, data: dict[str, Any], bodies: list[int]) -> None:
        if "voxel" in data:
            voxel_mask = np.isin(data["voxel"]["body_sid"], bodies)
            data["voxel"] = _filter_frame_data(data["voxel"], voxel_mask)

        if "rigid_body" in data:
            rigid_body_mask = np.isin(data["rigid_body"]["body_sid"], bodies)
            data["rigid_body"] = _filter_frame_data(
                data["rigid_body"], rigid_body_mask
            )

        if "link" in data and "voxel" in data:
            voxel_sids = data["voxel"]["voxel_sid"]
            link_mask = np.isin(data["link"]["voxel_pos_sid"], voxel_sids) & np.isin(
                data["link"]["voxel_neg_sid"], voxel_sids
            )
            data["link"] = _filter_frame_data(data["link"], link_mask)

        if "joint" in data and "rigid_body" in data:
            rigid_body_sids = data["rigid_body"]["rigid_body_sid"]
            joint_mask = np.isin(
                data["joint"]["rigid_body_a_sid"], rigid_body_sids
            ) & np.isin(data["joint"]["rigid_body_b_sid"], rigid_body_sids)
            data["joint"] = _filter_frame_data(data["joint"], joint_mask)

    def _require_group(self, name: str) -> _FrameGroup:
        frame_group = getattr(self, name)
        if frame_group is None:
            raise KeyError(f"{self.name!r} does not contain frames/{name}")
        return frame_group

    def __len__(self) -> int:
        return self.frame_count


class CameraPerspectiveEntityRecord:
    def __init__(self, name: str, group: h5py.Group):
        self.name = name
        self.group = group
        self.frames = group["frames"]
        self.time = _FrameGroup(self.frames["time"], _TIME_FIELDS)
        self.rgb = (
            _FrameGroup(self.frames["rgb"], _RGB_FIELDS)
            if "rgb" in self.frames
            else None
        )
        self.camera_state = (
            _FrameGroup(self.frames["camera_state"], _CAMERA_STATE_FIELDS)
            if "camera_state" in self.frames
            else None
        )

    @property
    def frame_count(self) -> int:
        return self.time.frame_count

    def read_time_steps(self) -> tuple[np.ndarray, np.ndarray]:
        time = self.time.read()
        return time["step"], time["time_point"]

    def read_rgb_data(self, frame_index: int | None = None) -> np.ndarray:
        if self.rgb is None:
            raise KeyError(f"{self.name!r} does not contain frames/rgb")
        return self.rgb.read(frame_index)["pixel"].astype(np.uint8)

    def read_camera_state_data(
        self, frame_index: int | None = None
    ) -> dict[str, np.ndarray]:
        if self.camera_state is None:
            raise KeyError(f"{self.name!r} does not contain frames/camera_state")
        return self.camera_state.read(frame_index)

    def read_frame(self, frame_index: int) -> dict[str, Any]:
        self.time._validate_frame_index(frame_index)
        data: dict[str, Any] = {"time": self.time.frame(frame_index)}
        if self.rgb is not None:
            data["rgb"] = self.rgb.frame(frame_index)
        if self.camera_state is not None:
            data["camera_state"] = self.camera_state.frame(frame_index)
        return data

    def get_video_properties(self) -> tuple[int, int, int]:
        if self.rgb is None:
            raise KeyError(f"{self.name!r} does not contain frames/rgb")
        pixel = self.rgb.dataset("pixel")
        frame_count, height, width, _channels = pixel.shape
        return width, height, frame_count

    def __len__(self) -> int:
        return self.frame_count


class RiseOriginHDF5Reader:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.file = h5py.File(self.file_path, "r")
        if "/entity" not in self.file:
            self.file.close()
            raise KeyError(
                f"{file_path!r} does not contain /entity. "
                "Expected a Rise Origin 0.2.1 entity-schema HDF5 file."
            )
        self.entities = {
            name: self._make_entity(name, group)
            for name, group in self.file["/entity"].items()
        }

    def entity_names(self) -> list[str]:
        return list(self.entities)

    def entity(
        self, name: str
    ) -> StructureVoxelEntityRecord | CameraPerspectiveEntityRecord:
        try:
            return self.entities[name]
        except KeyError as exc:
            raise KeyError(f"Entity {name!r} was not found in /entity") from exc

    def close(self) -> None:
        self.file.close()

    def _make_entity(
        self, name: str, group: h5py.Group
    ) -> StructureVoxelEntityRecord | CameraPerspectiveEntityRecord:
        if "frames" not in group:
            raise KeyError(f"/entity/{name} does not contain a frames group")

        frame_group_names = set(group["frames"].keys())
        has_structure = bool(frame_group_names & _STRUCTURE_FRAME_GROUPS)
        has_camera = bool(frame_group_names & _CAMERA_FRAME_GROUPS)

        if has_structure and has_camera:
            raise ValueError(
                f"/entity/{name} mixes structure and camera frame groups: "
                f"{sorted(frame_group_names)}"
            )
        if has_structure:
            return StructureVoxelEntityRecord(name, group)
        if has_camera:
            return CameraPerspectiveEntityRecord(name, group)

        raise ValueError(
            f"/entity/{name} does not contain a supported Rise Origin frame group: "
            f"{sorted(frame_group_names)}"
        )

    def __enter__(self) -> RiseOriginHDF5Reader:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
