"""Convert a robot RSC into an averaged VAE latent and reconstruction.

This module is the single user-facing robot RSC utility.
It consolidates loading, visualization, revoxelization, VAE encoding, latent
aggregation, VAE decoding, and output bookkeeping for the Figure 6 A-D flow in
the ECo-MoE paper.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from rise_origin import RS_NULL_INDEX
except ImportError:
    RS_NULL_INDEX = -1

SEGMENT_COLORS = (
    (0.8, 0.2, 0.2, 0.95),
    (0.2, 0.8, 0.2, 0.95),
    (0.2, 0.2, 0.8, 0.95),
    (0.8, 0.8, 0.2, 0.95),
    (0.8, 0.2, 0.8, 0.95),
    (0.2, 0.8, 0.8, 0.95),
    (0.9, 0.5, 0.1, 0.95),
    (0.5, 0.1, 0.9, 0.95),
)
SOFT_COLOR = (0.5, 0.8, 1.0, 0.55)


@dataclass
class PipelineResult:
    """Output paths and array shapes produced by `RobotRSCLatentPipeline`.

    Attributes:
        rsc_path: Path to the input robot RSC.
        output_dir: Directory containing all generated artifacts.
        original_visualization: Path to the input robot visualization.
        revoxelized_grids: Path to the revoxelized grid archive.
        revoxelized_preview: Path to the revoxelized preview image.
        latents: Path to the latent collection array.
        latent_mean: Path to the averaged latent array.
        latent_std: Path to the latent standard deviation array.
        decoded_mean_grid: Path to the decoded mean-latent grid.
        decoded_mean_visualization: Path to the decoded robot visualization.
        summary: Path to the summary JSON file.
        latent_shape: Shape of the latent collection.
        decoded_grid_shape: Shape of the decoded grid.
    """

    rsc_path: str
    output_dir: str
    original_visualization: str
    revoxelized_grids: str
    revoxelized_preview: str
    latents: str
    latent_mean: str
    latent_std: str
    decoded_mean_grid: str
    decoded_mean_visualization: str
    summary: str
    latent_shape: Tuple[int, ...]
    decoded_grid_shape: Tuple[int, ...]


class RobotRSCLatentPipeline:
    """Pipeline for converting one robot RSC into a latent prior.

    The pipeline mirrors Figure 6 A-D from the ECo-MoE paper: load and plot a
    predefined robot, revoxelize it with multiple seed-dependent rigid-label
    assignments, encode all revoxelizations through the VAE, average the latent
    vectors, and decode the mean latent back into a reconstructed robot.

    Args:
        vae_checkpoint: Path to the VAE checkpoint.
        device: Torch device for VAE inference. If `cuda` is requested but not
            available, the pipeline falls back to CPU.
        grid_size: Revoxelized grid size. If omitted, the VAE checkpoint's
            expected grid size is used.
        n_used: Number of voxels used by the longest robot dimension when
            preserving aspect ratio.
        max_rigid_id: Maximum rigid segment label in the integer grid. Labels
            are `0` for void, `1` for soft tissue, and `2..max_rigid_id` for
            rigid segments.
        num_revoxelizations: Number of seed-dependent revoxelizations.
        seed_start: First seed used for rigid-label assignment.
        rigid_material_reference_sids: Material reference SIDs treated as rigid.
        use_mu: Whether to encode each grid as the deterministic latent mean.
            This should normally stay true for averaging.
        visualize: Whether to save visualizations.
    """

    def __init__(
        self,
        vae_checkpoint: str,
        device: str = "cpu",
        grid_size: Optional[int] = None,
        n_used: int = 40,
        max_rigid_id: int = 7,
        num_revoxelizations: int = 128,
        seed_start: int = 0,
        rigid_material_reference_sids: Sequence[int] = (1,),
        use_mu: bool = True,
        visualize: bool = True,
    ) -> None:
        self.vae_checkpoint = Path(vae_checkpoint)
        self.requested_device = device
        self.device = self._resolve_device(device)
        self.grid_size = grid_size
        self.n_used = n_used
        self.max_rigid_id = max_rigid_id
        self.num_revoxelizations = num_revoxelizations
        self.seed_start = seed_start
        self.rigid_material_reference_sids = {
            int(sid) for sid in rigid_material_reference_sids
        }
        if not self.rigid_material_reference_sids:
            raise ValueError("rigid_material_reference_sids must not be empty")
        self.use_mu = use_mu
        self.visualize = visualize
        self._vae = None

    def load_rsc(self, rsc_path: str) -> Any:
        """Load a pickled robot RSC.

        Args:
            rsc_path: Path to a pickled robot structure RSC.

        Returns:
            The unpickled robot structure RSC.

        Raises:
            FileNotFoundError: If `rsc_path` does not exist.
        """
        path = Path(rsc_path)
        if not path.exists():
            raise FileNotFoundError(f"Robot RSC not found: {path}")

        with path.open("rb") as handle:
            return pickle.load(handle)

    def plot_original_robot(
        self,
        structure_rsc: Any,
        output_path: str,
        seed: Optional[int] = None,
    ) -> str:
        """Plot the input robot as a voxelized image.

        The original RSC is visualized by revoxelizing it once with a fixed
        seed. This keeps the pipeline self-contained and uses the same
        morphology-to-grid transform as the VAE encoder.

        Args:
            structure_rsc: Robot structure RSC to visualize.
            output_path: PNG path to write.
            seed: Optional label-assignment seed. Defaults to `seed_start`.

        Returns:
            The saved visualization path.
        """
        grid = self.revoxelize_robot_rsc(
            structure_rsc,
            seed=self.seed_start if seed is None else seed,
        )
        self.plot_grid(grid, output_path, title="Revoxelized Robot RSC")
        return output_path

    def revoxelize_variants(self, structure_rsc: Any) -> Tuple[np.ndarray, List[int]]:
        """Create seed-dependent revoxelized copies of one robot.

        Each copy preserves the same geometry but uses a different random order
        for graph coloring rigid skeletal segments. This produces the
        differently labeled versions shown in Figure 6B.

        Args:
            structure_rsc: Robot structure RSC to revoxelize.

        Returns:
            A tuple of `(grids, seeds)`, where `grids` has shape
            `[num_revoxelizations, grid_size, grid_size, grid_size]`.
        """
        seeds = list(range(self.seed_start, self.seed_start + self.num_revoxelizations))
        grids = [self.revoxelize_robot_rsc(structure_rsc, seed=seed) for seed in seeds]
        return np.stack(grids, axis=0).astype(np.int16), seeds

    def encode_variants(self, grids: np.ndarray) -> np.ndarray:
        """Encode revoxelized grids into VAE latent vectors.

        Args:
            grids: Integer grids with shape `[N, X, Y, Z]`.

        Returns:
            Latent array with shape `[N, e_dim]`.

        Raises:
            RuntimeError: If the VAE returns an unexpected latent shape.
        """
        vae = self.load_vae()
        expected_grid_size = int(vae.hparams.grid_size)
        e_dim = int(vae.hparams.e_dim)
        latents = np.zeros((grids.shape[0], e_dim), dtype=np.float32)

        for index, grid in enumerate(grids):
            resized_grid = self.resize_grid_nearest(grid, expected_grid_size)
            latent = self.encode_grid(resized_grid)
            if latent.shape != (e_dim,):
                raise RuntimeError(
                    f"Unexpected latent shape {latent.shape}; expected {(e_dim,)}"
                )
            latents[index] = latent

        return latents

    def aggregate_latents(self, latents: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute the mean and standard deviation of latent vectors.

        Args:
            latents: Latent array with shape `[N, e_dim]`.

        Returns:
            A tuple `(latent_mean, latent_std)`, each with shape `[e_dim]`.
        """
        return latents.mean(axis=0), latents.std(axis=0)

    def decode_mean_latent(self, latent_mean: np.ndarray) -> np.ndarray:
        """Decode the averaged latent vector into an integer voxel grid.

        Args:
            latent_mean: Averaged latent vector with shape `[e_dim]`.

        Returns:
            Integer decoded grid with shape `[grid_size, grid_size, grid_size]`.
        """
        vae = self.load_vae()
        torch = self._load_torch()
        latent = (
            torch.tensor(latent_mean, dtype=torch.float32).unsqueeze(0).to(self.device)
        )
        with torch.no_grad():
            decoded = vae.decode(latent)
        return self.onehot_to_grid(decoded).astype(np.int16)

    def plot_reconstruction(self, decoded_grid: np.ndarray, output_path: str) -> str:
        """Plot the decoded mean-latent reconstruction.

        Args:
            decoded_grid: Integer grid decoded from the mean latent.
            output_path: PNG path to write.

        Returns:
            The saved visualization path.
        """
        self.plot_grid(decoded_grid, output_path, title="Decoded Mean Latent")
        return output_path

    def run(self, rsc_path: str, output_dir: str) -> PipelineResult:
        """Run the full robot-RSC-to-latent-prior pipeline.

        Args:
            rsc_path: Path to a pickled robot structure RSC supplied by the user.
            output_dir: Directory where pipeline artifacts are written.

        Returns:
            A `PipelineResult` with output paths and array shapes.
        """
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)

        structure_rsc = self.load_rsc(rsc_path)
        self.load_vae()

        original_visualization = output_root / "original_robot.png"
        revoxelized_grids_path = output_root / "revoxelized_grids.npz"
        revoxelized_preview = output_root / "revoxelized_preview.png"
        latents_path = output_root / "latents.npy"
        latent_mean_path = output_root / "latent_mean.npy"
        latent_std_path = output_root / "latent_std.npy"
        decoded_grid_path = output_root / "decoded_mean_grid.npy"
        decoded_visualization = output_root / "decoded_mean_robot.png"
        summary_path = output_root / "summary.json"

        if self.visualize:
            self.plot_original_robot(structure_rsc, str(original_visualization))

        grids, seeds = self.revoxelize_variants(structure_rsc)
        np.savez_compressed(revoxelized_grids_path, grids=grids, seeds=np.array(seeds))

        if self.visualize:
            self.plot_revoxelized_preview(grids, str(revoxelized_preview))

        latents = self.encode_variants(grids)
        latent_mean, latent_std = self.aggregate_latents(latents)
        decoded_grid = self.decode_mean_latent(latent_mean)

        np.save(latents_path, latents)
        np.save(latent_mean_path, latent_mean)
        np.save(latent_std_path, latent_std)
        np.save(decoded_grid_path, decoded_grid)

        if self.visualize:
            self.plot_reconstruction(decoded_grid, str(decoded_visualization))

        result = PipelineResult(
            rsc_path=str(Path(rsc_path)),
            output_dir=str(output_root),
            original_visualization=str(original_visualization),
            revoxelized_grids=str(revoxelized_grids_path),
            revoxelized_preview=str(revoxelized_preview),
            latents=str(latents_path),
            latent_mean=str(latent_mean_path),
            latent_std=str(latent_std_path),
            decoded_mean_grid=str(decoded_grid_path),
            decoded_mean_visualization=str(decoded_visualization),
            summary=str(summary_path),
            latent_shape=tuple(latents.shape),
            decoded_grid_shape=tuple(decoded_grid.shape),
        )
        summary = {
            **asdict(result),
            "vae_checkpoint": str(self.vae_checkpoint),
            "device": self.device,
            "grid_size": self.effective_grid_size,
            "n_used": self.n_used,
            "max_rigid_id": self.max_rigid_id,
            "num_revoxelizations": self.num_revoxelizations,
            "seed_start": self.seed_start,
            "rigid_material_reference_sids": sorted(self.rigid_material_reference_sids),
            "seeds": seeds,
            "use_mu": self.use_mu,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return result

    @property
    def effective_grid_size(self) -> int:
        """Return the active revoxelization grid size.

        Returns:
            The explicitly selected grid size, or the VAE checkpoint grid size.
        """
        if self.grid_size is not None:
            return self.grid_size
        vae = self.load_vae()
        return int(vae.hparams.grid_size)

    def load_vae(self) -> Any:
        """Load and cache the VAE checkpoint.

        Returns:
            The loaded VAE model in eval mode.

        Raises:
            FileNotFoundError: If `vae_checkpoint` does not exist.
        """
        if self._vae is not None:
            return self._vae
        if not self.vae_checkpoint.exists():
            raise FileNotFoundError(f"VAE checkpoint not found: {self.vae_checkpoint}")

        star_vae_cls = self._load_star_vae_class()
        self._vae = star_vae_cls.load_from_checkpoint(
            str(self.vae_checkpoint), map_location=self.device
        )
        self._vae.eval()
        return self._vae

    def revoxelize_robot_rsc(self, structure_rsc: Any, seed: int) -> np.ndarray:
        """Revoxelize a robot RSC into a single integer grid.

        Args:
            structure_rsc: Robot structure RSC to convert.
            seed: Seed controlling rigid segment label assignment.

        Returns:
            Integer grid where `0` is void, `1` is soft tissue, and
            `2..max_rigid_id` are rigid segment labels.
        """
        voxel_size = self.structure_voxel_size(structure_rsc)
        grid_size = self.effective_grid_size
        grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.int16)

        global_min, global_max = self.compute_structure_bounding_box(
            structure_rsc, voxel_size
        )
        structure_size = global_max - global_min
        structure_center = (global_min + global_max) / 2.0
        max_dimension = np.max(structure_size)
        output_voxel_size = (
            max_dimension / self.n_used if max_dimension > 0 else voxel_size
        )
        grid_center = np.array([grid_size / 2.0] * 3)

        adjacency = self.build_segment_adjacency_graph(structure_rsc)
        segment_colors = self.graph_coloring_with_seed(adjacency, seed)
        corner_offsets = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 1, 0],
                [1, 0, 1],
                [0, 1, 1],
                [1, 1, 1],
            ],
            dtype=np.float64,
        )

        rotation_cls = self._load_rotation_class()
        for body_sid, body in enumerate(structure_rsc.bodies):
            origin = np.array(
                [
                    body.relative_origin_position.x,
                    body.relative_origin_position.y,
                    body.relative_origin_position.z,
                ]
            )
            quat = (
                body.relative_orientation.x,
                body.relative_orientation.y,
                body.relative_orientation.z,
                body.relative_orientation.w,
            )
            rotation = rotation_cls.from_quat(quat)

            for iz in range(body.z_voxels):
                for iy in range(body.y_voxels):
                    for ix in range(body.x_voxels):
                        voxel_idx = (
                            ix + iy * body.x_voxels + iz * body.x_voxels * body.y_voxels
                        )
                        segment_bid = body.segment_bid[voxel_idx]
                        if segment_bid == RS_NULL_INDEX:
                            continue
                        material_sid = body.material_reference_sid[voxel_idx]

                        voxel_origin = (
                            np.array([ix, iy, iz], dtype=np.float64) * voxel_size
                        )
                        corners_local = voxel_origin + corner_offsets * voxel_size
                        corners_world = rotation.apply(corners_local) + origin
                        corners_relative = corners_world - structure_center
                        corners_grid = (
                            corners_relative / output_voxel_size + grid_center
                        )
                        grid_min = np.maximum(
                            np.floor(corners_grid.min(axis=0)).astype(int), 0
                        )
                        grid_max = np.minimum(
                            np.floor(corners_grid.max(axis=0)).astype(int),
                            grid_size - 1,
                        )

                        label = 1
                        if material_sid in self.rigid_material_reference_sids:
                            label = segment_colors.get((body_sid, segment_bid), 2)

                        self._fill_grid_region(grid, grid_min, grid_max, label)

        return grid

    def build_segment_adjacency_graph(
        self, structure_rsc: Any
    ) -> Dict[Tuple[int, int], Set[Tuple[int, int]]]:
        """Build an adjacency graph over rigid skeletal segments.

        Args:
            structure_rsc: Robot structure RSC.

        Returns:
            Mapping from `(body_sid, segment_bid)` to adjacent rigid segments.
        """
        adjacency: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
        for body_sid, body in enumerate(structure_rsc.bodies):
            for voxel_idx, segment_bid in enumerate(body.segment_bid):
                material_sid = body.material_reference_sid[voxel_idx]
                if (
                    segment_bid != RS_NULL_INDEX
                    and material_sid in self.rigid_material_reference_sids
                ):
                    adjacency.setdefault((body_sid, segment_bid), set())

        for constraint in structure_rsc.constraints:
            segment_a = (constraint.a_body_sid, constraint.a_segment_bid)
            segment_b = (constraint.b_body_sid, constraint.b_segment_bid)
            if segment_a in adjacency and segment_b in adjacency:
                adjacency[segment_a].add(segment_b)
                adjacency[segment_b].add(segment_a)

        return adjacency

    def graph_coloring_with_seed(
        self, adjacency: Dict[Tuple[int, int], Set[Tuple[int, int]]], seed: int
    ) -> Dict[Tuple[int, int], int]:
        """Assign seed-dependent labels to rigid segments.

        Neighboring rigid segments prefer different labels. The seed changes
        node order and tie-breaking, producing the different bone labelings used
        for the 128 Figure 6 revoxelizations.

        Args:
            adjacency: Rigid segment adjacency graph.
            seed: Random seed controlling label assignment.

        Returns:
            Mapping from rigid segment key to integer label.
        """
        rng = np.random.default_rng(seed)
        nodes = list(adjacency.keys())
        rng.shuffle(nodes)

        labels: Dict[Tuple[int, int], int] = {}
        label_values = list(range(2, self.max_rigid_id + 1))
        for node in nodes:
            neighbor_labels = {labels[n] for n in adjacency[node] if n in labels}
            available = [
                label for label in label_values if label not in neighbor_labels
            ]
            if available:
                labels[node] = int(rng.choice(available))
                continue

            label_counts = {
                label: sum(1 for n in adjacency[node] if labels.get(n) == label)
                for label in label_values
            }
            labels[node] = min(label_counts, key=label_counts.get)

        return labels

    def compute_body_bounding_box(
        self, body: Any, voxel_size: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute the world-space bounding box of one body.

        Args:
            body: Structure voxel body RSC.
            voxel_size: Voxel edge length in world units.

        Returns:
            Tuple of `(min_corner, max_corner)`.
        """
        origin = np.array(
            [
                body.relative_origin_position.x,
                body.relative_origin_position.y,
                body.relative_origin_position.z,
            ]
        )
        quat = (
            body.relative_orientation.x,
            body.relative_orientation.y,
            body.relative_orientation.z,
            body.relative_orientation.w,
        )
        size = np.array([body.x_voxels, body.y_voxels, body.z_voxels]) * voxel_size
        corners_local = np.array(
            [
                [0, 0, 0],
                [size[0], 0, 0],
                [0, size[1], 0],
                [0, 0, size[2]],
                [size[0], size[1], 0],
                [size[0], 0, size[2]],
                [0, size[1], size[2]],
                [size[0], size[1], size[2]],
            ]
        )
        rotation_cls = self._load_rotation_class()
        corners_world = rotation_cls.from_quat(quat).apply(corners_local) + origin
        return corners_world.min(axis=0), corners_world.max(axis=0)

    @staticmethod
    def structure_voxel_size(structure_rsc: Any) -> float:
        """Return the voxel size used by a structure RSC.

        Args:
            structure_rsc: Robot structure RSC.

        Returns:
            Voxel edge length in world units.

        Raises:
            ValueError: If the structure has no bodies.
        """
        if not structure_rsc.bodies:
            raise ValueError("Robot RSC has no bodies")
        return float(structure_rsc.bodies[0].voxel_size)

    def compute_structure_bounding_box(
        self, structure_rsc: Any, voxel_size: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute the world-space bounding box of an entire structure.

        Args:
            structure_rsc: Robot structure RSC.
            voxel_size: Voxel edge length in world units.

        Returns:
            Tuple of `(min_corner, max_corner)`.
        """
        body_bounds = [
            self.compute_body_bounding_box(body, voxel_size)
            for body in structure_rsc.bodies
        ]
        mins, maxs = zip(*body_bounds)
        return np.min(mins, axis=0), np.max(maxs, axis=0)

    def resize_grid_nearest(self, grid: np.ndarray, target_size: int) -> np.ndarray:
        """Resize a cubic integer grid with nearest-neighbor interpolation.

        Args:
            grid: Integer cubic grid.
            target_size: Desired cubic side length.

        Returns:
            Resized integer grid.
        """
        if grid.shape[0] == target_size:
            return grid
        if (
            grid.ndim != 3
            or grid.shape[0] != grid.shape[1]
            or grid.shape[1] != grid.shape[2]
        ):
            raise ValueError(f"Expected cubic grid, got shape {grid.shape}")

        scale = target_size / float(grid.shape[0])
        scipy_zoom = self._load_scipy_zoom()
        return scipy_zoom(grid, zoom=(scale, scale, scale), order=0).astype(grid.dtype)

    def grid_to_onehot(self, grid: np.ndarray, num_classes: int) -> Any:
        """Convert an integer grid to VAE one-hot tensor format.

        Args:
            grid: Integer grid with labels in `[0, num_classes - 1]`.
            num_classes: Number of one-hot channels.

        Returns:
            Tensor with shape `[1, num_classes, X, Y, Z]`.
        """
        clipped = np.clip(grid, 0, num_classes - 1)
        onehot = np.zeros((num_classes,) + clipped.shape, dtype=np.float32)
        for label in range(num_classes):
            onehot[label] = (clipped == label).astype(np.float32)
        torch = self._load_torch()
        return torch.tensor(onehot).unsqueeze(0)

    def onehot_to_grid(self, onehot: Any) -> np.ndarray:
        """Convert VAE channel logits or one-hot tensors to an integer grid.

        Args:
            onehot: Tensor with shape `[1, C, X, Y, Z]` or `[C, X, Y, Z]`.

        Returns:
            Integer grid with shape `[X, Y, Z]`.
        """
        if onehot.dim() == 5:
            onehot = onehot.squeeze(0)
        torch = self._load_torch()
        return torch.argmax(onehot, dim=0).detach().cpu().numpy()

    def encode_grid(self, grid: np.ndarray) -> np.ndarray:
        """Encode one integer grid into one latent vector.

        Args:
            grid: Integer grid at the VAE's expected size.

        Returns:
            Latent vector with shape `[e_dim]`.
        """
        vae = self.load_vae()
        num_classes = int(vae.hparams.max_num_nodes) + 2
        x = self.grid_to_onehot(grid, num_classes).to(self.device)
        torch = self._load_torch()
        with torch.no_grad():
            mu, logvar = vae.encode(x)
            latent = mu if self.use_mu else vae.rsample(mu, logvar)
        return latent.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def plot_grid(self, grid: np.ndarray, output_path: str, title: str) -> str:
        """Plot soft and rigid voxels for one integer grid.

        Args:
            grid: Integer voxel grid.
            output_path: PNG path to write.
            title: Figure title.

        Returns:
            The saved visualization path.
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        plt = self._load_pyplot()
        fig = plt.figure(figsize=(12, 6))
        fig.suptitle(title)
        soft_axis = fig.add_subplot(1, 2, 1, projection="3d")
        rigid_axis = fig.add_subplot(1, 2, 2, projection="3d")

        self._plot_mask(soft_axis, grid == 1, SOFT_COLOR, "Soft Voxels")
        self._plot_labeled_rigid(rigid_axis, grid, "Rigid Segments")

        plt.tight_layout()
        fig.savefig(output, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return str(output)

    def plot_revoxelized_preview(
        self, grids: np.ndarray, output_path: str, preview_count: int = 4
    ) -> str:
        """Plot a small subset of revoxelized label variants.

        Args:
            grids: Integer grids with shape `[N, X, Y, Z]`.
            output_path: PNG path to write.
            preview_count: Maximum number of variants to show.

        Returns:
            The saved preview path.
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        count = min(preview_count, grids.shape[0])
        plt = self._load_pyplot()
        fig = plt.figure(figsize=(4 * count, 4))
        fig.suptitle("Revoxelized Rigid-Label Variants")

        for index in range(count):
            axis = fig.add_subplot(1, count, index + 1, projection="3d")
            self._plot_labeled_rigid(
                axis, grids[index], f"Seed {self.seed_start + index}"
            )

        plt.tight_layout()
        fig.savefig(output, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return str(output)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "cuda":
            return device

        torch = RobotRSCLatentPipeline._load_torch()
        if not torch.cuda.is_available():
            return "cpu"
        return device

    @staticmethod
    def _load_torch() -> Any:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "VAE encoding and decoding require torch. Install torch in the "
                "active environment before running the pipeline."
            ) from exc

        return torch

    @staticmethod
    def _load_scipy_zoom() -> Any:
        try:
            from scipy.ndimage import zoom as scipy_zoom
        except ImportError as exc:
            raise RuntimeError(
                "Revoxelization resizing requires scipy. Install scipy in the "
                "active environment before running the pipeline."
            ) from exc

        return scipy_zoom

    @staticmethod
    def _load_rotation_class() -> Any:
        try:
            from scipy.spatial.transform import Rotation
        except ImportError as exc:
            raise RuntimeError(
                "Robot geometry revoxelization requires scipy. Install scipy in "
                "the active environment before running the pipeline."
            ) from exc

        return Rotation

    @staticmethod
    def _load_pyplot() -> Any:
        try:
            import matplotlib

            matplotlib.use("Agg")
            from matplotlib import pyplot as plt
        except ImportError as exc:
            raise RuntimeError(
                "Visualization requires matplotlib. Install matplotlib or run "
                "with --no-visualize."
            ) from exc

        return plt

    @staticmethod
    def _load_star_vae_class() -> Any:
        from model.vae.star_vae import StarVAE

        return StarVAE

    @staticmethod
    def _fill_grid_region(
        grid: np.ndarray, grid_min: np.ndarray, grid_max: np.ndarray, label: int
    ) -> None:
        x_slice = slice(grid_min[0], grid_max[0] + 1)
        y_slice = slice(grid_min[1], grid_max[1] + 1)
        z_slice = slice(grid_min[2], grid_max[2] + 1)
        if label == 1:
            region = grid[x_slice, y_slice, z_slice]
            region[region == 0] = 1
            return
        grid[x_slice, y_slice, z_slice] = label

    @staticmethod
    def _surface_mask(mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return mask
        padded = np.pad(mask, 1, mode="constant", constant_values=False)
        neighbors = (
            padded[:-2, 1:-1, 1:-1]
            & padded[2:, 1:-1, 1:-1]
            & padded[1:-1, :-2, 1:-1]
            & padded[1:-1, 2:, 1:-1]
            & padded[1:-1, 1:-1, :-2]
            & padded[1:-1, 1:-1, 2:]
        )
        return mask & ~neighbors

    def _plot_mask(
        self, axis: Any, mask: np.ndarray, color: Tuple[float, ...], title: str
    ) -> None:
        surface = self._surface_mask(mask)
        axis.voxels(surface, facecolors=color, edgecolor=None)
        self._format_axis(axis, mask.shape[0], title)

    def _plot_labeled_rigid(self, axis: Any, grid: np.ndarray, title: str) -> None:
        rigid_mask = grid >= 2
        surface = self._surface_mask(rigid_mask)
        for label in sorted(np.unique(grid[surface])):
            if label < 2:
                continue
            color = SEGMENT_COLORS[(int(label) - 2) % len(SEGMENT_COLORS)]
            axis.voxels(surface & (grid == label), facecolors=color, edgecolor=None)
        self._format_axis(axis, grid.shape[0], title)

    @staticmethod
    def _format_axis(axis: Any, grid_size: int, title: str) -> None:
        axis.set_title(title)
        axis.set_xlim(0, grid_size)
        axis.set_ylim(0, grid_size)
        axis.set_zlim(0, grid_size)
        axis.set_box_aspect((1, 1, 1))
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_zticks([])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a robot RSC into 128 VAE latents, average them, and "
            "decode the averaged latent reconstruction."
        )
    )
    parser.add_argument("--rsc-path", required=True, help="Input robot .data file.")
    parser.add_argument(
        "--vae-checkpoint", required=True, help="Path to the StarVAE checkpoint."
    )
    parser.add_argument(
        "--output-dir", required=True, help="Directory for generated artifacts."
    )
    parser.add_argument(
        "--num-revoxelizations",
        type=int,
        default=128,
        help="Number of seed-dependent revoxelizations.",
    )
    parser.add_argument("--seed-start", type=int, default=0, help="First seed.")
    parser.add_argument(
        "--grid-size",
        type=int,
        default=None,
        help="Revoxelized grid size. Defaults to VAE checkpoint grid size.",
    )
    parser.add_argument(
        "--n-used",
        type=int,
        default=40,
        help="Longest-dimension used region during revoxelization.",
    )
    parser.add_argument(
        "--max-rigid-id",
        type=int,
        default=7,
        help="Maximum rigid segment label.",
    )
    parser.add_argument(
        "--rigid-material-reference-sid",
        action="append",
        type=int,
        dest="rigid_material_reference_sids",
        help=(
            "Material reference SID treated as rigid. Repeat for multiple SIDs; "
            "defaults to 1."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Torch device for VAE inference.",
    )
    parser.add_argument(
        "--sample-z",
        action="store_true",
        help="Sample z instead of using deterministic mu for each encoding.",
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Skip PNG visualization outputs.",
    )
    return parser


def main() -> None:
    """Run the command-line robot RSC latent pipeline."""
    parser = _build_parser()
    args = parser.parse_args()
    pipeline = RobotRSCLatentPipeline(
        vae_checkpoint=args.vae_checkpoint,
        device=args.device,
        grid_size=args.grid_size,
        n_used=args.n_used,
        max_rigid_id=args.max_rigid_id,
        num_revoxelizations=args.num_revoxelizations,
        seed_start=args.seed_start,
        rigid_material_reference_sids=args.rigid_material_reference_sids or (1,),
        use_mu=not args.sample_z,
        visualize=not args.no_visualize,
    )
    result = pipeline.run(args.rsc_path, args.output_dir)
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
