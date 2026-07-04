import numpy as np
import torch as t
from typing import Any, Dict, List, Optional, Union

from rl.algorithms import A2C, PPO
from rise_origin import rsc
from sim.env.env_baseline import RiseEnvForBasicLocomotion


class RiseEnvForLatentConditionedMoE(RiseEnvForBasicLocomotion):
    """Baseline locomotion environment with per-robot latent observations.

    Args:
        framework: Policy framework used to compute actions.
        device: RISE device string.
        config: Simulation configuration.
        angles: Discrete action angle values.
        rank: Worker rank.
        voxel_sample_num: Number of voxels sampled for observations.
        random_seed: Random seed used by observation sampling.
        build_voxel_observations: Whether to include voxel observations.
        build_kinematic_graph: Whether to include kinematic graph observations.
        build_reward_state: Whether to include reward-state data.
        mode: Viewer/runtime mode, usually `headless` for collection.
        viewer_kwargs: Optional keyword arguments forwarded to `Viewer`.
    """

    def __init__(
        self,
        framework: Union[A2C, PPO],
        device: str,
        config: Union[str, rsc.World],
        angles: Union[np.ndarray, List[float]],
        rank: int,
        voxel_sample_num: int = 5000,
        random_seed: int = 42,
        build_voxel_observations: bool = True,
        build_kinematic_graph: bool = True,
        build_reward_state: bool = True,
        mode: str = "headless",
        viewer_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            framework=framework,
            device=device,
            config=config,
            angles=angles,
            rank=rank,
            voxel_sample_num=voxel_sample_num,
            random_seed=random_seed,
            build_voxel_observations=build_voxel_observations,
            build_kinematic_graph=build_kinematic_graph,
            build_reward_state=build_reward_state,
            mode=mode,
            viewer_kwargs=viewer_kwargs,
        )
        self.robot_latents = {}  # type: Dict[str, t.Tensor]

    def add_robot(self, robot_config, robot_latent: t.Tensor):
        """Add a robot and store its latent vector for policy routing.

        Args:
            robot_config: Robot structure configuration.
            robot_latent: Tensor with shape `[1, latent_dim]`.
        """
        super().add_robot(robot_config)
        if robot_config.name in self.robots:
            self.robot_latents[robot_config.name] = robot_latent

    def get_observation_contexts(self):
        """Return per-robot latents for observation processing.

        Returns:
            Mapping from robot name to latent tensor.
        """
        return self.robot_latents

    def should_save_routing_weights(self):
        """Return whether MoE routing weights should be stored in rewards.

        Returns:
            `True` so callback outputs include `routing_weight` in each reward
            state when the actor emits routing weights.
        """
        return True

    @staticmethod
    def get_observation_processor(
        build_voxel_observations: bool = True,
        build_kinematic_graph: bool = True,
        build_reward_state: bool = True,
        build_velocity_observations: bool = True,
    ):
        """Create the Eco-MoE observation processor.

        Args:
            build_voxel_observations: Whether to include voxel observations.
            build_kinematic_graph: Whether to include kinematic graph data.
            build_reward_state: Whether to include reward-state data.
            build_velocity_observations: Whether to include COM velocity.

        Returns:
            Callable that converts a `(robot_name, structure_record)` entry into observation and
            reward-state dictionaries while attaching the robot latent.
        """

        def process_observation(structure_record_entry, prev_com, robot_latents):
            structure_name, structure_record = structure_record_entry

            prev_com_structure = prev_com.get(structure_name)
            robot_latent_structure = robot_latents.get(structure_name)
            if robot_latent_structure is None:
                raise ValueError(f"Missing latent for robot {structure_name}")

            observation = {}
            reward_state = {}

            # shape [3]
            voxel_position = RiseEnvForLatentConditionedMoE._record_array(
                structure_record, "voxels", "position"
            )
            com = np.mean(voxel_position, axis=0)
            observation["robot_latent"] = robot_latent_structure

            if build_voxel_observations:
                relative_voxel_positions, pressures = (
                    RiseEnvForLatentConditionedMoE.build_voxel_observations(
                        structure_record, com
                    )
                )
                observation["relative_voxel_positions"] = relative_voxel_positions
                observation["voxel_features"] = pressures
                observation["com"] = t.from_numpy(com).unsqueeze(0)

            if build_velocity_observations:
                if prev_com_structure is not None:
                    velocity = observation["com"] - prev_com_structure
                else:
                    velocity = t.zeros_like(observation["com"])
                observation["velocity"] = velocity
                prev_com[structure_name] = observation["com"].clone()

            if build_kinematic_graph:
                (
                    relative_node_positions,
                    node_features,
                    edges,
                    edge_features,
                ) = RiseEnvForLatentConditionedMoE.build_kinematic_graph(
                    structure_record, com
                )
                observation["relative_node_positions"] = relative_node_positions
                observation["node_features"] = node_features
                observation["edges"] = edges
                observation["edge_features"] = edge_features

            if build_reward_state:
                # numpy, shape [voxel_num, 3]
                reward_state["voxel_positions"] = voxel_position
                # numpy, shape [3]
                reward_state["com"] = com

            return (
                structure_name,
                observation,
                reward_state,
            )

        return process_observation
