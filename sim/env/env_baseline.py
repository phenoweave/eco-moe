import time
import queue
import threading
import torch as t
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from rl.algorithms import A2C, PPO
from utils.misc import list_of_dict_to_dict_of_list
import rise_origin as rs
from rise_origin import *
from rise_origin import rsc
from rise_origin.runtime.viewer import Viewer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / "data" / "env" / "env_baseline.rsct"


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end = time.time()
        self.interval = self.end - self.start
        print(f"Elapsed {self.name} time: {self.interval:.4f} seconds")


class ThreadPool:
    def __init__(self, num_threads):
        self.tasks = queue.Queue()
        self.results = queue.Queue()
        self.threads = []
        for _ in range(num_threads):
            t = threading.Thread(target=self.worker)
            t.start()
            self.threads.append(t)

    def worker(self):
        while True:
            task = self.tasks.get()
            if task is None:  # None is the signal to shut down
                self.tasks.task_done()
                break
            func, args = task
            result = func(*args)
            self.results.put(result)
            self.tasks.task_done()

    def submit(self, func, *args):
        """Submit a task to the thread pool"""
        if not callable(func):
            raise TypeError("First argument must be callable")
        expected_arg_count = func.__code__.co_argcount
        if len(args) != expected_arg_count:
            raise TypeError(
                f"Function expects {expected_arg_count} args, " f"got {len(args)}"
            )
        self.tasks.put((func, args))

    def map(self, func, iterable, *fixed_args):
        """Apply 'func' to every item in 'iterable' and collect the results,
        Note: order is unspecified"""
        for args in iterable:
            if fixed_args is not None:
                combined_args = (args, *fixed_args)
                self.submit(func, *combined_args)
            else:
                combined_args = args
                self.submit(func, combined_args)

        self.close()
        results = []
        while not self.results.empty():
            results.append(self.results.get())
        return results

    def close(self):
        """Stop the thread pool and wait for all tasks to complete"""
        for _ in self.threads:
            self.tasks.put(None)  # Each None will shut down one thread
        for thread in self.threads:
            thread.join()


class RiseEnvForBasicLocomotion:
    def __init__(
        self,
        framework: Union[A2C, PPO],
        device: str,
        config: Union[str, Path, rsc.World],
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

        self.framework = framework
        self.device = device
        self.viewer = None
        self.simulation_handle = None
        self.world = self._load_world(config)
        self.angles = np.array(angles).astype(np.float32)
        self.mode = mode
        self.viewer_kwargs = viewer_kwargs or {}
        self.target_recorder_reference = ""

        self.robots = []
        self.controller_to_robot = {}
        # The key is robot name
        self.prev_com = {}  # type: Dict[str, t.Tensor]
        self.observations = {}  # type: Dict[str, List[dict]]
        self.actions = {}  # type: Dict[str, List[List[t.Tensor]]]
        self.reward_states = {}  # type: Dict[str, List[dict]]
        self.voxel_sample_num = voxel_sample_num
        self.random_seed = random_seed
        self.build_voxel_observations = build_voxel_observations
        self.build_kinematic_graph = build_kinematic_graph
        self.build_reward_state = build_reward_state
        self.rank = rank

    @staticmethod
    def _load_world(config: Union[str, Path, rsc.World]) -> rsc.World:
        if isinstance(config, rsc.World):
            return config.deep_copy()
        world = rsc.World()
        world.assemble_from([str(config or DEFAULT_ENV_PATH)])
        return world

    def terminate(self):
        handle = self.simulation_handle
        if handle is not None:
            handle.terminate()

    def pause(self):
        if self.simulation_handle is not None and hasattr(
            self.simulation_handle, "pause"
        ):
            self.simulation_handle.pause()

    def resume(self):
        if self.simulation_handle is not None and hasattr(
            self.simulation_handle, "resume"
        ):
            self.simulation_handle.resume()

    def wait_for_end(self):
        if self.viewer is not None:
            self.viewer.wait()

    @staticmethod
    def _hinge_signal_num(robot_rsc):
        signal = getattr(robot_rsc, "signal", None)
        hinge_signal_num = int(getattr(signal, "hinge_signal_num", 0))
        if hinge_signal_num > 0:
            return hinge_signal_num
        signal_sids = [
            int(constraint.hinge_signal_sid)
            for constraint in robot_rsc.constraints
            if int(getattr(constraint, "hinge_signal_sid", -1)) >= 0
        ]
        return max(signal_sids) + 1 if signal_sids else 0

    def add_robot(self, robot_config):
        if robot_config.name in self.robots:
            raise ValueError(f"Robot {robot_config.name} already exists")
        self.robots.append(robot_config.name)
        self.prev_com[robot_config.name] = None
        self.observations[robot_config.name] = []
        self.actions[robot_config.name] = []
        self.reward_states[robot_config.name] = []
        controller_name = f"{robot_config.name}#controller"
        self.controller_to_robot[controller_name] = robot_config.name
        robot_config.record = rsc.entity.StructureVoxelRecord(
            voxel_record_range=RSE_StructureVoxelRecordVoxelRange.RSE_STRUCTURE_VOXEL_RECORD_VOXEL_RANGE_ALL,
            rigid_body_record_range=RSE_StructureVoxelRecordRigidBodyRange.RSE_STRUCTURE_VOXEL_RECORD_RIGID_BODY_RANGE_ALL,
            joint_record_range=RSE_StructureVoxelRecordJointRange.RSE_STRUCTURE_VOXEL_RECORD_JOINT_RANGE_ALL,
            link_record_range=RSE_StructureVoxelRecordLinkRange.RSE_STRUCTURE_VOXEL_RECORD_LINK_RANGE_NONE,
            target_controller_reference=controller_name,
            target_recorder_reference=self.target_recorder_reference,
        )
        robot_config.signal = rsc.entity.StructureVoxelSignal(
            source_controller_name=controller_name,
            hinge_signal_num=self._hinge_signal_num(robot_config),
        )
        self.world.entities.append(rs.RSC_EntityVariant(robot_config))
        self.world.controllers.append(
            rs.RSC_ControllerVariant(rsc.controller.ControllerCallback(controller_name))
        )

    def get_and_clear_robot_info(self, robot_name: str):
        if robot_name not in self.robots:
            raise ValueError(f"Robot {robot_name} not found")
        info = (
            self.observations[robot_name],
            self.actions[robot_name],
            self.reward_states[robot_name],
        )
        self.observations[robot_name] = []
        self.actions[robot_name] = []
        self.reward_states[robot_name] = []
        return info

    @staticmethod
    def _record_array(record, group_name: str, field_name: str) -> np.ndarray:
        group = getattr(record, group_name)
        if callable(group):
            group = group()
        value = getattr(group, field_name)
        if callable(value):
            value = value()
        return np.asarray(value)

    @staticmethod
    def build_voxel_observations(structure_record, com: np.ndarray):
        # shape [voxel_num, 3]
        voxel_position = RiseEnvForBasicLocomotion._record_array(
            structure_record, "voxels", "position"
        )
        relative_voxel_positions = t.from_numpy(voxel_position - com)
        # shape [voxel_num, 1]
        poisson_strain = RiseEnvForBasicLocomotion._record_array(
            structure_record, "voxels", "poissons_strain"
        )
        pressures = t.from_numpy(np.mean(poisson_strain, axis=1, keepdims=True))
        return relative_voxel_positions, pressures

    @staticmethod
    def build_kinematic_graph(structure_record, com: np.ndarray):
        rigid_body_mass = RiseEnvForBasicLocomotion._record_array(
            structure_record, "rigid_bodies", "mass"
        )
        rigid_body_com = RiseEnvForBasicLocomotion._record_array(
            structure_record, "rigid_bodies", "com"
        )
        rigid_body_orientations = RiseEnvForBasicLocomotion._record_array(
            structure_record, "rigid_bodies", "orientation"
        )
        rigid_body_linear_velocities = RiseEnvForBasicLocomotion._record_array(
            structure_record, "rigid_bodies", "linear_velocity"
        )
        rigid_body_angular_velocities = RiseEnvForBasicLocomotion._record_array(
            structure_record, "rigid_bodies", "angular_velocity"
        )
        node_features = t.from_numpy(
            np.concatenate(
                (
                    rigid_body_com - com,
                    rigid_body_orientations,
                    rigid_body_linear_velocities,
                    rigid_body_angular_velocities,
                    rigid_body_mass[:, None],
                ),
                axis=1,
            )
        )
        joint_types = RiseEnvForBasicLocomotion._record_array(
            structure_record, "joints", "type"
        )
        rigid_body_sids = RiseEnvForBasicLocomotion._record_array(
            structure_record, "rigid_bodies", "rigid_body_sid"
        )
        rigid_body_sid_to_index = {
            int(rigid_body_sid): idx
            for idx, rigid_body_sid in enumerate(rigid_body_sids)
        }

        joint_rb_a = RiseEnvForBasicLocomotion._record_array(
            structure_record, "joints", "rigid_body_a_sid"
        )
        joint_rb_b = RiseEnvForBasicLocomotion._record_array(
            structure_record, "joints", "rigid_body_b_sid"
        )
        joint_positions = RiseEnvForBasicLocomotion._record_array(
            structure_record, "joints", "position"
        )
        joint_axes = RiseEnvForBasicLocomotion._record_array(
            structure_record, "joints", "axis"
        )
        joint_hinge_min = RiseEnvForBasicLocomotion._record_array(
            structure_record, "joints", "hinge_min"
        )
        joint_hinge_max = RiseEnvForBasicLocomotion._record_array(
            structure_record, "joints", "hinge_max"
        )
        joint_angles = RiseEnvForBasicLocomotion._record_array(
            structure_record, "joints", "hinge_angle"
        )

        forward_edges = []
        reverse_edges = []
        forward_edge_features = []
        reverse_edge_features = []
        for idx in range(len(joint_types)):
            rb_a_sid = int(joint_rb_a[idx])
            rb_b_sid = int(joint_rb_b[idx])
            if (
                rb_a_sid not in rigid_body_sid_to_index
                or rb_b_sid not in rigid_body_sid_to_index
            ):
                continue

            rb_a = rigid_body_sid_to_index[rb_a_sid]
            rb_b = rigid_body_sid_to_index[rb_b_sid]
            j_pos = joint_positions[idx]
            j_axis = joint_axes[idx]
            j_angle_min = joint_hinge_min[idx]
            j_angle_max = joint_hinge_max[idx]
            j_angle = joint_angles[idx]

            forward_edges.append((rb_a, rb_b))
            forward_edge_features.append(
                t.from_numpy(
                    np.concatenate(
                        [
                            j_pos - rigid_body_com[rb_a],
                            j_axis,
                            np.array([j_angle_min, j_angle_max, j_angle]),
                        ]
                    )
                )
            )
            reverse_edges.append((rb_b, rb_a))
            reverse_edge_features.append(
                t.from_numpy(
                    np.concatenate(
                        [
                            j_pos - rigid_body_com[rb_b],
                            -j_axis,
                            np.array([j_angle_min, j_angle_max, j_angle]),
                        ]
                    )
                )
            )

        edge_indices = forward_edges + reverse_edges
        edge_features = forward_edge_features + reverse_edge_features
        if edge_indices:
            edges = t.tensor(edge_indices, dtype=t.long).t().contiguous()
            edge_features = t.stack(edge_features, dim=0)
        else:
            edges = t.zeros([2, 0], dtype=t.long)
            edge_features = t.zeros([0, 9], dtype=t.float32)
        return (
            t.from_numpy(rigid_body_com - com),
            node_features,
            edges,
            edge_features,
        )

    @staticmethod
    def get_observation_processor(
        build_voxel_observations: bool = True,
        build_kinematic_graph: bool = True,
        build_reward_state: bool = True,
        build_velocity_observations: bool = True,
    ):
        def process_observation(structure_record_entry, prev_com):
            structure_name, structure_record = structure_record_entry

            prev_com_structure = prev_com.get(structure_name)

            observation = {}
            reward_state = {}

            # shape [3]
            voxel_position = RiseEnvForBasicLocomotion._record_array(
                structure_record, "voxels", "position"
            )
            com = np.mean(voxel_position, axis=0)

            if build_voxel_observations:
                relative_voxel_positions, pressures = (
                    RiseEnvForBasicLocomotion.build_voxel_observations(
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
                ) = RiseEnvForBasicLocomotion.build_kinematic_graph(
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

    @staticmethod
    def get_callback(
        framework: Union[A2C, PPO],
        observations: Dict[str, List[dict]],
        actions: Dict[str, List[List[t.Tensor]]],
        reward_states: Dict[str, List[dict]],
        prev_com: Dict[str, t.Tensor],
        observation_processor,
        angles: np.ndarray,
        controller_to_robot: Dict[str, str],
        observation_contexts: Optional[Dict[str, Any]] = None,
        save_routing_weights: bool = False,
    ):

        def _structure_record(controller):
            for record in controller.records():
                if isinstance(record, RS_WorldStructureVoxelRecord):
                    return record
            return None

        def _hinge_signal(controller):
            for signal in controller.signals():
                if isinstance(signal, RS_WorldStructureVoxelSignal):
                    return signal.hinge_signals().hinge()
            return None

        def _is_finite_observation(observation):
            for value in observation.values():
                if isinstance(value, t.Tensor):
                    if not bool(t.isfinite(value).all()):
                        return False
                elif isinstance(value, np.ndarray):
                    if not bool(np.isfinite(value).all()):
                        return False
            return True

        def callback(world_name: str, sim_time: float, controllers):
            active = []
            controller_by_robot = {}
            for controller in controllers:
                robot_name = controller_to_robot.get(controller.name())
                if robot_name is None:
                    continue
                record = _structure_record(controller)
                if record is None:
                    continue
                active.append((robot_name, record))
                controller_by_robot[robot_name] = controller

            # A missing controller means the robot is gone/dead. Do not append
            # observations, actions, or rewards for missing robot controllers.
            if not active:
                return

            robot_names = []
            with Timer("Preprocess"):
                pool = ThreadPool(4)
                results = list(
                    pool.map(
                        observation_processor,
                        active,
                        prev_com,
                        *(
                            (observation_contexts,)
                            if observation_contexts is not None
                            else ()
                        ),
                    )
                )
                for structure_name, observation, reward_state in results:
                    if not _is_finite_observation(observation):
                        prev_com.pop(structure_name, None)
                        continue
                    robot_names.append(structure_name)
                    observations[structure_name].append(observation)
                    reward_states[structure_name].append(reward_state)
                mapped_results = {r[0]: r[1] for r in results}
                all_observations = list_of_dict_to_dict_of_list(
                    [mapped_results[robot_name] for robot_name in robot_names]
                )

            with Timer("Control"):
                with t.no_grad():
                    all_output = framework.act(
                        all_observations,
                        call_dp_or_ddp_internal_module=True,
                    )
                all_action = [angles[a.cpu().numpy()] for a in all_output[0]]
                if save_routing_weights and len(all_output) > 3:
                    all_robot_routing_weights = [
                        r.unsqueeze(0).cpu().numpy() for r in all_output[3]
                    ]
                else:
                    all_robot_routing_weights = [None] * len(robot_names)

                for robot_idx, robot_name in enumerate(robot_names):
                    controller = controller_by_robot.get(robot_name)
                    if controller is None:
                        continue
                    actions[robot_name].append(
                        [all_output[0][robot_idx], all_output[1][robot_idx]]
                    )
                    hinge = _hinge_signal(controller)
                    if hinge is not None and len(hinge) > 0:
                        for signal_idx, value in enumerate(all_action[robot_idx]):
                            hinge[signal_idx] = float(value)
                    if save_routing_weights:
                        reward_states[robot_name][-1]["routing_weight"] = (
                            all_robot_routing_weights[robot_idx]
                        )

        return callback

    def get_observation_contexts(self):
        """Return optional per-robot context for observation processing.

        Returns:
            Optional mapping passed to the observation processor. Baseline
            locomotion has no extra per-robot context.
        """
        return None

    def should_save_routing_weights(self):
        """Return whether callback outputs should save routing weights.

        Returns:
            `False` for baseline policies that do not emit MoE routing weights.
        """
        return False

    def run(self):
        """Run the simulation using the built-in Rise Origin viewer/runtime."""
        # Create the observation processor
        observation_processor = self.get_observation_processor(
            self.build_voxel_observations,
            self.build_kinematic_graph,
            self.build_reward_state,
        )

        # Create the simulation callback
        callback = self.get_callback(
            self.framework,
            self.observations,
            self.actions,
            self.reward_states,
            self.prev_com,
            observation_processor,
            self.angles,
            self.controller_to_robot,
            observation_contexts=self.get_observation_contexts(),
            save_routing_weights=self.should_save_routing_weights(),
        )

        viewer_kwargs = dict(self.viewer_kwargs)
        record_path = viewer_kwargs.pop("record_path", "record.mp4")
        record_duration = viewer_kwargs.pop("record_duration", None)

        self.viewer = Viewer(
            instance=(self.device, self.world),
            callback=callback,
            **viewer_kwargs,
        )
        if self.mode == "interactive":
            self.viewer.run_interactive()
        elif self.mode == "record":
            if record_duration is None:
                raise ValueError(
                    "record mode requires `viewer_kwargs['record_duration']` "
                    "because rise_origin.runtime.viewer.Viewer.run_record requires it"
                )
            self.viewer.run_record(record_path, record_duration)
        else:
            self.viewer.run_headless()
        self.simulation_handle = self.viewer.handle
