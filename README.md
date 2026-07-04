# ECo-MoE: Embodiment-Conditioned Mixture of Experts Increases the Evolvability of Robots

### International Conference on Machine Learning (ICML), 2026

[Yibin Wang](https://wyb929.github.io/),
[Muhan Li](https://www.beyond-infinity.top/),
[Zihan Guo](https://www.zihan-guo.com/), and
[Sam Kriegman](https://skriegman.github.io/)

Northwestern University

[[arXiv](https://arxiv.org/abs/2605.24225)]
[[Project Website](https://eco-moe.github.io/)]

This repository contains the official implementation of ECo-MoE, a framework
that co-optimizes evolving robot designs and an embodiment-conditioned mixture
of control experts.

![Overview of the ECo-MoE method](imgs/fig_moe_overview.png)

**Method overview.** **(A-B)** Robot genotypes are sampled from an evolving
latent distribution, initialized either randomly or around a predesigned demo
for evo by demo. **(C-D)** Each genotype is decoded into an endoskeletal robot,
and its latent coordinates condition a gating network that determines how
strongly each control expert contributes. **(E)** The weighted expert actions
form the final policy output. In evo by demo, a policy trained for the demo is
inserted as a frozen expert, encouraging related designs to reuse its control
strategy and steering evolution toward the desired morphological traits.

## Installation

Clone the repository and enter its root directory:

```bash
git clone https://github.com/phenoweave/eco-moe.git
cd eco-moe
```

### 1. Download Checkpoints and Simulator Wheels

The project uses the Hugging Face CLI to restore pretrained checkpoints and
the Python 3.11 Rise Origin simulator wheels. If the `hf` command is not
available, install it with any existing Python installation:

```bash
python3 -m pip install -U "huggingface_hub[cli]"
```

For private or authenticated Hugging Face access, log in before downloading:

```bash
hf auth login
```

From the repository root, run:

```bash
bash download_ckpt_wheels.sh
```

The script downloads only missing artifacts and verifies the completed restore.
Checkpoints are placed under `data/ckpt/`, and simulator wheels are placed
under `data/wheels/`.

#### Verify the Downloaded Artifact Layout

Before creating the environment, verify that the required checkpoint and wheel
files are present in the following locations:

```text
data/
  ckpt/
    vae/
      vae.ckpt
      vae_mean_var.data
    evo_by_demo_steering_prior/
      demo_1_ant_8dof/
        expert_policy_ckpt/
          epoch_470_checkpoint.st
        predesign_latent_prior/
          ant_8dof_latent_seed_num_128_seed_start_0_n_used_40.npy
          ant_8dof_latent_seed_num_128_seed_start_0_n_used_40_std.npy
      demo_2_quadruped_4dof/
        expert_policy_ckpt/
          epoch_600_checkpoint.st
        predesign_latent_prior/
          quadruped_latent_seed_num_128_seed_start_0_n_used_48.npy
          quadruped_latent_seed_num_128_seed_start_0_n_used_48_std.npy
      demo_3_quadruped_8dof/
        expert_policy_ckpt/
          epoch_470_checkpoint.st
        predesign_latent_prior/
          quadruped_8dof_latent_seed_num_128_seed_start_0_n_used_40.npy
          quadruped_8dof_latent_seed_num_128_seed_start_0_n_used_40_std.npy
  wheels/
    rise_origin-0.2.3-py3-none-any.whl
    rise_origin_core_cuda12-0.2.3-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
    rise_origin_core_cuda13-0.2.3-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

Both CUDA simulator wheels are downloaded. The selected requirements file
installs only the wheel matching the chosen CUDA version. Policy checkpoints
come from the Hugging Face Dataset repository `phenoweave/paper-ecomoe`, while
the VAE checkpoint comes from the model repository
`phenoweave/paper-endoskeletal-vae`. The small `.npy` latent-prior files and
`vae_mean_var.data` are distributed directly with this repository.

### 2. Create the Python Environment

Create a conda environment named `eco-moe` with Python 3.11, then use that
interpreter to create the project-local `venv`:

```bash
conda create -n eco-moe python=3.11
conda activate eco-moe
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

Install one requirements file according to the CUDA version available on the
system. Do not install both variants in the same environment.

For CUDA 12.4:

```bash
python -m pip install -r requirements_cu124.txt
```

For CUDA 13.0:

```bash
python -m pip install -r requirements_cu130.txt
```

Finally, source the project environment script so that the repository paths and
Weights & Biases logging mode are configured in the current shell:

```bash
source set_env.sh
```

If `WANDB_API_KEY` is not already set, the script asks whether to enter one.
Declining the prompt configures W&B offline mode, so experiments can run
without exposing an API key.

In future sessions, activate the local environment and source `set_env.sh`
again from the repository root before running experiments:

```bash
source venv/bin/activate
source set_env.sh
```

## Experiment and Utility Script Hierarchy

```text
scripts/
  evo/
    level_terrain_baseline/
    level_terrain_eco_moe/
    rugged_terrain_baseline/
    rugged_terrain_eco_moe/
  evo_by_demo/
    eco_moe_pretrain_only/
    eco_moe_predesign_only/
    eco_moe_co_steering/
  manual_expert_pretraining/
    single_expert_policy_training/
    expert_policy_training_ppo_parameter_sweep/
    expert_policy_training_reward_parameter_sweep/
  robot_generation/
    create_demo_1_ant_8dof.py
    create_demo_2_quadruped_4dof.py
    create_demo_3_quadruped_8dof.py
    robot_latent_pipeline.py
    view_generated_robot.py
```

The `evo` directories separate the baseline and ECo-MoE controllers on level
and rugged terrain. The `evo_by_demo` directories isolate the three ablations
described in the paper. Manual expert training and demo robot construction are
provided as separate workflows.

## Running Evolution Experiments

Run all commands from the repository root after activating `venv` and sourcing
`set_env.sh`. The examples below use one GPU. `--ray_cuda_devices` accepts a
single index (`0`), an inclusive range (`0-3`), or a comma-separated list
(`0,2,3`). Each experiment automatically creates one collector and one
training worker per selected GPU. Use a unique `--nccl_port` for each
experiment running concurrently. The supported environment modes are
`headless`, `interactive`, and `record`.

Experiment outputs, checkpoints, logs, plots, and HDF5 records are written
under `data/rl-result/`. Use `--run_name <name>` to attach a recognizable name
to a run.

### Flat Ground and Upright Locomotion

Both tasks use the level-terrain entry points because they share the same flat
floor. Before launching, set `reward_type` in the selected `main.py`:

```python
reward_type = "basic"  # Flat Ground
reward_type = "stand"  # Upright Locomotion
```

Run the baseline controller with:

```bash
python scripts/evo/level_terrain_baseline/main.py \
  --nccl_port 12345 \
  --env_mode headless \
  --ray_cuda_devices 0-0
```

Run ECo-MoE with:

```bash
python scripts/evo/level_terrain_eco_moe/main.py \
  --nccl_port 12345 \
  --env_mode headless \
  --ray_cuda_devices 0-0
```

### Potholes

Potholes use the rugged-terrain entry points, which generate the reference
pothole height field. Keep `reward_type = "basic"` in both files.

Baseline controller:

```bash
python scripts/evo/rugged_terrain_baseline/main.py \
  --nccl_port 12345 \
  --env_mode headless \
  --ray_cuda_devices 0-0
```

ECo-MoE:

```bash
python scripts/evo/rugged_terrain_eco_moe/main.py \
  --nccl_port 12345 \
  --env_mode headless \
  --ray_cuda_devices 0-0
```

### Evo by Demo

The three variants differ in which information from a predefined demo is used:

| Variant | Pretrained expert | Predesigned latent prior | Entry point |
| --- | --- | --- | --- |
| PretrainOnly | Yes | No | `scripts/evo_by_demo/eco_moe_pretrain_only/main.py` |
| PredesignOnly | No | Yes | `scripts/evo_by_demo/eco_moe_predesign_only/main.py` |
| CoSteering | Yes | Yes | `scripts/evo_by_demo/eco_moe_co_steering/main.py` |

The provided evo-by-demo experiments target Upright Locomotion, so keep
`reward_type = "stand"` in these entry points.

Each entry point contains candidate paths for the 8-DOF ant, 4-DOF
quadruped, and 8-DOF quadruped demos. Before launching, uncomment the desired
path and comment out the others. `manual_expert_policy_paths` selects the
pretrained expert; `manual_morphology_latent_path` and
`manual_morphology_latent_std_path` select the latent prior. For CoSteering,
all three settings must refer to the same demo.

PretrainOnly:

```bash
python scripts/evo_by_demo/eco_moe_pretrain_only/main.py \
  --nccl_port 12345 \
  --env_mode headless \
  --ray_cuda_devices 0-0
```

PredesignOnly:

```bash
python scripts/evo_by_demo/eco_moe_predesign_only/main.py \
  --nccl_port 12345 \
  --env_mode headless \
  --ray_cuda_devices 0-0
```

CoSteering:

```bash
python scripts/evo_by_demo/eco_moe_co_steering/main.py \
  --nccl_port 12345 \
  --env_mode headless \
  --ray_cuda_devices 0-0
```

## Robot Generation And Latent Pipeline

Generate the three predefined demo robots with:

```bash
python scripts/robot_generation/create_demo_1_ant_8dof.py
python scripts/robot_generation/create_demo_2_quadruped_4dof.py
python scripts/robot_generation/create_demo_3_quadruped_8dof.py
```

The generated robot configurations are saved as `.data` files under
`data/robots/`. View a generated robot interactively with:

```bash
python scripts/robot_generation/view_generated_robot.py \
  data/robots/demo_1_ant_8dof.data \
  --mode interactive \
  --device cuda:0
```

`scripts/robot_generation/robot_latent_pipeline.py` consolidates the
Figure 6 workflow. Given a robot config, it creates 128 seeded
revoxelizations, encodes and averages their VAE latents, decodes the averaged
latent, and writes visualizations and reconstructed artifacts:

```bash
python scripts/robot_generation/robot_latent_pipeline.py \
  --rsc-path data/robots/demo_1_ant_8dof.data \
  --vae-checkpoint data/ckpt/vae/vae.ckpt \
  --output-dir data/robot-latents/demo_1_ant_8dof \
  --device cuda
```

Use `--num-revoxelizations`, `--seed-start`, and `--n-used` to reproduce a
different latent sampling configuration. Add `--no-visualize` when only the
numeric artifacts are required.

## Manual Expert Pretraining

Manual expert training requires a generated `.data` robot configuration. A
single training run can be launched with:

```bash
python scripts/manual_expert_pretraining/single_expert_policy_training/main.py \
  --robot_config_path data/robots/demo_1_ant_8dof.data \
  --run_name demo_1_ant_8dof \
  --nccl_port 12345 \
  --env_mode headless \
  --ray_cuda_devices 0-0
```

The optional `--reward_weight_config` values are ordered as movement,
standing, height, and action cost. `--checkpoint_path` resumes from a local
policy checkpoint, and `--max_epochs` changes the training duration.

The PPO hyperparameter sweep varies optimizer and training parameters:

```bash
python scripts/manual_expert_pretraining/expert_policy_training_ppo_parameter_sweep/main_sweep.py \
  --robot_config_path data/robots/demo_1_ant_8dof.data \
  --visible_gpus 0 \
  --max_gpu_num_per_sweep 1 \
  --env_mode headless
```

The reward sweep varies the four reward weights:

```bash
python scripts/manual_expert_pretraining/expert_policy_training_reward_parameter_sweep/main_sweep.py \
  --robot_config_path data/robots/demo_1_ant_8dof.data \
  --visible_gpus 0 \
  --max_gpu_num_per_sweep 1 \
  --env_mode headless
```

Both sweep launchers use W&B to create and coordinate their grids, so they
require an online W&B login rather than offline mode. Their grids are defined
in `build_sweep_config()` in the corresponding `main_sweep.py`; edit that
function before launching if different values are needed.

## Generating Robot Blender Files

Use the visualization notebook that matches the robot's task:

| Robot task or source | Notebook | Default output file |
| --- | --- | --- |
| Flat ground | `visualize/render_robot.ipynb` | `robot.blend` |
| Upright locomotion | `visualize/render_robot.ipynb` | `robot.blend` |
| Potholes | `visualize/render_robot_potholes.ipynb` | `robot_potholes.blend` |
| Evo by Demo | `visualize/render_robot.ipynb` | `robot.blend` |

The Potholes notebook generates the reference pothole floor and places the
robot at the floor origin using the terrain height at that point. Evo by Demo
robots use the regular notebook even if they were produced from a demonstration
prior.

Open the appropriate notebook in Jupyter or VS Code and run it cell by cell.
Use the following workflow each time a robot or record is changed.

1. In the first configuration cell, set `robot_history_path` to the HDF5 file
   to visualize. Record files are normally stored under
   `data/rl-result/<run>/records/`. Build the path from `PROJECT_ROOT` so that
   it remains portable:

   ```python
   robot_history_path = str(
       PROJECT_ROOT
       / "data/rl-result/<run>/records/sim_0_epoch_600.hdf5"
   )
   ```

2. Run the configuration and import cells, followed by the **Robot selection
   menu** cell. This reads the selected HDF5 file and fills the `Robots` widget
   with every renderable robot entity found in that file. If the HDF5 path is
   changed, rerun these cells so that the widget is rebuilt from the new file.

3. Select the robot in the `Robots` widget. To render multiple robots, hold
   Ctrl on Linux/Windows or Command on macOS while selecting each name. Click
   **Select Robots**, then run the next cell that assigns
   `selected_robots = list(robot_selector.value)`. Confirm that the displayed
   Python list contains every intended robot before continuing.

4. Run the remaining cells in order. They load the Blender template, create a
   mesh for every recorded pose, configure the complete scene frame range, and
   save the `.blend` file.

The first configuration cell also contains these optional settings:

- `SELECTED_ROBOT` controls the robot initially highlighted when the selection
  widget is created. It must match an entity in the selected HDF5 file. The
  widget is the authoritative selection used for rendering.
- Change `output_name` when retaining multiple Blender files from the same
  HDF5 record; otherwise a later run will replace the previous output.
- Keep `BLENDER_FPS` consistent with the intended video frame rate. Recorded
  simulation timestamps are converted to Blender frames using this value.
- For the Potholes notebook, keep `pothole_floor_mode = "generate_reference"`
  to generate the repository's reference terrain. Keep
  `target_robot_xy = (0.0, 0.0)` to center the robot's starting position on the
  pothole floor.

Each generated scene is saved under:

```text
data/visualize-output/<record-directory>/<hdf5-file-stem>/<output_name>
```

For example, `data/.../records/sim_0_epoch_600.hdf5` produces
`data/visualize-output/records/sim_0_epoch_600/robot.blend` or
`robot_potholes.blend`. The scene frame range covers the robot's complete
recorded motion, and each generated robot pose is keyed to its corresponding
Blender frame.

To create a video later, open the generated `.blend` file in Blender, verify
the animation over the full scene frame range, select the camera, output
directory, frame rate, and FFmpeg video settings in Output Properties, then use
**Render > Render Animation**. The supplied Blender templates provide the
initial camera and lighting; these can be adjusted in the generated file
without rerunning the notebook.
