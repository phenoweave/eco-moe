#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPT_DIR="${PROJECT_ROOT}/data/ckpt"
WHEEL_DIR="${PROJECT_ROOT}/data/wheels"
POLICY_REPO="phenoweave/paper-ecomoe"
WHEEL_REPO="phenoweave/paper-ecomoe"
VAE_REPO="phenoweave/paper-endoskeletal-vae"
VAE_DIR="${CKPT_DIR}/vae"
VAE_TARGET="${VAE_DIR}/vae.ckpt"
VAE_TMP_DIR="${VAE_DIR}/_download"

echo "Restoring Eco-MoE checkpoints and wheels"

mkdir -p "${CKPT_DIR}/evo_by_demo_steering_prior"
mkdir -p "${CKPT_DIR}"
mkdir -p "${VAE_DIR}"
mkdir -p "${WHEEL_DIR}"

policy_files=(
  "${CKPT_DIR}/evo_by_demo_steering_prior/demo_1_ant_8dof/expert_policy_ckpt/epoch_470_checkpoint.st"
  "${CKPT_DIR}/evo_by_demo_steering_prior/demo_2_quadruped_4dof/expert_policy_ckpt/epoch_600_checkpoint.st"
  "${CKPT_DIR}/evo_by_demo_steering_prior/demo_3_quadruped_8dof/expert_policy_ckpt/epoch_470_checkpoint.st"
)

wheel_files=(
  "${WHEEL_DIR}/rise_origin-0.2.3-py3-none-any.whl"
  "${WHEEL_DIR}/rise_origin_core_cuda12-0.2.3-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
  "${WHEEL_DIR}/rise_origin_core_cuda13-0.2.3-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
)

all_files_present() {
  local file
  for file in "$@"; do
    if [[ ! -s "${file}" ]]; then
      return 1
    fi
  done
}

need_policy=false
need_wheels=false
need_vae=false

all_files_present "${policy_files[@]}" || need_policy=true
all_files_present "${wheel_files[@]}" || need_wheels=true
[[ -s "${VAE_TARGET}" ]] || need_vae=true

if [[ "${need_policy}" == true || "${need_wheels}" == true || "${need_vae}" == true ]]; then
  command -v hf >/dev/null 2>&1 || {
    echo "Error: hf CLI is required for missing artifacts. Install it with:"
    echo '  python -m pip install -U "huggingface_hub[cli]"'
    exit 1
  }
fi

if [[ "${need_policy}" == true ]]; then
  echo "Downloading missing manual expert policy checkpoints from ${POLICY_REPO}"
  hf download "${POLICY_REPO}" \
    --type dataset \
    --local-dir "${CKPT_DIR}" \
    --include "evo_by_demo_steering_prior/**/expert_policy_ckpt/*.st"
else
  echo "Manual expert policy checkpoints already exist; skipping download."
fi

if [[ "${need_wheels}" == true ]]; then
  echo "Downloading missing Rise Origin wheels from ${WHEEL_REPO}"
  hf download "${WHEEL_REPO}" \
    --type dataset \
    --local-dir "${PROJECT_ROOT}/data" \
    --include "wheels/*.whl"
else
  echo "Rise Origin wheels already exist; skipping download."
fi

if [[ "${need_vae}" == true ]]; then
  echo "Downloading VAE checkpoint from ${VAE_REPO}"
  rm -rf "${VAE_TMP_DIR}"
  mkdir -p "${VAE_TMP_DIR}"
  hf download "${VAE_REPO}" \
    --type model \
    --local-dir "${VAE_TMP_DIR}" \
    --include "*.ckpt"

  mapfile -t vae_candidates < <(find "${VAE_TMP_DIR}" -type f -name "*.ckpt" | sort)
  if [[ "${#vae_candidates[@]}" -eq 0 ]]; then
    echo "Error: no .ckpt file was downloaded from ${VAE_REPO}."
    exit 1
  fi

  vae_source=""
  for candidate in "${vae_candidates[@]}"; do
    if [[ "$(basename "${candidate}")" == "vae.ckpt" ]]; then
      vae_source="${candidate}"
      break
    fi
  done

  if [[ -z "${vae_source}" ]]; then
    if [[ "${#vae_candidates[@]}" -ne 1 ]]; then
      echo "Error: multiple VAE .ckpt files found. Set the model repo to contain one VAE checkpoint or update this script."
      printf '  %s\n' "${vae_candidates[@]}"
      exit 1
    fi
    vae_source="${vae_candidates[0]}"
  fi

  cp "${vae_source}" "${VAE_TARGET}"
  rm -rf "${VAE_TMP_DIR}"
else
  echo "VAE checkpoint already exists; skipping download."
fi

echo "Verifying restored checkpoint and wheel files"
required_files=("${VAE_TARGET}" "${policy_files[@]}" "${wheel_files[@]}")

for required_file in "${required_files[@]}"; do
  if [[ ! -s "${required_file}" ]]; then
    echo "Error: expected checkpoint is missing or empty: ${required_file}"
    exit 1
  fi
done

echo "Checkpoint and wheel restore complete."
