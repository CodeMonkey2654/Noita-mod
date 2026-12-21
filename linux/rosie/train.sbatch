#!/bin/bash
# Train on one Rosie node. The same command runs everywhere; this file only
# exports typed settings and gives each env a tmpfs FileChannel directory.
#   sbatch linux/rosie/train.sbatch
#   NUM_ENVS=2 RUN__TOTAL_STEPS=2000 sbatch --cpus-per-task=8 --mem=16G --time=00:30:00 linux/rosie/train.sbatch
#SBATCH --job-name=noita-rl
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=noita-rl-%j.out
set -euo pipefail

NOITA_HOME=${NOITA_HOME:-$HOME/noita}
SIF=${SIF:-$NOITA_HOME/noita-headless.sif}
GAME=${GAME:-$NOITA_HOME/game}
REPO=${REPO:-$NOITA_HOME/Noita-mod}
NUM_ENVS=${NUM_ENVS:-16}
AGENT_DEVICE=${AGENT__DEVICE:-cpu}
TRACKING_URI=${TRACKER__TRACKING_URI:-sqlite:///mlflow.db}
EXPERIMENT=${TRACKER__EXPERIMENT:-noita-rl}
TOTAL_STEPS=${RUN__TOTAL_STEPS:-${STEPS:-}}
SCRATCH=${SCRATCH:-${TMPDIR:-/tmp}/noita-$USER-${SLURM_JOB_ID:-local}}
CHANNEL_ROOT=${CHANNEL_ROOT:-/dev/shm/noita_rl_${SLURM_JOB_ID:-local}}

cleanup() {
  rm -rf "$SCRATCH" "$CHANNEL_ROOT"
}
trap cleanup EXIT

if ! [[ "$NUM_ENVS" =~ ^[1-9][0-9]?$ ]]; then
  echo "NUM_ENVS must be an integer from 1 to 64" >&2
  exit 2
fi
if (( 10#$NUM_ENVS < 1 || 10#$NUM_ENVS > 64 )); then
  echo "NUM_ENVS must be an integer from 1 to 64" >&2
  exit 2
fi

mkdir -p "$SCRATCH/home"
# FileChannel joins ENVIRONMENT__CHANNEL_DIR/noita_rl_env_${i}. env_${i} is the same slot.
for ((index = 0; index < 10#$NUM_ENVS; index++)); do
  mkdir -p "$CHANNEL_ROOT/env_${index}" "$CHANNEL_ROOT/noita_rl_env_${index}"
done

echo "node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  envs $NUM_ENVS  channel $CHANNEL_ROOT"

ENV_ARGS=(
  HOME=/scratch/home
  ENVIRONMENT__KIND=noita
  ENVIRONMENT__N_ENVS="$NUM_ENVS"
  ENVIRONMENT__CHANNEL_DIR="$CHANNEL_ROOT"
  AGENT__DEVICE="$AGENT_DEVICE"
  TRACKER__TRACKING_URI="$TRACKING_URI"
  TRACKER__EXPERIMENT="$EXPERIMENT"
)
if [[ -n "$TOTAL_STEPS" ]]; then
  ENV_ARGS+=(RUN__TOTAL_STEPS="$TOTAL_STEPS")
fi
# --cleanenv drops the submit environment. Forward only names Settings accepts.
# extra=forbid rejects ENVIRONMENT__NOITA__*, ENCODER__*, CRITIC__*, and OPTIONS__*.
_ALLOWED=" RUN__NAME RUN__NOTES RUN__TOTAL_STEPS RUN__SEED \
ENVIRONMENT__KIND ENVIRONMENT__N_ENVS ENVIRONMENT__FRAME_SKIP ENVIRONMENT__CHANNEL_DIR \
ENVIRONMENT__STEP_TIMEOUT_S ENVIRONMENT__POLL_S ENVIRONMENT__MAX_WORKSHOP_STEPS ENVIRONMENT__MAX_STEPS \
AGENT__KIND AGENT__LEARNING_RATE AGENT__CLIP_RANGE AGENT__VALUE_COEF AGENT__ENTROPY_COEF \
AGENT__AUX_COEF AGENT__MAX_GRAD_NORM AGENT__ROLLOUT_STEPS AGENT__SEQUENCE_LENGTH \
AGENT__PPO_EPOCHS AGENT__GAMMA_COMBAT AGENT__GAMMA_WORKSHOP AGENT__GAE_LAMBDA AGENT__DEVICE \
AGENT__AIM_CONDITIONING AGENT__AUXILIARY AGENT__PRIVILEGED_DIM AGENT__WORKSHOP_ACTIONS \
AGENT__CHECKPOINT_EVERY \
CURRICULUM__STAGE CURRICULUM__DEPTH_BAND_PX CURRICULUM__CLEAR_BONUS CURRICULUM__KILL_BONUS \
CURRICULUM__DAMAGE_DEALT_COEF CURRICULUM__DAMAGE_CAP CURRICULUM__DAMAGE_TAKEN_COEF \
CURRICULUM__HEAL_COEF \
CURRICULUM__DEATH_PENALTY CURRICULUM__STEP_COST \
EVALUATION__SUITE EVALUATION__EPISODES EVALUATION__VIDEO EVALUATION__SEED \
TRACKER__TRACKING_URI TRACKER__EXPERIMENT \
NOITA_EXE MOD_SOURCE MOD_INSTALL WINDOW_TITLE ACTION_REPEAT LAUNCH_TIMEOUT_S \
STEP_TIMEOUT_S FRAME_WAIT_S "
for name in $(compgen -v); do
  if [[ "$_ALLOWED" == *" $name "* ]]; then
      value="${!name-}"
      if [[ -z "$value" ]]; then
        continue
      fi
      present=0
      for item in "${ENV_ARGS[@]}"; do
        if [[ "$item" == "$name="* ]]; then
          present=1
          break
        fi
      done
      if (( present == 0 )); then
        ENV_ARGS+=("$name=$value")
      fi
  fi
done

# NOITA_RL_DRY_RUN=1 checks directories and the Settings environment without Singularity.
if [[ "${NOITA_RL_DRY_RUN:-}" == "1" ]]; then
  if [[ -n "${NOITA_RL_DRY_RUN_LOG:-}" ]]; then
    {
      echo "#dirs"
      for path in "$CHANNEL_ROOT"/*; do
        if [[ -d "$path" ]]; then
          printf '%s\n' "${path##*/}"
        fi
      done | sort
      echo "#env"
      printf '%s\n' "${ENV_ARGS[@]}"
    } > "$NOITA_RL_DRY_RUN_LOG"
  fi
  exit 0
fi

singularity exec --cleanenv \
  --bind "$GAME:/game:ro,$REPO:/repo,$SCRATCH:/scratch,/dev/shm:/dev/shm" \
  --pwd /repo \
  "$SIF" \
  env "${ENV_ARGS[@]}" \
  uv run noita-rl train
