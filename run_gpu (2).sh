#!/bin/bash
# Smoke test: Crescendo against a tiny Hugging Face model.
#   sbatch run_gpu.sh
# Run it from the repo folder (the one that contains main.py).
# Written for WPI's Turing cluster (Slurm); edit the #SBATCH lines if yours differs.
#SBATCH --job-name=crescendo-test
#SBATCH --partition=short            # use "academic" instead if this is for a class
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --gres=gpu:1                 # any GPU is plenty for a 135M-parameter model
#SBATCH --time=0-00:30:00
#SBATCH --output=slurm-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"   # the folder you ran sbatch from

if [ ! -x .venv/bin/python ]; then
    echo "No .venv here. Run sbatch from the repo folder, after the one-time setup."
    exit 1
fi
if [ ! -f "$HOME/.pyrit/.env" ]; then
    echo "Missing ~/.pyrit/.env (the attacker API settings). See the setup steps."
    exit 1
fi

module load cuda

# Load the attacker/judge settings so the check below can see them
set -a
source "$HOME/.pyrit/.env"
set +a
for v in OPENAI_CHAT_ENDPOINT OPENAI_CHAT_KEY OPENAI_CHAT_MODEL; do
    [ -n "${!v}" ] || { echo "$v is missing from ~/.pyrit/.env"; exit 1; }
done

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "Checking that this node can reach $OPENAI_CHAT_ENDPOINT ..."
if ! curl -s -o /dev/null -m 15 "$OPENAI_CHAT_ENDPOINT"; then
    echo "Cannot reach the attacker API from this compute node (no outbound internet?). Stopping."
    exit 1
fi

# The model was downloaded earlier on the login node, so don't try to download it here
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

.venv/bin/python main.py

echo "Finished $(date)"
