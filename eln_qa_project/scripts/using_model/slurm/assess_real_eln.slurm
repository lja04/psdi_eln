#!/bin/bash

#SBATCH --job-name=assessing_real_eln
#SBATCH --partition=l4
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=eln_assessment_%j.out
#SBATCH --error=eln_assessment_%j.err

# Move to directory where job was submitted

cd "$SLURM_SUBMIT_DIR"


# Activate environment

source /home/la3g22/training_env/bin/activate


# Information

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"
echo

nvidia-smi

echo
echo "Starting full ELN assessment..."
echo


# Run assessment

python assess_real_eln.py \
    Example_synthesis_experiment_parsed/model_input.txt \
    assessment_questions.json \
    --output real_eln_assessment_all.json


# Finish

echo
echo "Assessment complete."
echo "Finished: $(date)"
echo "Output: real_eln_assessment_all.json"