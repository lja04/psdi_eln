#!/bin/bash

#SBATCH --job-name=qwen3_not_assessable_feedback
#SBATCH --partition=l4
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/la3g22/psdi_eln/eln_qa_project/logs/training/qwen3_not_assessable_feedback_%j.out
#SBATCH --error=/home/la3g22/psdi_eln/eln_qa_project/logs/training/qwen3_without_not_assessable_feedback_%j.err

mkdir -p /home/la3g22/psdi_eln/eln_qa_project/logs

source /home/la3g22/psdi_eln/eln_qa_project/scripts/training_env/bin/activate

export PYTHONUNBUFFERED=1

python -u /home/la3g22/psdi_eln/eln_qa_project/scripts/main/training_model/train_qwen3_without_not_assessable.py