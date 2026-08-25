#!/bin/bash

#SBATCH --job-name=test_qwen3
#SBATCH --partition=l4
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/la3g22/psdi_eln/eln_qa_project/logs/testing/test_qwen3_%j.out
#SBATCH --error=/home/la3g22/psdi_eln/eln_qa_project/logs/testing/test_qwen3_%j.err

mkdir -p /home/la3g22/psdi_eln/eln_qa_project/logs

source /home/la3g22/psdi_eln/eln_qa_project/scripts/training_env/bin/activate

export PYTHONUNBUFFERED=1

python -u /home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_model/test_qwen3_not_assessable.py