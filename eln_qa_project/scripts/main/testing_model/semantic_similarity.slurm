#!/bin/bash

#SBATCH --job-name=semantic_similarity
#SBATCH --partition=l4
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/la3g22/psdi_eln/eln_qa_project/logs/semantic_similarity_%j.out
#SBATCH --error=/home/la3g22/psdi_eln/eln_qa_project/logs/semantic_similarity_%j.err

source /home/la3g22/psdi_eln/eln_qa_project/scripts/main/trying_out_models/benchmark_env/bin/activate

export PYTHONUNBUFFERED=1

python -u /home/la3g22/psdi_eln/eln_qa_project/scripts/main/testing_model/calculate_semantic_similarity.py