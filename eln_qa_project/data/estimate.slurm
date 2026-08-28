#!/bin/bash
#SBATCH --job-name=count_tokens
#SBATCH --partition=l4
#SBATCH --account=student
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=count_tokens_%j.out

source /home/la3g22/psdi_eln/eln_qa_project/scripts/main/trying_out_models/benchmark_env/bin/activate

python /home/la3g22/psdi_eln/eln_qa_project/data/estimate_qa_generation_tokens.py