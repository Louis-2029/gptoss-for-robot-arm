#!/bin/bash
#SBATCH --partition=a100
#SBATCH --job-name=parameter_tune_hnn_1
#SBATCH --qos=qos_gpu
#SBATCH --account=svillar3_gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=05:00:00
#SBATCH --mem-per-cpu=8G
#SBATCH --output=setup.out
#SBATCH --mail-type=begin,end,fail
#SBATCH --mail-user=ylu174@jhu.edu

module load anaconda3/2024.02-1
conda activate gpt-oss
cd ..
jupyter nbconvert --execute --to pdf  setup.ipynb \
--ExecutePreprocessor.kernel_name=gpt-oss --output ../jupyter_pdf_output/setup.pdf