#!/bin/bash
#SBATCH --job-name=ply2glb                 # Name of the job
#SBATCH --account=enalisn1                 # Account to charge resources to
#SBATCH --partition=shared                 # Partition (queue) to run in
#SBATCH --qos=normal                       # Quality of Service (priority class)

#SBATCH --nodes=1                          # Number of nodes
#SBATCH --ntasks=1                         # Number of MPI tasks

#SBATCH --cpus-per-task=12                 # CPU cores per task
#SBATCH --mem=48G                          # Total memory

#SBATCH --time=02:00:00                    # Walltime limit (HH:MM:SS)

#SBATCH --output=../SLURM_output/%x_slurm_%j.out            # Stdout file (%x=job name, %j=job ID)
#SBATCH --error=../SLURM_output/%x_slurm_%j.err             # Stderr file

#SBATCH --mail-type=ALL                    # Email notifications
#SBATCH --mail-user=ylu174@alumni.jhu.edu  # Email address

source "${SLURM_SUBMIT_DIR}/hpc_utils.sh"
clear_previous_logs
count_time_on

# main script here
cd $(git rev-parse --show-toplevel)

../blender/blender -b -P vis_utils/ply2glb.py \
    -- \
    --data_dir outputs/urdf \
    --subset sapien \
    --scenes all

count_time_off
