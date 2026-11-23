#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --job-name=mcfost_tau_1.6
#SBATCH --chdir=/fred/oz061/kandrych/smac/1_tapered_2zones_dubrulle/lower_precision/wider_term_eq/sed_pdi_alma_interf_warmstart/smac_results
#SBATCH --output=mcfost_tau_surface.%j.out
#SBATCH --error=mcfost_tau_surface.%j.err
#SBATCH --mail-user=kateryna.andrych@mq.edu.au
#SBATCH --mail-type=BEGIN,FAIL,END
#SBATCH --time=0-02:00:00
#SBATCH --mem=15G

set -euo pipefail

cd /fred/oz061/kandrych/smac/1_tapered_2zones_dubrulle/lower_precision/wider_term_eq/sed_pdi_alma_interf_warmstart/smac_results

echo "HOSTNAME = ${HOSTNAME:-unknown}"
echo "Time = $(date)"
echo "Directory = $PWD"

ulimit -s unlimited
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OMP_STACKSIZE=1024m
export OMP_SCHEDULE=dynamic
export PATH="/home/kandrych/splash/bin:$PATH"

if [[ ! -f model.para ]]; then
    echo "ERROR: model.para not found in $PWD" >&2
    exit 1
fi

srun mcfost model.para -img 0.8 -tau=1_surface
