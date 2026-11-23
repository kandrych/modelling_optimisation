#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --job-name=model_all_unres
#SBATCH --cpus-per-task=56
#SBATCH --mail-user=kateryna.andrych@mq.edu.au
#SBATCH --mail-type=BEGIN,FAIL,END
#SBATCH --time=0-20:00:00
#SBATCH --mem=40G
#SBATCH --output=driver.%j.out
#SBATCH --error=driver.%j.err

set -euo pipefail

base_path="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$base_path"

echo "HOSTNAME = ${HOSTNAME:-unknown}"
echo "Time = $(date)"
echo "Directory = $PWD"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-56}"
export OMP_STACKSIZE=1024m
export OMP_SCHEDULE=dynamic

# Make module available on compute nodes.
if [ -f /etc/profile.d/modules.sh ]; then
  source /etc/profile.d/modules.sh
elif [ -f /usr/share/Modules/init/bash ]; then
  source /usr/share/Modules/init/bash
fi

module --force purge
module load python-scientific/3.11.5-foss-2023b

source /home/kandrych/venvs/obriy311/bin/activate

python -u /fred/oz061/kandrych/modelling_optimisation/run_model.py \
  --data-root demo_ozstar \
  --working-root "$base_path" \
  --para-file simulation.para \
  --fidelity-config fidelity.txt \
  --phantom /path/to/phantom/snapshot_00042 \
  --output-dir "model_results"
