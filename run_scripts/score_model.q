#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --job-name=score_model
#SBATCH --cpus-per-task=64
#SBATCH --mail-user=kateryna.andrych@mq.edu.au
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=FAIL
#SBATCH --mail-type=END
#SBATCH --time=0-1:00:00
#SBATCH --mem=32G
#SBATCH --output=scoring.%j.out
#SBATCH --error=scoring.%j.err

set -euo pipefail
echo "HOSTNAME = $HOSTNAME"
echo "HOSTTYPE = $HOSTTYPE"
echo Time is `date`
echo Directory is `pwd`

export OMP_NUM_THREADS=64
export OMP_STACKSIZE=1024m
export OMP_SCHEDULE=dynamic


# --- Make 'module' available on compute nodes (portable across sites) ---
if [ -f /etc/profile.d/modules.sh ]; then
  source /etc/profile.d/modules.sh
elif [ -f /usr/share/Modules/init/bash ]; then
  source /usr/share/Modules/init/bash
fi

module --force purge
module load python-scientific/3.11.5-foss-2023b


source /home/kandrych/venvs/obriy311/bin/activate


base_path=`pwd`

exec python -u /fred/oz061/kandrych/modelling_optimisation/score_model.py \
  --model-dir "$base_path/smac_results" \
  --fidelity-config "$base_path/fidelity.txt" \
  --data-root demo_ozstar \
  --plot-intermediate \
  --correct-unresolved-polarimetry \
  --unresolved-correction-radius-px 3