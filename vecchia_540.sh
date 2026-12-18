#!/bin/bash
# dhps_540 Vecchia joint posterior-predictive draws 1..100 into vecchia_540/ (draw k uses MCMC trace row
# 20 (k - 1), i.e. rows 0, 20, ..., 1980), on the grid of 5 x 5 blocks of the PfPR raster, m = 60.
# Draw 1 first selects the ordering + conditioning sets and saves them to vecchia_540/neighbours_s1
# (~3 min, 2.2 GB); every other draw reuses them (~30 s, 0.7 GB each). Draws whose 31 GeoTIFFs all
# exist are skipped, so the script can be re-run after a partial run.
#
#   bash vecchia_540.sh                                   # all draws in sequence (~1 h with 4 cores)
#   jid=$(sbatch --parsable --array=1 vecchia_540.sh)     # Slurm: draws 1-10 (and the neighbour sets) ...
#   sbatch --dependency=afterok:$jid --array=2-10 vecchia_540.sh   # ... then draws 11-100 in parallel
#   DRAWS="2 6" bash vecchia_540.sh                       # chosen draws only
#SBATCH --job-name=vecchia540
#SBATCH --account=punim0300
#SBATCH --partition=sapphire
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=vecchia_540/logs/slurm-%A_%a.out
source ~/.bashrc >/dev/null 2>&1
mamba activate dhps_mapping || { echo 'mamba activate failed'; exit 1; }
set -u   # only after bashrc/mamba, which use unset variables
# sbatch runs a copy of this script, so use the submit folder there; otherwise the script's own folder
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "$(readlink -f "$0")")"; fi
OUT=vecchia_540
NBR=$OUT/neighbours_s1
ARGS="--out-dir $OUT --m 60 --agg 5"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then   # task t: draws 10 (t - 1) + 1 .. 10 t
    t=$SLURM_ARRAY_TASK_ID
    DRAWS=${DRAWS:-$(seq $((10 * (t - 1) + 1)) $((10 * t)))}
else
    DRAWS=${DRAWS:-$(seq 1 100)}
fi
mkdir -p $OUT/logs
echo "$(hostname): draws" $DRAWS

if [ ! -f $NBR/order.npz ]; then   # draw 1 selects and saves the conditioning sets
    python vecchia_draw.py $ARGS --draw 1 --save-nbr $NBR > $OUT/logs/run_s1.log 2>&1 \
        || { echo "draw 1 (neighbour selection) FAILED"; exit 1; }
    echo "draw 1 done, conditioning sets saved to $NBR"
fi
fail=0
for k in $DRAWS; do
    n=$(ls $OUT/tif/s$k/Resistance_jointdraw_s${k}_*.tif 2>/dev/null | wc -l)
    if [ "$n" -eq 31 ]; then echo "draw $k exists, skipped"; continue; fi
    if python vecchia_draw.py $ARGS --draw $k --reuse-nbr $NBR > $OUT/logs/run_s$k.log 2>&1; then
        echo "draw $k done"
    else
        echo "draw $k FAILED"; fail=1
    fi
done
exit $fail
