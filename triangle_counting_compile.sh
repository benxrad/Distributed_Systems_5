#!/usr/bin/env bash
# mpic++ -std=c++14 -O3 -o triangle_counting_parallel triangle_counting_parallel.cpp

make triangle_counting_parallel

sleep 0.1

sbatch --wait ./triangle_script_1.script

sleep 0.1
echo "-------------------------"

latest=""
for file in slurm-*.out; do
    [[ -f "$file" && "$file" =~ ^slurm-[0-9]+\.out$ ]] || continue
    [[ -z "$latest" || "$file" -nt "$latest" ]] && latest="$file"
done
if [[ -n "$latest" ]]; then
    cat -- "$latest"
else
    echo "No Slurm output files found." >&2
fi
echo "-------------------------"

sbatch --wait ./mpi.script

#--------------------------------------------------------------------
sbatch --wait ./triangle_script_2.script
sleep 0.1
echo "-------------------------"

latest=""
for file in slurm-*.out; do
    [[ -f "$file" && "$file" =~ ^slurm-[0-9]+\.out$ ]] || continue
    [[ -z "$latest" || "$file" -nt "$latest" ]] && latest="$file"
done
if [[ -n "$latest" ]]; then
    cat -- "$latest"
else
    echo "No Slurm output files found." >&2
fi
echo "-------------------------"
