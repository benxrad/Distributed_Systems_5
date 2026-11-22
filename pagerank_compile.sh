#!/usr/bin/env bash
# mpic++ -std=c++14 -O3 -o triangle_counting_parallel triangle_counting_parallel.cpp

make USE_INT=1 page_rank_parallel

sleep 0.1

sbatch --wait ./pagerank_test_script1.script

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

#------------------------------------------------------------------------------------
sbatch --wait ./pagerank_test_script2.script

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