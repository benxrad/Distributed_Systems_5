
sbatch --wait ./triangle_sbatch_test_script.sh

sleep 0.2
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

