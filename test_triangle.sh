#!/bin/bash
#
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --partition=slow
#SBATCH --mem=10G

python3 /scratch/assignment4/test_scripts/triangle_counting_tester.pyc --execPath=$HOME/my_assignment4_solutions/triangle_counting_parallel
