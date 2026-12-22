# Distributed Systems #5: Distributed Triangle Counting & PageRank with MPI

The 5th series of the Parallel Programming/Distributed Systems problems I have been working on for CMPT431:Distributed Systems @ Simon Fraser University.

This C++ parallel programming project upgrades distributed Triangle Counting and PageRank implementations from point-to-point MPI to collective communication strategies under Slurm. Each process builds its own graph representation and receives a contiguous vertex range via edge decomposition. Triangle Counting (triangle_counting_parallel) aggregates local counts using MPI_Gather (strategy 1) or MPI_Reduce with MPI_SUM (strategy 2). PageRank (page_rank_parallel) synchronizes vertex scores across iterations via MPI_Reduce plus MPI_Scatterv (strategy 1) or per-partition MPI_Reduce (strategy 2), supporting integer (USE_INT=1) and floating-point builds.

This project extends distributed graph processing by replacing basic point-to-point communication with collective MPI communication strategies (`MPI_Gather`, `MPI_Reduce`, and `MPI_Scatterv`) to implement **Triangle Counting** and **PageRank**.

> **Note:** Performance is sensitive to data layout in memory. We will try to avoid false sharing and poor memory access patterns.

---

## Table of Contents
- [Prerequisites & Environment](#prerequisites--environment)
- [Edge Decomposition Strategy](#edge-decomposition-strategy)
- [Triangle Counting (`triangle_counting_parallel.cpp`)](#triangle-counting-triangle_counting_parallelcpp)
  - [Strategies](#strategies)
  - [Command-Line Arguments](#command-line-arguments)
  - [Output Format](#output-format)
- [PageRank (`page_rank_parallel.cpp`)](#pagerank-page_rank_parallelcpp)
  - [Strategies](#strategies-1)
  - [Command-Line Arguments](#command-line-arguments-1)
  - [Output Format](#output-format-1)
- [Building & Running with Slurm](#building--running-with-slurm)
- [Testing & Graph Conversion](#testing--graph-conversion)
- [Timing Guidelines](#timing-guidelines)
- [Submission Guidelines](#submission-guidelines)

---

## Prerequisites & Environment
- It uses **Slurm** and **MPI**.
- **One thread per process:** Set `--cpus-per-task=1` in Slurm scripts.
- We always call `MPI_Finalize()` before exiting `main()`.
- Each MPI process maintains its own memory space and loads the entire graph independently. The memory limit is temporarily increased to **10GB** (`--mem=10G`).

---

## Edge Decomposition Strategy
Both Triangle Counting and PageRank distribute work across $P$ processes using **edge decomposition**. Each process receives a contiguous subset of vertices `[start_vertex, end_vertex)` such that the total out-degrees assigned to each process are roughly $m / P$ (where $n$ is the number of vertices and $m$ is the number of edges).

```cpp
// Edge decomposition strategy for a graph with n vertices and m edges for P processes
start_vertex = 0;
end_vertex = 0;

for (int i = 0; i < P; i++) {
    start_vertex = end_vertex;
    long count = 0;
    while (end_vertex < n) {
        // add vertices until we reach m/P edges
        count += g.vertices_[end_vertex].getOutDegree();
        end_vertex += 1;
        if (count >= m / P)
            break;
    }
    if (i == global_rank)
        break;
}
// Each process works on vertices [start_vertex, end_vertex).
```

---

## Triangle Counting (`triangle_counting_parallel.cpp`)

Each process iterates over its assigned vertices and counts triangles for every outgoing edge `(u, v)`. The root process (rank `0`) aggregates the `local_count` values from all processes and divides the total by `3` to obtain the number of unique triangles.

### Algorithm Pseudocode
```text
for each process P in parallel:
    local_count = 0
    for each vertex 'u' allocated to P:
        edges_processed += outDegree(u)
        for vertex 'v' in outNeighbor(u):
            local_count += count_triangles_for_edge(u, v)

    // --- synchronization phase start ---
    if P is root process:
        global_count = sum of local_count from all processes
    else:
        send local_count to root process (depending on strategy)
    // --- synchronization phase end ---

    if P is root process:
        global_count = global_count / 3
        print process statistics and global results
    else:
        print process statistics
```

### Strategies
| Strategy Flag | Name | Points | Implementation Details |
| :--- | :--- | :--- | :--- |
| `--strategy 1` | **Gather** | 20 | Allocate a buffer of size $P$ on the root process, collect all `local_count` values using `MPI_Gather()`, and sum the buffer entries on root. |
| `--strategy 2` | **Reduce** | 15 | Directly aggregate `local_count` values to the root process using `MPI_Reduce()` with the `MPI_SUM` operator. |

### Command-Line Arguments
- `--inputFile <string>`: Path to the input graph (without `.csr`/`.csc` extension).
- `--strategy <int>`: `1` (Gather) or `2` (Reduce).

### Output Format
Output must strictly match the expected formatting (including spaces and commas):
- Use `printf()` or single-line `std::cout` concatenation with `"\n"` (avoid `std::endl`) to prevent garbled logs.
- Root prints global stats; non-root processes print only their single-line statistics.

**Sample Output:**
```text
World size: 4
Communication strategy: 1
rank, edges, triangle_count, communication_time
0, 1383303, 161925, 0.007404
1, 1383303, 125397, 0.000026
2, 1383303, 155054, 0.000005
3, 1383305, 154830, 0.000005
Number of triangles: 597206
Number of unique triangles: 199068
Time taken (in seconds) : 0.08227
```

---

## PageRank (`page_rank_parallel.cpp`)

Each process computes PageRank contributions for its assigned vertices across `max_iterations`. At the end of each iteration, `next_page_rank` values are synchronized across processes and then reset to `0`. After all iterations, a final `MPI_Reduce()` sums all local PageRank values for verification.

### Algorithm Pseudocode
```text
for each process P in parallel:
    communication_time = 0.0
    for i = 0 to max_iterations - 1:
        for each vertex 'u' allocated to P: // Loop 1
            edges_processed += outDegree(u)
            for vertex 'v' in outNeighbor(u):
                next_page_rank[v] += (current_page_rank[u] / outDegree(u))

        // --- synchronization phase 1 start ---
        timer1.start()
        for each vertex 'u' allocated to P, aggregate next_page_rank[u] from all processes
        communication_time += timer1.stop()
        // --- synchronization phase 1 end ---

        for each vertex 'v' allocated to P: // Loop 2
            current_page_rank[v] = PAGERANK(next_page_rank[v])

        Reset next_page_rank[v] to 0 for all vertices

    local_sum = 0
    for each vertex 'v' allocated to P: // Loop 3
        local_sum += current_page_rank[v]

    // --- synchronization phase 2 start ---
    if P is root process:
        global_sum = aggregate local_sum from all processes using MPI_Reduce()
        print process statistics and global results
    else:
        print process statistics
    // --- synchronization phase 2 end ---
```

### Key Implementation Notes
1. In **Loop 1** and **Loop 2**, each process only operates on its allocated vertices.
2. Reset `next_page_rank` to `0` for **all** vertices at the end of every iteration.
3. Do **not** synchronize vertices individually; synchronize the entire contiguous subset assigned to each process.
4. Use `MPI_Reduce()` in **synchronization phase 2** to compute `global_sum` (replacing point-to-point communication from project 4).
5. **Only** synchronization phase 1 is counted toward `communication_time`.

### Strategies
| Strategy Flag | Name | Points | Implementation Details |
| :--- | :--- | :--- | :--- |
| `--strategy 1` | **Reduce and Scatter** | 25 | Root sums `next_page_rank` for all vertices using `MPI_Reduce()`, then distributes each process's assigned contiguous slice using `MPI_Scatterv()`. |
| `--strategy 2` | **Direct Reduce** | 25 | Each process directly sums `next_page_rank` for the vertices allocated to it using `MPI_Reduce()`. |

### Command-Line Arguments
- `--inputFile <string>`: Path to the input graph.
- `--nIterations <int>`: Number of PageRank iterations.
- `--strategy <int>`: `1` (Reduce and Scatter) or `2` (Direct Reduce).

### Building the Integer Version
Grading evaluates correctness using the integer version of PageRank. Compile with:
```bash
make USE_INT=1 page_rank_parallel
```

### Output Format
**Sample Output:**
```text
Using FLOAT
World size: 4
Communication strategy: 2
Iterations : 20
rank, num_edges, communication_time
0, 27666060, 0.748060
1, 27666060, 0.749769
2, 27666060, 0.733355
3, 27666100, 0.738441
Sum of page rank: 1966528.125000
Time taken (in seconds) : 1.26269
```

---

## Building & Running with Slurm

Example Slurm job script:
```bash
#!/bin/bash
#
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --partition=slow
#SBATCH --ntasks=4
#SBATCH --mem=10G

srun ./triangle_counting_parallel --inputFile /scratch/input_graphs/roadNet-CA --strategy 1
```

---

## Testing & Graph Conversion

### Running Validation Scripts
Test scripts are located at `/scratch/project5/test_scripts/`:
- `triangle_counting_tester.pyc`
- `page_rank_tester.pyc`

**Important:** Always run these scripts inside a Slurm job with `--ntasks=4`, `--nodes=1`, `--partition=slow`, and **do not** prefix the `python3` command with `srun` (the script launches MPI internally).

```bash
#!/bin/bash
#
#SBATCH --cpus-per-task=1
#SBATCH --nodes=1
#SBATCH --partition=slow
#SBATCH --ntasks=4
#SBATCH --mem=10G

python3 /scratch/project5/test_scripts/triangle_counting_tester.pyc --execPath=$HOME/my_project5_solutions/triangle_counting_parallel
```

### Sample Graphs
Pre-converted graphs are available at `/scratch/input_graphs/`:
- `lj.csr` / `lj.csc`
- `roadNet-CA.csr` / `roadNet-CA.csc`
- `test_25M_50M.csr` / `test_25M_50M.csc`

### Creating Custom Test Graphs
1. Create an edge list file `testGraph.txt` (one edge per line, e.g., `1 2`).
2. Convert it to CSR/CSC binary format:
   ```bash
   /scratch/input_graphs/SNAPtoBinary testGraph.txt testGraphConverted
   ```
3. Run your executable with `--inputFile "testGraphConverted"`.

---

## Timing Guidelines
Use the provided `timer` class to measure specific code regions:

```cpp
timer t1;
t1.start();
/* Code region to be measured */
double time_taken = t1.stop();
```

For cumulative timing inside a loop:
```cpp
double time_taken = 0.0;
timer t1;
while (condition) {
    /* Non-measured code */
    t1.start();
    /* Measured code */
    time_taken += t1.stop();
    /* Non-measured code */
}
```

---
