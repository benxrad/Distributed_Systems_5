#include <iostream>
#include <cstdio>
#include <cinttypes>
#include "core/utils.h"
#include "core/graph.h"
#include <mpi.h>
#include <vector>

#ifdef USE_INT
#define INIT_PAGE_RANK 100000
#define EPSILON 1000
#define PAGE_RANK(x) (15000 + (5 * x) / 6)
#define CHANGE_IN_PAGE_RANK(x, y) std::abs(x - y)
#define PAGERANK_MPI_TYPE MPI_INT64_T
#define PR_FMT "%" PRId64
typedef int64_t PageRankType;
#else
#define INIT_PAGE_RANK 1.0
#define EPSILON 0.01
#define DAMPING 0.85
#define PAGE_RANK(x) (1 - DAMPING + DAMPING * x)
#define CHANGE_IN_PAGE_RANK(x, y) std::fabs(x - y)
#define PAGERANK_MPI_TYPE MPI_FLOAT
#define PR_FMT "%f"
typedef float PageRankType;
#endif

void pageRankParallel(Graph &g, uintV start_vertex, uintV end_vertex,
                      const PageRankType *pr_curr, PageRankType *pr_next,
                      uintV &total_edges_processed)
{
    uintV edges_processed = 0;
    for (uintV u = start_vertex; u < end_vertex; ++u)
    {
        const uintE out_degree = g.vertices_[u].getOutDegree();
        edges_processed += out_degree;
        if (out_degree == 0)
            continue;
        const PageRankType contribution = pr_curr[u] / out_degree;
        for (uintE i = 0; i < out_degree; ++i)
        {
            const uintV v = g.vertices_[u].getOutNeighbor(i);
            pr_next[v] += contribution;
        }
    }
    total_edges_processed += edges_processed;
}

// updates pr_curr with the accumulated pr_next's from all processes

void calculate_pr_curr(PageRankType *pr_curr, const PageRankType *pr_next,
                       uintV start_index, uintV end_index)
{
    for (uintV u = start_index; u < end_index; u++)
    {
        pr_curr[u] = PAGE_RANK(pr_next[u]);
    }
}

// sum up pr_curr
PageRankType sum_pr_curr(const PageRankType *pr_curr, uintV start_vertex, uintV end_vertex)
{
    PageRankType local_sum = 0;
    for (uintV u = start_vertex; u < end_vertex; u++)
    {
        local_sum += pr_curr[u];
    }
    return local_sum;
}
int main(int argc, char *argv[])
{
    MPI_Init(NULL, NULL); // initialize

    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    const int P = world_size;
    uintV total_edges_processed = 0;
    double communication_time = 0.0;

    // Get the rank of the process
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    // Get the name of the processor
    char processor_name[MPI_MAX_PROCESSOR_NAME];
    int name_len;
    MPI_Get_processor_name(processor_name, &name_len);

    cxxopts::Options options("page_rank_push", "Calculate page_rank using serial and parallel execution");
    options.add_options("", {
                                {"nIterations", "Maximum number of iterations", cxxopts::value<uint>()->default_value(DEFAULT_MAX_ITER)},
                                {"strategy", "Communication strategy: 1 = Reduce and Scatter, 2 = Direct Reduce", cxxopts::value<uint>()->default_value(DEFAULT_STRATEGY)},
                                {"inputFile", "Input graph file path", cxxopts::value<std::string>()->default_value("/scratch/input_graphs/roadNet-CA")},
                            });

    auto cl_options = options.parse(argc, argv);
    uint strategy = cl_options["strategy"].as<uint>();
    uint max_iterations = cl_options["nIterations"].as<uint>();
    std::string input_file_path = cl_options["inputFile"].as<std::string>();

    if (strategy != 1 && strategy != 2)
    {
        if (world_rank == 0)
            std::fprintf(stderr, "Errrrrorrr !!!!!!!!!! strategy!\n");
        MPI_Finalize();
        return 1;
    }

    if (world_rank == 0)
    {
#ifdef USE_INT
        std::printf("Using INT\n");
#else
        std::printf("Using FLOAT\n");
#endif
        // Get the world size and print it out here
        // std::printf("World size : %d\n", world_size);

        std::printf("World size : %d\n", P);
        std::printf("Communication strategy : %d\n", strategy);
        std::printf("Iterations : %d\n", max_iterations);
        std::printf("rank, num_edges, communication_time\n");
    }

    Graph g;
    g.readGraphFromBinary<int>(input_file_path);

    // pageRankSerial(g, max_iterations);

    // process specific variables

    uintV n = g.n_;
    uintV m = g.m_;
    PageRankType *pr_curr = new PageRankType[n];
    PageRankType *pr_next = new PageRankType[n];
    PageRankType *reduced_pr = strategy == 1 && world_rank == 0 ? new PageRankType[n] : nullptr; // only allocate this if we on ROOT!
    std::vector<int> vertex_counts(P);
    std::vector<int> displacements(P); // using int vectors for these 2 cause we need to pass them as parameters to reduce n scatter...

    uintV *start_indexes = new uintV[P];
    uintV *end_indexes = new uintV[P];
    uintV *edge_counts = new uintV[P];

    timer communication_timer;
    timer total_timer;

    uintV start_vertex = 0;
    uintV end_vertex = 0;

    total_timer.start();
    // all processes calculate the start_vertex and end_vertex and edge_count
    for (int i = 0; i < world_size; i++)
    {
        long edge_count = 0;
        start_vertex = end_vertex;
        // if (world_rank == 0)x-
        // {
        //     std::cout << "at iteration: " << i << " the start_vertex is :" << start_vertex << "\n";
        // }

        while (end_vertex < n)
        {
            // add vertices until we reach m/P edges.

            edge_count += g.vertices_[end_vertex].getOutDegree();
            end_vertex += 1;

            if (edge_count >= m / P)
            {
                break;
            }
        }

        // if it's the last process, give it all the leftovers
        if (i == (P - 1))
        {
            // add the leftover edges:
            for (uintV j = end_vertex; j < n; j++)
            {

                edge_count += g.vertices_[j].getOutDegree();
            }
            // set the end bound equal to the LAST VERTEX INDEX so
            // process {world_rank = P-1}'s interval is [start_vertex, n)
            end_vertex = n;
        }

        // if (i == world_rank)
        // {
        //     // printf("________________process %d has range : [%lu,%lu)\n", world_rank, start_vertex,end_vertex);
        //     std::cout << "iteration:[" << i << "]________________process " << world_rank << "  has range : [" << start_vertex << "," << end_vertex << ")\n";
        // }

        start_indexes[i] = start_vertex;
        end_indexes[i] = end_vertex;
        edge_counts[i] = edge_count;
        vertex_counts[i] = end_vertex - start_vertex;
        displacements[i] = start_vertex;
        // we want the loop to continue if it's root so we get all details about all processes
    }

    // if(world_rank ==0){
    //     std::cout << "start_indexes:";
    //     for (int i = 0; i < world_size; ++i)
    //         std::cout << ' ' << start_indexes[i];
    //     std::cout << "\nend_indexes:";
    //     for (int i = 0; i < world_size; ++i)
    //         std::cout << ' ' << end_indexes[i];
    //     std::cout << "\nedge_counts:";
    //     for (int i = 0; i < world_size; ++i)
    //         std::cout << ' ' << edge_counts[i];
    //     std::cout << '\n';
    // }

    // initialize curr_pr for the first time:
    for (uintV i = 0; i < n; i++)
    {
        pr_curr[i] = INIT_PAGE_RANK;
    }
    // section :calculation of next_pr will happen max_iteration times, each time we need synchronization phase 1 in the middle
    for (int iter = 0; iter < max_iterations; iter++)
    {
        // reset pr_next before each iteration
        for (uintV i = 0; i < n; i++)
        {
            pr_next[i] = 0.0;
        }
        pageRankParallel(g, start_indexes[world_rank], end_indexes[world_rank],
                         pr_curr, pr_next, total_edges_processed);

        communication_timer.start();
        if (strategy == 1)
        {

            // summ all vertex contributions only when on ROOT node in a separate buffer
            MPI_Reduce(pr_next, reduced_pr, n, PAGERANK_MPI_TYPE,
                       MPI_SUM, 0, MPI_COMM_WORLD);

            // Each process receives only the vertices it owns. Separate send
            // and receive buffers also avoid aliasing on rank 0------------

            /*
                    int MPI_Scatterv(const void *sendbuf, const int sendcounts[], const int
        displs[],
            MPI_Datatype sendtype, void *recvbuf, int recvcount,
            MPI_Datatype recvtype, int root, MPI_Comm comm)
            */
            MPI_Scatterv(reduced_pr, vertex_counts.data(), displacements.data(),
                         PAGERANK_MPI_TYPE, pr_next + start_indexes[world_rank],
                         vertex_counts[world_rank], PAGERANK_MPI_TYPE,
                         0, MPI_COMM_WORLD);
        }
        else
        {
            // All processes call the same reductions in owner order to avoido deadlocks. Each
            // owner receives the sum directly for its own vertex range

            for (int owner = 0; owner < P; ++owner)
            {
                PageRankType *segment = pr_next + start_indexes[owner];
                // The owner already has its contribution in the receive buffer.
                // Ranges are disjoint, so this cannot affect later reductions.
                MPI_Reduce(world_rank == owner ? MPI_IN_PLACE : segment,
                           segment, vertex_counts[owner], PAGERANK_MPI_TYPE,
                           MPI_SUM, owner, MPI_COMM_WORLD);

                // MPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm, ierror)
            }
        }
        communication_time += communication_timer.stop();

        // section: now calcualte new pr_curr's for all processes:
        calculate_pr_curr(pr_curr, pr_next, start_indexes[world_rank], end_indexes[world_rank]);
    }

    // Only the local PageRank sums are communicated for final reporting.
    PageRankType local_sum = sum_pr_curr(pr_curr, start_indexes[world_rank], end_indexes[world_rank]);
    PageRankType total_rank = 0;
    MPI_Reduce(&local_sum, &total_rank, 1, PAGERANK_MPI_TYPE,
               MPI_SUM, 0, MPI_COMM_WORLD);
    const double total_time = total_timer.stop();

    // Every process prints its own statistics, including rank 0.
    std::printf("%d, %llu, %.6f\n", world_rank,
                static_cast<unsigned long long>(total_edges_processed), communication_time);
    std::fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);

    if (world_rank == 0)
    {
        std::printf("Sum of page rank : " PR_FMT "\n", total_rank);
        std::printf("Time taken (in seconds) : %.6f\n", total_time);
    }

    delete[] pr_curr;
    delete[] pr_next;
    delete[] reduced_pr;
    delete[] start_indexes;
    delete[] end_indexes;
    delete[] edge_counts;

    MPI_Finalize();
    return 0;
}
