#include <iostream>
#include <cstdio>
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
#define PR_FMT "%ld"
typedef int64_t PageRankType;
#else
#define INIT_PAGE_RANK 1.0
#define PAGERANK_MPI_TYPE MPI_FLOAT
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

void addToNextPR(const PageRankType *source, PageRankType *pr_next, uintV n)
{
    for (uintV i = 0; i < n; ++i)
    {
        pr_next[i] += source[i];
    }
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
                                {"strategy", "Strategy to be used", cxxopts::value<uint>()->default_value(DEFAULT_STRATEGY)},
                                {"inputFile", "Input graph file path", cxxopts::value<std::string>()->default_value("/scratch/input_graphs/roadNet-CA")},
                            });

    auto cl_options = options.parse(argc, argv);
    uint strategy = cl_options["strategy"].as<uint>();
    uint max_iterations = cl_options["nIterations"].as<uint>();
    std::string input_file_path = cl_options["inputFile"].as<std::string>();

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
    PageRankType *phase1_receive_buffer = world_rank == 0 ? new PageRankType[n] : nullptr;

    uintV *start_indexes = new uintV[P];
    uintV *end_indexes = new uintV[P];
    uintV *edge_counts = new uintV[P];
    uintV *vertices_count = new uintV[P];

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
        vertices_count[i] = end_vertex - start_vertex;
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

        // now send pr_next to ROOT
        // tag 77, phase 1 next_pr

        // for strategy 1 we'd need to first send all calculated, full-sized pr-next's to ROOT and then aggregate at ROOT node.
        // Use MPI_reduce() & MPI_Scatterv()
        if (world_rank == 0)
        {
            PageRankType *receive_buffer = new PageRankType[n];
            MPI_Reduce(&pr_next, &receive_buffer, n, PAGERANK_MPI_TYPE,
                       MPI_SUM, 0, MPI_COMM_WORLD);
        }
        else
        {
            MPI_Reduce(&pr_next, nullptr, n, PAGERANK_MPI_TYPE,
                       MPI_SUM, 0, MPI_COMM_WORLD);
        }

        // MPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm, ierror)
        /*
        Input Parameters
            sendbuf
            Address of send buffer (choice).
            count
            Number of elements in send buffer (integer).
            datatype
            Data type of elements of send buffer (handle).
            op
            Reduce operation (handle).
            root
            Rank of root process (integer).
            comm
            Communicator (handle).

        Output Parameters
            recvbuf
            Address of receive buffer (choice, significant only at root).
            request
            Request (handle, non-blocking only).
            IERROR

        */

        
        // Matching blocking sends and receives synchronize the two phases.

        //--------------------------------------------------------------------------------

        // now instead of sending the whole pr_next individually to each process from ROOT,,,
        // we will MPI_SCATTERV() to send varying number of vertices to each process

        if(world_rank==0){
            //vertices_count
            //
                    MPI_Scatterv(pr_next, scounts, displs, MPI_INT,
                     rbuf, 100, MPI_INT, root, comm);

        }else{
            
        }
        /*
        int MPI_Scatterv(const void *sendbuf, const int sendcounts[], const int
        displs[],
            MPI_Datatype sendtype, void *recvbuf, int recvcount,
            MPI_Datatype recvtype, int root, MPI_Comm comm)
        
Input Parameters
                sendbuf
                Address of send buffer (choice, significant only at root).
                sendcounts
                Integer array (of length group size) specifying the number of elements to send to each processor.
                displs
                Integer array (of length group size). Entry i specifies the displacement (relative to sendbuf) from which to take the outgoing data to process i.
                sendtype
                Datatype of send buffer elements (handle).
                recvcount
                Number of elements in receive buffer (integer).
                recvtype
                Datatype of receive buffer elements (handle).
                root
                Rank of sending process (integer).
                comm
                Communicator (handle).

Output Parameters
                recvbuf
                Address of receive buffer (choice).
                request
                Request (handle, non-blocking only).
                IERROR
                Fortran only: Error status (integer).


  MPI_Comm comm;
        int gsize,*sendbuf;
        int root, rbuf[100], i, *displs, *scounts;
    ...
    MPI_Comm_size(comm, &gsize);
        sendbuf = (int *)malloc(gsize*stride*sizeof(int));
        ...
        displs = (int *)malloc(gsize*sizeof(int));
        scounts = (int *)malloc(gsize*sizeof(int));
        for (i=0; i<gsize; ++i) {
            displs[i] = i*stride;
            scounts[i] = 100;
        }
        MPI_Scatterv(sendbuf, scounts, displs, MPI_INT,
                     rbuf, 100, MPI_INT, root, comm);


        */
        if (world_rank != 0)
        {
            // wait on receive from ROOT
            communication_timer.start(); // non root
            uintV phase1_receive_size = end_indexes[world_rank] - start_indexes[world_rank];
            // use tag 777 to receive chunk from ROOT
            MPI_Recv(
                /* data         = */ pr_next + start_indexes[world_rank],
                /* count        = */ phase1_receive_size,
                /* datatype     = */ PAGERANK_MPI_TYPE,
                /* source       = */ 0,
                /* tag          = */ 777,
                /* communicator = */ MPI_COMM_WORLD,
                /* status       = */ MPI_STATUS_IGNORE);
            communication_time += communication_timer.stop(); // non root
            // now the NON-ROOT process has an updated pr_next
        }
        else
        {
            // ROOT splits next_pr into chunks
            communication_timer.start(); // root
            uintV phase1_send_chunk_size;
            for (int n = 1; n < P; n++)
            {
                phase1_send_chunk_size = end_indexes[n] - start_indexes[n];

                MPI_Send(
                    /* data         = */ pr_next + start_indexes[n],
                    /* count        = */ phase1_send_chunk_size,
                    /* datatype     = */ PAGERANK_MPI_TYPE,
                    /* destination  = */ n,
                    /* tag          = */ 777,
                    /* communicator = */ MPI_COMM_WORLD);
            }
            communication_time += communication_timer.stop();
        }

        // section: now calcualte new pr_curr's for all processes:
        calculate_pr_curr(pr_curr, pr_next, start_indexes[world_rank], end_indexes[world_rank]);
    }

    // after n iterations of phase 1, enter phase 2
    // sum up pr_curr
    PageRankType local_sum = sum_pr_curr(pr_curr, start_indexes[world_rank], end_indexes[world_rank]);

    // at thit point we have the local sums for all PROCESSES
    PageRankType rank_list[P];
    double comm_times[P];
    uintV edges_count_list[P];
    PageRankType total_rank = 0;

    if (world_rank == 0)
    {
        total_rank += local_sum;
        comm_times[0] = {communication_time};
        edges_count_list[0] = {total_edges_processed};
    }

    if (world_rank != 0)
    {

        // send total edges processed to 0;;; 101: total_edges_processed
        MPI_Send(
            /* data         = */ &total_edges_processed,
            /* count        = */ 1,
            /* datatype     = */ MPI_UNSIGNED,
            /* destination  = */ 0,
            /* tag          = */ 101,
            /* communicator = */ MPI_COMM_WORLD);

        // send communication times to 0;;; 100: comm_time
        MPI_Send(
            /* data         = */ &communication_time,
            /* count        = */ 1,
            /* datatype     = */ MPI_DOUBLE,
            /* destination  = */ 0,
            /* tag          = */ 100,
            /* communicator = */ MPI_COMM_WORLD);

        // send local sums to root;;; 99: local_sum
        MPI_Send(
            /* data         = */ &local_sum,
            /* count        = */ 1,
            /* datatype     = */ PAGERANK_MPI_TYPE,
            /* destination  = */ 0,
            /* tag          = */ 99,
            /* communicator = */ MPI_COMM_WORLD);
    }
    else
    {
        // receive from PROCESSES
        for (int j = 1; j < P; j++)
        {
            PageRankType tmp_rank;
            double tmp_time;
            uintV tmp_edges;
            // total edges : 101
            MPI_Recv(
                /* data         = */ &tmp_edges,
                /* count        = */ 1,
                /* datatype     = */ MPI_UNSIGNED,
                /* source       = */ j,
                /* tag          = */ 101,
                /* communicator = */ MPI_COMM_WORLD,
                /* status       = */ MPI_STATUS_IGNORE);

            // comm_time 100
            MPI_Recv(
                /* data         = */ &tmp_time,
                /* count        = */ 1,
                /* datatype     = */ MPI_DOUBLE,
                /* source       = */ j,
                /* tag          = */ 100,
                /* communicator = */ MPI_COMM_WORLD,
                /* status       = */ MPI_STATUS_IGNORE);
            // local sums: 99
            MPI_Recv(
                /* data         = */ &tmp_rank,
                /* count        = */ 1,
                /* datatype     = */ PAGERANK_MPI_TYPE,
                /* source       = */ j,
                /* tag          = */ 99,
                /* communicator = */ MPI_COMM_WORLD,
                /* status       = */ MPI_STATUS_IGNORE);
            // receive and aggrigate

            total_rank += tmp_rank;
            if (j < P)
            {
                rank_list[j] = tmp_rank;
                edges_count_list[j] = tmp_edges;
                comm_times[j] = tmp_time;
            }
            // printf("ROOT#%d received a next_pr from pid #%d.\n",world_rank, j);
        }
    }
    const double total_time = total_timer.stop();

    MPI_Barrier(MPI_COMM_WORLD);
    // printf("pid#%d reached FINAL BARRIER.\n", world_rank);

    if (world_rank == 0)
    {
        for (int j = 1; j < P; ++j)
        {
            std::printf("%d, %llu, %.6f \n", j,
                        static_cast<unsigned long long>(edges_count_list[j]), comm_times[j]);
        }
        std::printf("0, %llu, %.6f\n",
                    static_cast<unsigned long long>(edges_count_list[0]), comm_times[0]);
        std::printf("Sum of page rank : " PR_FMT "\n", total_rank);
        std::printf("Time taken (in seconds) : %.6f\n", total_time);
    }

    delete[] pr_curr;
    delete[] pr_next;
    delete[] phase1_receive_buffer;
    delete[] start_indexes;
    delete[] end_indexes;
    delete[] edge_counts;

    MPI_Finalize();
    return 0;
}
