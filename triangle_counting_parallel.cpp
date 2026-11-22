#include <iostream>
#include <cstdio>
#include "core/utils.h"
#include "core/graph.h"
#include <mpi.h>
#include <stdio.h>

int P = 4;                // number of processes, deafult is 4
uintV m;                  // number of edges
long triangle_count = -1; // local triangle count def -1 for error check.
long edge_count;
double time_taken;

long countTriangles(uintV *array1, uintE len1, uintV *array2, uintE len2,
                    uintV u, uintV v)
{
  uintE i = 0, j = 0; // indexes for array1 and array2
  long count = 0;

  if (u == v)
    return count;

  while ((i < len1) && (j < len2))
  {
    if (array1[i] == array2[j])
    {
      if ((array1[i] != u) && (array1[i] != v))
      {
        count++;
      }
      else
      {
        // triangle with self-referential edge -> ignore
      }
      i++;
      j++;
    }
    else if (array1[i] < array2[j])
    {
      i++;
    }
    else
    {
      j++;
    }
  }
  return count;
}

void triangleCountParallel(Graph &g, uintV start_vertex, uintV end_vertex, int world_rank, long edge_count)
{
  // compute the triangle counts for these vertices: [start_index,end_index)
  triangle_count = 0;
  uintV n = g.n_;

  timer t1;
  t1.start();
  for (uintV u = start_vertex; u < end_vertex; u++)
  {
    uintE out_degree = g.vertices_[u].getOutDegree();
    for (uintE i = 0; i < out_degree; i++)
    {
      uintV v = g.vertices_[u].getOutNeighbor(i);
      triangle_count += countTriangles(g.vertices_[u].getInNeighbors(),
                                       g.vertices_[u].getInDegree(),
                                       g.vertices_[v].getOutNeighbors(),
                                       g.vertices_[v].getOutDegree(),
                                       u,
                                       v);
    }
  }

  // For every thread, print out the following statistics:
  // rank, edges, triangle_count, communication_time
  // 0, 17248443, 144441858, 0.000074
  // 1, 17248443, 152103585, 0.000020
  // 2, 17248443, 225182666, 0.000034
  // 3, 17248444, 185596640, 0.000022

  time_taken = t1.stop();

  // Print out overall statistics
  // std::printf("#%d: Number of triangles : %ld\n", world_rank, triangle_count);

  // std::printf("Number of unique triangles : %ld\n", triangle_count / 3);
  // std::printf("Time taken (in seconds) : %f\n", time_taken);
}

int main(int argc, char *argv[])
{
  MPI_Init(NULL, NULL); // initialize

  int world_size;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  P = world_size;

  // Get the rank of the process
  int world_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

  // Get the name of the processor
  char processor_name[MPI_MAX_PROCESSOR_NAME];
  int name_len;
  MPI_Get_processor_name(processor_name, &name_len);

  // printf("Hello world from processor %s, rank %d out of %d processors\n",processor_name, world_rank, world_size);

  cxxopts::Options options("triangle_counting_serial", "Count the number of triangles using serial and parallel execution");
  options.add_options("custom", {
                                    {"strategy", "Strategy to be used", cxxopts::value<uint>()->default_value(DEFAULT_STRATEGY)},
                                    {"inputFile", "Input graph file path", cxxopts::value<std::string>()->default_value("/scratch/input_graphs/roadNet-CA")},
                                });

  auto cl_options = options.parse(argc, argv);
  uint strategy = cl_options["strategy"].as<uint>();
  std::string input_file_path = cl_options["inputFile"].as<std::string>();

  // Get the world size and print it out here
  // std::printf("World size : %d\n", world_size);
  // std::printf("Communication strategy : %d\n", strategy);

  // section: print header only if world_rank==0:

  if (world_rank == 0)
  {
    std::printf("World size : %d\n", world_size);
    std::printf("Communication strategy : %d\n", strategy);
    std::printf("rank, edges, triangle_count, communication_time\n");
    std::fflush(stdout);
  }

  Graph g;
  g.readGraphFromBinary<int>(input_file_path);

  timer total_timer;
  double total_time_recorded=0;
  total_timer.start();
  // need to find the bound [start_vertex,end_vertex) for each process
  // section: edge decomposition
  uintV start_vertex = 0;
  uintV end_vertex = 0;
  uintV n = g.n_;
  uintV m = g.m_;
  // printf("--> m/p:%ld\n", m / P);
  timer decomp_timer;
  double decomp_time = 0;
  decomp_timer.start();

  for (int i = 0; i < world_size; i++)
  {
    start_vertex = end_vertex;
    long count = 0;
    while (end_vertex < n)
    {
      // add vertices until we reach m/P edges.
      count += g.vertices_[end_vertex].getOutDegree();
      end_vertex += 1;

      if (count >= m / P)
      {
        break;
      }
    }
    if (i == world_rank)
    {
      edge_count = count;
      if (world_rank == P - 1)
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
      // printf("##### process #%d: [%ld,%ld)\n", world_rank, start_vertex, end_vertex);
      break;
    }
  }
  decomp_time = decomp_timer.stop();
  // triangleCountParallel(g, world_rank);
  // triangleCountParallel_2(g, start_vertex, end_vertex);

  // section: Each process finds local triangle counts using its [start-vertex, end_vertex)
  triangleCountParallel(g, start_vertex, end_vertex, world_rank, edge_count);
  // execution tiem is stored in time_taken and will be sent alongside send_Time for each process!=0

  timer communication_timer;
  double communication_time = 0.0;
  long total_triangles = triangle_count;

  if (world_rank != 0)
  {
    communication_timer.start();
    MPI_Send(&triangle_count, 1, MPI_LONG, 0, 77, MPI_COMM_WORLD);
    communication_time = communication_timer.stop();
  }
  else
  {
    for (int i = 1; i < P; ++i)
    {
      long received_triangles = 0;
      communication_timer.start();
      MPI_Recv(&received_triangles, 1, MPI_LONG, i, 77,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      communication_time += communication_timer.stop();
      total_triangles += received_triangles;
    }
  }

  // Each process reports its own statistics; only triangle counts are sent.
  std::printf("%d, %ld, %ld, %.6f\n", world_rank, edge_count,
              triangle_count, communication_time);
  std::fflush(stdout);
  MPI_Barrier(MPI_COMM_WORLD);
  total_time_recorded = total_timer.stop();
  if (world_rank == 0)
  {
    std::printf("Number of triangles : %ld\n", total_triangles);
    std::printf("Number of unique triangles : %ld\n", total_triangles / 3);
    std::printf("Time taken (in seconds) : %.5f\n", total_time_recorded);
  }

  MPI_Finalize();
  return 0;
}
