# ALNS-VRP-RPD

GPU-accelerated Adaptive Large Neighborhood Search (ALNS) for the Vehicle Routing Problem with Resource Pick-up and Delivery (VRP-RPD).

## Features

- **Multi-GPU Support**: Runs on multiple NVIDIA GPUs in parallel
- **High Performance**: ~28,000 iterations/second on 4x NVIDIA L40S GPUs
- **ALNS Metaheuristic**: Adaptive operator selection with simulated annealing
- **Makespan Optimization**: Minimizes the maximum completion time across all agents

## Problem Description

VRP-RPD involves:
- Multiple agents (vehicles) starting from a depot
- Customers requiring drop-off of resources and later pick-up after processing
- Each agent has limited resource capacity
- Goal: Minimize makespan (time when last agent finishes)

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8
```

### Requirements
- CUDA Toolkit 11.0+
- CMake 3.18+
- C++17 compiler

## Usage

```bash
./alns_vrp_rpd [options] <distance_matrix.csv> <processing_times.csv>

Options:
  -a, --agents <n>        Number of agents (default: 5)
  -k, --resources <n>     Resources per agent (default: 2)
  -i, --iterations <n>    Max iterations (default: 25000)
  -t, --time <seconds>    Max time in seconds (default: 300)
  -g, --gpus <n>          Number of GPUs to use (-1 = auto)
  -o, --output <file>     Save solution to JSON file
```

### Example

```bash
./alns_vrp_rpd -a 6 -k 4 -i 100000 -g 4 \
    berlin52_matrix.csv job_times.csv \
    -o solution.json
```

## Algorithm

ALNS iteratively improves solutions through:

1. **Destroy**: Remove customers using operators (Random, Worst, Shaw, Cluster, Route)
2. **Repair**: Reinsert customers using greedy/regret heuristics
3. **Accept/Reject**: Simulated annealing acceptance criterion
4. **Adapt**: Update operator weights based on performance

## Results

On Berlin52 benchmark (51 customers, 6 agents, 4 resources/agent):
- Initial makespan: 6794
- Final makespan: 4607
- **Improvement: 32.2%**
- Time: 4.55 seconds (128K iterations)

## Project Structure

```
├── src/
│   ├── cuda/
│   │   ├── alns_main.cu          # Main ALNS kernel
│   │   ├── destroy_operators.cu  # Destroy operators
│   │   ├── repair_operators.cu   # Repair operators
│   │   ├── data_structures.cuh   # GPU data structures
│   │   └── utils.cuh             # Utility functions
│   ├── host/
│   │   ├── multi_gpu_controller.cpp
│   │   ├── initial_solution.cpp
│   │   └── problem_loader.cpp
│   └── main.cpp
├── include/
│   └── vrp_rpd.h
├── berlin52/                     # Benchmark data
└── CMakeLists.txt
```

## License

MIT License
