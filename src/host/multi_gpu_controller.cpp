#include "vrp_rpd.h"
#include "../cuda/data_structures.cuh"
#include <cuda_runtime.h>
#include <chrono>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cstring>

namespace vrp_rpd {

// External CUDA kernel launchers
extern "C" {
    void copyProblemParamsToDevice(const ProblemParams& params);
    void launchEvaluateSolution(Solution* d_solutions, const float* d_travel_times,
                                const float* d_processing_times, int travel_pitch,
                                int num_solutions, cudaStream_t stream);
    void launchALNSMainLoop(Solution* d_current, Solution* d_best, Solution* d_working,
                            RemovedBank* d_removed, ALNSState* d_states,
                            const float* d_travel_times, const float* d_processing_times,
                            int travel_pitch, SharedBestSolution* d_global_best,
                            int iterations_per_launch, int num_blocks, int gpu_id,
                            cudaStream_t stream);
    void launchInitALNSState(ALNSState* d_states, Solution* d_current, Solution* d_best,
                             float initial_temperature, int num_instances, cudaStream_t stream);
}

// ============================================================================
// ALNS SOLVER IMPLEMENTATION
// ============================================================================

struct ALNSSolver::Impl {
    ALNSConfig config;
    Statistics stats;

    // Multi-GPU data
    int num_gpus;
    std::vector<cudaStream_t> streams;

    // Per-GPU device memory
    struct GPUData {
        Solution* d_current;
        Solution* d_best;
        Solution* d_working;
        RemovedBank* d_removed;
        ALNSState* d_states;
        float* d_travel_times;
        float* d_processing_times;
    };
    std::vector<GPUData> gpu_data;

    // Shared across GPUs (managed memory)
    SharedBestSolution* d_global_best;

    // Problem data
    int travel_pitch;

    Impl(const ALNSConfig& cfg) : config(cfg), d_global_best(nullptr) {}

    ~Impl() {
        cleanup();
    }

    void cleanup() {
        for (int gpu = 0; gpu < num_gpus; gpu++) {
            cudaSetDevice(gpu);
            if (gpu < gpu_data.size()) {
                cudaFree(gpu_data[gpu].d_current);
                cudaFree(gpu_data[gpu].d_best);
                cudaFree(gpu_data[gpu].d_working);
                cudaFree(gpu_data[gpu].d_removed);
                cudaFree(gpu_data[gpu].d_states);
                cudaFree(gpu_data[gpu].d_travel_times);
                cudaFree(gpu_data[gpu].d_processing_times);
            }
            if (gpu < streams.size()) {
                cudaStreamDestroy(streams[gpu]);
            }
        }

        if (d_global_best) {
            cudaFree(d_global_best);
            d_global_best = nullptr;
        }

        gpu_data.clear();
        streams.clear();
    }

    void initialize(const Problem& problem, const SolutionCPU& initial) {
        // Determine number of GPUs
        if (config.num_gpus < 0) {
            cudaGetDeviceCount(&num_gpus);
        } else {
            num_gpus = config.num_gpus;
        }

        if (num_gpus == 0) {
            throw std::runtime_error("No CUDA-capable devices found");
        }

        std::cout << "Initializing ALNS with " << num_gpus << " GPU(s)" << std::endl;

        // Set up problem parameters
        ProblemParams params;
        params.num_customers = problem.num_customers;
        params.num_agents = problem.num_agents;
        params.resources_per_agent = problem.resources_per_agent;
        params.num_locations = problem.num_customers + 1;
        params.max_travel_time = *std::max_element(problem.travel_times.begin(),
                                                   problem.travel_times.end());

        // Calculate pitch for travel time matrix
        travel_pitch = params.num_locations;

        // Allocate managed memory for global best
        CUDA_CHECK(cudaMallocManaged(&d_global_best, sizeof(SharedBestSolution)));
        d_global_best->makespan = initial.makespan;
        d_global_best->source_gpu = -1;
        d_global_best->source_block = -1;
        d_global_best->found_at_iteration = 0;
        d_global_best->lock = 0;

        // Convert initial solution to GPU format
        Solution h_initial;
        std::memset(&h_initial, 0, sizeof(Solution));
        convertToGPUSolution(initial, problem, h_initial);
        std::memcpy(&d_global_best->solution, &h_initial, sizeof(Solution));

        gpu_data.resize(num_gpus);
        streams.resize(num_gpus);

        // Initialize each GPU
        for (int gpu = 0; gpu < num_gpus; gpu++) {
            cudaSetDevice(gpu);
            CUDA_CHECK(cudaStreamCreate(&streams[gpu]));

            // Copy problem parameters to constant memory
            copyProblemParamsToDevice(params);

            GPUData& data = gpu_data[gpu];
            int num_blocks = config.solutions_per_gpu;

            // Allocate solution arrays
            CUDA_CHECK(cudaMalloc(&data.d_current, num_blocks * sizeof(Solution)));
            CUDA_CHECK(cudaMalloc(&data.d_best, num_blocks * sizeof(Solution)));
            CUDA_CHECK(cudaMalloc(&data.d_working, num_blocks * sizeof(Solution)));
            CUDA_CHECK(cudaMalloc(&data.d_removed, num_blocks * sizeof(RemovedBank)));
            CUDA_CHECK(cudaMalloc(&data.d_states, num_blocks * sizeof(ALNSState)));

            // Allocate and copy problem data
            size_t matrix_size = params.num_locations * params.num_locations * sizeof(float);
            CUDA_CHECK(cudaMalloc(&data.d_travel_times, matrix_size));
            CUDA_CHECK(cudaMemcpy(data.d_travel_times, problem.travel_times.data(),
                                  matrix_size, cudaMemcpyHostToDevice));

            size_t proc_size = params.num_customers * sizeof(float);
            CUDA_CHECK(cudaMalloc(&data.d_processing_times, proc_size));
            CUDA_CHECK(cudaMemcpy(data.d_processing_times, problem.processing_times.data(),
                                  proc_size, cudaMemcpyHostToDevice));

            // Initialize solutions (copy initial to all blocks, with variations)
            std::vector<Solution> h_solutions(num_blocks);
            for (int b = 0; b < num_blocks; b++) {
                // Use initial solution for first, construct variations for others
                if (b == 0 || true) {  // For now, use same initial
                    h_solutions[b] = h_initial;
                }
            }

            CUDA_CHECK(cudaMemcpy(data.d_current, h_solutions.data(),
                                  num_blocks * sizeof(Solution), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(data.d_best, h_solutions.data(),
                                  num_blocks * sizeof(Solution), cudaMemcpyHostToDevice));

            // Compute initial temperature based on initial solution quality
            float initial_temp = config.initial_temp_factor * initial.makespan;

            // Initialize ALNS states
            launchInitALNSState(data.d_states, data.d_current, data.d_best,
                               initial_temp, num_blocks, streams[gpu]);
        }

        // Synchronize all GPUs
        for (int gpu = 0; gpu < num_gpus; gpu++) {
            cudaSetDevice(gpu);
            CUDA_CHECK(cudaStreamSynchronize(streams[gpu]));
        }

        stats.initial_makespan = initial.makespan;

        // GPU initial evaluation verified to match CPU (debug check removed)
    }

    void convertToGPUSolution(const SolutionCPU& cpu_sol, const Problem& problem,
                              Solution& gpu_sol) {
        std::memset(&gpu_sol, 0, sizeof(Solution));

        // Initialize customer arrays
        for (int c = 0; c < problem.num_customers; c++) {
            gpu_sol.dropoff_agent[c] = -1;
            gpu_sol.pickup_agent[c] = -1;
            gpu_sol.dropoff_position[c] = -1;
            gpu_sol.pickup_position[c] = -1;
        }

        // Convert routes
        for (const auto& route : cpu_sol.routes) {
            int agent = route.agent_id;
            int pos = 0;

            for (const auto& op : route.operations) {
                OperationID op_id = makeOperationID(op.customer, op.type, agent);
                gpu_sol.route_ops[agent][pos] = op_id;

                if (op.type == 0) {  // DROP_OFF
                    gpu_sol.dropoff_agent[op.customer] = agent;
                    gpu_sol.dropoff_position[op.customer] = pos;
                    gpu_sol.dropoff_time[op.customer] = op.scheduled_time;
                    gpu_sol.pickup_ready_time[op.customer] =
                        op.scheduled_time + problem.processing_times[op.customer];
                } else {  // PICK_UP
                    gpu_sol.pickup_agent[op.customer] = agent;
                    gpu_sol.pickup_position[op.customer] = pos;
                    gpu_sol.pickup_actual_time[op.customer] = op.scheduled_time;
                }

                pos++;
            }

            gpu_sol.route_lengths[agent] = pos;
            gpu_sol.completion_times[agent] = route.completion_time;
        }

        gpu_sol.makespan = cpu_sol.makespan;
        gpu_sol.total_travel_time = cpu_sol.total_travel_time;
        gpu_sol.feasibility_flags = cpu_sol.is_feasible ? FEASIBILITY_OK : 1;
    }

    SolutionCPU convertFromGPUSolution(const Solution& gpu_sol, const Problem& problem) {
        SolutionCPU cpu_sol;
        cpu_sol.routes.resize(problem.num_agents);
        cpu_sol.makespan = gpu_sol.makespan;
        cpu_sol.total_travel_time = gpu_sol.total_travel_time;
        cpu_sol.is_feasible = (gpu_sol.feasibility_flags == FEASIBILITY_OK);

        for (int agent = 0; agent < problem.num_agents; agent++) {
            cpu_sol.routes[agent].agent_id = agent;
            cpu_sol.routes[agent].completion_time = gpu_sol.completion_times[agent];

            int route_len = gpu_sol.route_lengths[agent];
            for (int i = 0; i < route_len; i++) {
                OperationID op_id = gpu_sol.route_ops[agent][i];
                Operation op;
                op.customer = getCustomer(op_id);
                op.type = getOpType(op_id);

                if (op.type == 0) {
                    op.scheduled_time = gpu_sol.dropoff_time[op.customer];
                } else {
                    op.scheduled_time = gpu_sol.pickup_actual_time[op.customer];
                }

                cpu_sol.routes[agent].operations.push_back(op);
            }
        }

        return cpu_sol;
    }

    SolutionCPU run(const Problem& problem) {
        auto start_time = std::chrono::high_resolution_clock::now();

        int64_t total_iterations = 0;
        int iterations_per_launch = LaunchConfig::ITERATIONS_PER_LAUNCH;
        int num_blocks = config.solutions_per_gpu;

        float best_makespan = stats.initial_makespan;
        std::vector<float> convergence;

        // Main optimization loop
        bool should_stop = false;

        while (!should_stop) {
            // Launch ALNS on all GPUs
            for (int gpu = 0; gpu < num_gpus; gpu++) {
                cudaSetDevice(gpu);
                launchALNSMainLoop(
                    gpu_data[gpu].d_current,
                    gpu_data[gpu].d_best,
                    gpu_data[gpu].d_working,
                    gpu_data[gpu].d_removed,
                    gpu_data[gpu].d_states,
                    gpu_data[gpu].d_travel_times,
                    gpu_data[gpu].d_processing_times,
                    travel_pitch,
                    d_global_best,
                    iterations_per_launch,
                    num_blocks,
                    gpu,
                    streams[gpu]
                );
            }

            // Synchronize all GPUs
            for (int gpu = 0; gpu < num_gpus; gpu++) {
                cudaSetDevice(gpu);
                CUDA_CHECK(cudaStreamSynchronize(streams[gpu]));
            }

            total_iterations += iterations_per_launch * num_blocks * num_gpus;

            // Check global best
            if (d_global_best->makespan < best_makespan) {
                best_makespan = d_global_best->makespan;
                convergence.push_back(best_makespan);

                if (config.verbose) {
                    auto now = std::chrono::high_resolution_clock::now();
                    double elapsed = std::chrono::duration<double>(now - start_time).count();
                    std::cout << "[" << elapsed << "s] Iteration " << total_iterations
                              << ": New best makespan = " << best_makespan << std::endl;
                }
            }

            // Check termination criteria
            auto now = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(now - start_time).count();

            if (config.max_iterations > 0 && total_iterations >= config.max_iterations) {
                if (config.verbose) std::cout << "Stopping: max iterations reached" << std::endl;
                should_stop = true;
            }

            if (config.max_time_seconds > 0 && elapsed >= config.max_time_seconds) {
                if (config.verbose) std::cout << "Stopping: time limit reached" << std::endl;
                should_stop = true;
            }

            if (config.target_makespan > 0 && best_makespan <= config.target_makespan) {
                if (config.verbose) std::cout << "Stopping: target makespan achieved" << std::endl;
                should_stop = true;
            }
        }

        // Finalize statistics
        auto end_time = std::chrono::high_resolution_clock::now();
        stats.elapsed_seconds = std::chrono::duration<double>(end_time - start_time).count();
        stats.total_iterations = total_iterations;
        stats.final_makespan = best_makespan;
        stats.convergence_history = convergence;

        // Get best solution
        SolutionCPU result = convertFromGPUSolution(d_global_best->solution, problem);

        if (config.verbose) {
            std::cout << "\nALNS completed:" << std::endl;
            std::cout << "  Total iterations: " << stats.total_iterations << std::endl;
            std::cout << "  Elapsed time: " << stats.elapsed_seconds << "s" << std::endl;
            std::cout << "  Initial makespan: " << stats.initial_makespan << std::endl;
            std::cout << "  Final makespan: " << stats.final_makespan << std::endl;
            std::cout << "  Improvement: "
                      << (1.0 - stats.final_makespan / stats.initial_makespan) * 100
                      << "%" << std::endl;
        }

        return result;
    }
};

// ============================================================================
// PUBLIC INTERFACE
// ============================================================================

ALNSSolver::ALNSSolver(const ALNSConfig& config)
    : impl_(std::make_unique<Impl>(config)) {}

ALNSSolver::~ALNSSolver() = default;

SolutionCPU ALNSSolver::solve(const Problem& problem) {
    // Construct initial solution
    SolutionCPU initial = constructNearestNeighbor(problem);

    // Initialize GPU data
    impl_->initialize(problem, initial);

    // Run optimization
    return impl_->run(problem);
}

ALNSSolver::Statistics ALNSSolver::getStatistics() const {
    return impl_->stats;
}

}  // namespace vrp_rpd
