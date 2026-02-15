#include "data_structures.cuh"
#include "utils.cuh"

extern __constant__ ProblemParams d_params;

// Forward declarations from other compilation units
__device__ void applyDestroyOperator(
    Solution* sol, RemovedBank* removed,
    const float* travel_times, int travel_pitch,
    XorShift128& rng, int operator_id, int num_to_remove);

__device__ void applyRepairOperator(
    Solution* sol, RemovedBank* removed,
    const float* travel_times, const float* processing_times,
    int travel_pitch, int operator_id);

__device__ void applyRepairOperatorParallel(
    Solution* sol, RemovedBank* removed,
    const float* travel_times, const float* processing_times,
    int travel_pitch, int operator_id,
    int tid, int num_threads, float* shared_mem,
    XorShift128* rng = nullptr);

__device__ float evaluateSingleAgentDevice(
    Solution* sol, const float* travel_times,
    const float* processing_times, int travel_pitch,
    int agent, float* pickup_ready, bool* out_feasible);

__device__ void applyCrossAgentExchange(
    Solution* sol, const float* travel_times,
    const float* processing_times, int travel_pitch,
    int max_iterations);

__device__ void applyPickupRepositioning(
    Solution* sol, const float* travel_times,
    const float* processing_times, int travel_pitch,
    int max_iterations);

__device__ void applyCrossAgentExchangeParallel(
    Solution* sol, const float* travel_times,
    const float* processing_times, int travel_pitch,
    int max_iterations, int tid, int num_threads,
    float* shared_pickup_ready, float* shared_data);

__device__ void applyPickupRepositioningParallel(
    Solution* sol, const float* travel_times,
    const float* processing_times, int travel_pitch,
    int max_iterations, int tid, int num_threads,
    float* shared_data);

// ============================================================================
// OPERATOR WEIGHT UPDATE
// ============================================================================

__device__ void updateOperatorWeights(ALNSState* state) {
    // Update destroy operator weights
    for (int i = 0; i < NUM_DESTROY_OPS; i++) {
        if (state->destroy_attempts[i] > 0) {
            float avg_score = state->destroy_scores[i] / state->destroy_attempts[i];
            state->destroy_weights[i] =
                state->destroy_weights[i] * (1.0f - REACTION_FACTOR) +
                REACTION_FACTOR * avg_score;

            // Ensure minimum weight
            state->destroy_weights[i] = fmaxf(state->destroy_weights[i], 0.1f);
        }

        // Reset accumulators
        state->destroy_scores[i] = 0.0f;
        state->destroy_attempts[i] = 0;
    }

    // Update repair operator weights
    for (int i = 0; i < NUM_REPAIR_OPS; i++) {
        if (state->repair_attempts[i] > 0) {
            float avg_score = state->repair_scores[i] / state->repair_attempts[i];
            state->repair_weights[i] =
                state->repair_weights[i] * (1.0f - REACTION_FACTOR) +
                REACTION_FACTOR * avg_score;

            state->repair_weights[i] = fmaxf(state->repair_weights[i], 0.1f);
        }

        state->repair_scores[i] = 0.0f;
        state->repair_attempts[i] = 0;
    }
}

// ============================================================================
// GLOBAL BEST SOLUTION MANAGEMENT
// ============================================================================

__device__ void tryUpdateGlobalBest(
    SharedBestSolution* global_best,
    const Solution* candidate,
    int gpu_id,
    int block_id,
    uint64_t iteration
) {
    float candidate_makespan = candidate->makespan;

    // Quick check without lock
    if (candidate_makespan >= global_best->makespan) {
        return;
    }

    // Try to acquire lock
    if (atomicCAS(&global_best->lock, 0, 1) == 0) {
        // Double-check after acquiring lock
        if (candidate_makespan < global_best->makespan) {
            // Copy solution
            copySolutionVectorized(&global_best->solution, candidate, 0, 1);
            global_best->makespan = candidate_makespan;
            global_best->source_gpu = gpu_id;
            global_best->source_block = block_id;
            global_best->found_at_iteration = iteration;
        }

        // Release lock
        __threadfence();
        atomicExch(&global_best->lock, 0);
    }
}

__device__ void checkAndImportGlobalBest(
    SharedBestSolution* global_best,
    Solution* local_best,
    float* local_best_makespan
) {
    // Quick check without lock
    if (global_best->makespan >= *local_best_makespan) {
        return;
    }

    // Acquire lock before reading to prevent torn reads from concurrent writes
    if (atomicCAS(&global_best->lock, 0, 1) == 0) {
        if (global_best->makespan < *local_best_makespan) {
            copySolutionVectorized(local_best, &global_best->solution, 0, 1);
            *local_best_makespan = global_best->makespan;
        }
        __threadfence();
        atomicExch(&global_best->lock, 0);
    }
}

// ============================================================================
// QUICK SOLUTION EVALUATION
// ============================================================================

__device__ float quickEvaluate(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    float* pickup_ready,  // Shared memory buffer
    bool* out_feasible
) {
    float makespan = 0.0f;
    bool all_feasible = true;

    for (int agent = 0; agent < d_params.num_agents; agent++) {
        bool agent_feasible;
        float completion = evaluateSingleAgentDevice(
            sol, travel_times, processing_times, travel_pitch,
            agent, pickup_ready, &agent_feasible);

        sol->completion_times[agent] = completion;
        makespan = fmaxf(makespan, completion);
        all_feasible = all_feasible && agent_feasible;
    }

    sol->makespan = makespan;
    sol->feasibility_flags = all_feasible ? FEASIBILITY_OK : FEASIBILITY_INVENTORY_VIOLATION;
    *out_feasible = all_feasible;

    return makespan;
}

// ============================================================================
// ALNS MAIN LOOP KERNEL (PERSISTENT THREADS)
// ============================================================================

__global__ void alnsMainLoopKernel(
    Solution* __restrict__ current_solutions,
    Solution* __restrict__ best_solutions,
    Solution* __restrict__ working_solutions,
    RemovedBank* __restrict__ removed_banks,
    ALNSState* __restrict__ alns_states,
    const float* __restrict__ travel_times,
    const float* __restrict__ processing_times,
    int travel_pitch,
    SharedBestSolution* __restrict__ global_best,
    int iterations_per_launch,
    int gpu_id
) {
    const int block_id = blockIdx.x;
    const int tid = threadIdx.x;

    // Each block handles one independent ALNS instance
    Solution* current = &current_solutions[block_id];
    Solution* best = &best_solutions[block_id];
    Solution* working = &working_solutions[block_id];
    RemovedBank* removed = &removed_banks[block_id];
    ALNSState* state = &alns_states[block_id];

    // Shared memory for various purposes
    extern __shared__ char shared_mem[];
    float* pickup_ready = reinterpret_cast<float*>(shared_mem);
    float* shared_data = pickup_ready + MAX_CUSTOMERS;

    // Thread 0 manages ALNS logic; others help with parallel evaluation
    __shared__ int destroy_op;
    __shared__ int repair_op;
    __shared__ int num_to_remove;
    __shared__ float current_makespan;
    __shared__ float new_makespan;
    __shared__ int accept;
    __shared__ bool feasible;
    __shared__ float shared_completion[MAX_AGENTS];
    __shared__ bool shared_agent_feasible[MAX_AGENTS];
    __shared__ int do_pickup_repo;
    __shared__ int do_cross_agent;

    // Initialize RNG per block (seeded by block_id and gpu_id)
    XorShift128 rng;
    rng.init(12345ULL + gpu_id * 1000 + block_id * 100, tid);

    if (tid == 0) {
        current_makespan = current->makespan;
    }
    __syncthreads();

    // Main ALNS iteration loop
    for (int iter = 0; iter < iterations_per_launch; iter++) {
        // ================================================================
        // STEP 1: Select operators (thread 0)
        // ================================================================
        if (tid == 0) {
            destroy_op = rouletteWheelSelect(state->destroy_weights, NUM_DESTROY_OPS, rng);
            repair_op = rouletteWheelSelect(state->repair_weights, NUM_REPAIR_OPS, rng);

            // Determine removal size - scale with problem size but keep manageable for cross-agent repair
            int max_remove = min(d_params.num_customers / 2,
                                static_cast<int>(MAX_REMOVAL_FRACTION * d_params.num_customers));
            max_remove = max(max_remove, MIN_REMOVAL);  // Ensure at least MIN_REMOVAL
            int min_remove = max(MIN_REMOVAL, max_remove / 2);  // Min is half of max
            num_to_remove = rng.nextIntRange(min_remove, max_remove);
        }
        __syncthreads();

        // ================================================================
        // STEP 2: Copy current solution to working solution
        // ================================================================
        copySolutionVectorized(working, current, tid, blockDim.x);
        __syncthreads();

        // ================================================================
        // STEP 3: Destroy (thread 0 - sequential nature of destroy)
        // ================================================================
        if (tid == 0) {
            applyDestroyOperator(working, removed, travel_times, travel_pitch,
                                 rng, destroy_op, num_to_remove);
        }
        __syncthreads();

        // ================================================================
        // STEP 4: Repair (ALL THREADS - parallel insertion evaluation)
        // ================================================================
        // Use shared_data area for parallel repair (after pickup_ready buffer)
        float* repair_shared = shared_data;
        applyRepairOperatorParallel(working, removed, travel_times, processing_times,
                                    travel_pitch, repair_op, tid, blockDim.x, repair_shared, &rng);
        // Note: applyRepairOperatorParallel includes __syncthreads() internally

        // ================================================================
        // STEP 5: Evaluate new solution (parallel across agents)
        // Two-phase for cross-agent pickups: phase 1 writes pickup_ready
        // from DROPs, phase 2 reads correct pickup_ready for PICKs
        // ================================================================
        if (tid < d_params.num_agents) {
            bool agent_feas;
            evaluateSingleAgentDevice(
                working, travel_times, processing_times, travel_pitch,
                tid, pickup_ready, &agent_feas);
        }
        __syncthreads();  // All DROPs have written correct pickup_ready

        if (tid < d_params.num_agents) {
            bool agent_feas;
            float completion = evaluateSingleAgentDevice(
                working, travel_times, processing_times, travel_pitch,
                tid, pickup_ready, &agent_feas);
            working->completion_times[tid] = completion;
            shared_completion[tid] = completion;
            shared_agent_feasible[tid] = agent_feas;
        }
        __syncthreads();

        if (tid == 0) {
            float ms = 0.0f;
            bool all_f = true;
            for (int a = 0; a < d_params.num_agents; a++) {
                ms = fmaxf(ms, shared_completion[a]);
                all_f = all_f && shared_agent_feasible[a];
            }

            // Completeness check: repair must have inserted all removed customers
            if (all_f && removed->count > 0) {
                all_f = false;
            }

            working->makespan = ms;
            working->feasibility_flags = all_f ? FEASIBILITY_OK : FEASIBILITY_INVENTORY_VIOLATION;
            new_makespan = ms;
            feasible = all_f;
        }
        __syncthreads();

        // ================================================================
        // STEP 6: Acceptance decision (Simulated Annealing)
        // ================================================================
        if (tid == 0) {
            accept = 0;
            float delta = new_makespan - current_makespan;

            if (feasible) {
                if (delta < 0) {
                    // Improvement - always accept
                    accept = 1;
                    state->destroy_scores[destroy_op] += SCORE_IMPROVED;
                    state->repair_scores[repair_op] += SCORE_IMPROVED;

                    // Check if new global best
                    if (new_makespan < best->makespan) {
                        state->destroy_scores[destroy_op] += (SCORE_GLOBAL_BEST - SCORE_IMPROVED);
                        state->repair_scores[repair_op] += (SCORE_GLOBAL_BEST - SCORE_IMPROVED);
                        state->improvements++;
                        state->last_improvement_iter = state->iteration;
                    }
                } else {
                    // Worse solution - accept with probability
                    float prob = expf(-delta / state->temperature);
                    if (rng.nextFloat() < prob) {
                        accept = 1;
                        state->destroy_scores[destroy_op] += SCORE_ACCEPTED;
                        state->repair_scores[repair_op] += SCORE_ACCEPTED;
                    }
                }
            }

            state->destroy_attempts[destroy_op]++;
            state->repair_attempts[repair_op]++;

            if (accept) {
                state->acceptances++;
            }

        }
        __syncthreads();

        // ================================================================
        // STEP 7: Update solutions based on acceptance
        // ================================================================
        if (accept) {
            copySolutionVectorized(current, working, tid, blockDim.x);

            if (tid == 0) {
                current_makespan = new_makespan;

                // Update best if improved
                if (new_makespan < best->makespan) {
                    copySolutionVectorized(best, working, 0, 1);
                    best->makespan = new_makespan;
                    state->best_makespan = new_makespan;

                    // Try to update global best
                    tryUpdateGlobalBest(global_best, working, gpu_id, block_id, state->iteration);
                }
            }
        }
        __syncthreads();

        // ================================================================
        // STEP 8: Cool temperature and periodic updates (thread 0)
        // ================================================================
        if (tid == 0) {
            state->temperature *= COOLING_RATE;
            state->iteration++;
            state->current_makespan = current_makespan;

            // Reheating: escape local optima when stuck
            uint64_t iters_since_improvement = state->iteration - state->last_improvement_iter;
            if (iters_since_improvement > STAGNATION_THRESHOLD && state->temperature < state->initial_temperature * 0.01f) {
                state->temperature = state->initial_temperature * REHEAT_FACTOR;
            }

            // Periodic weight update
            if (state->iteration % WEIGHT_UPDATE_INTERVAL == 0) {
                updateOperatorWeights(state);
            }

            // Periodic global best check
            if (state->iteration % BEST_CHECK_INTERVAL == 0) {
                checkAndImportGlobalBest(global_best, best, &state->best_makespan);
            }

            // Set flags for parallel local search
            do_pickup_repo = (state->iteration % 200 == 0 && state->iteration > 0) ? 1 : 0;
            do_cross_agent = (state->iteration % 500 == 0 && state->iteration > 0) ? 1 : 0;
        }
        __syncthreads();

        // ================================================================
        // STEP 9: Parallel local search (all threads participate)
        // ================================================================
        if (do_pickup_repo) {
            applyPickupRepositioningParallel(current, travel_times, processing_times,
                                              travel_pitch, 3, tid, blockDim.x, shared_data);
            if (tid == 0) {
                current_makespan = current->makespan;
                if (current_makespan < best->makespan) {
                    copySolutionVectorized(best, current, 0, 1);
                    best->makespan = current_makespan;
                    state->best_makespan = current_makespan;
                    tryUpdateGlobalBest(global_best, current, gpu_id, block_id, state->iteration);
                }
            }
            __syncthreads();
        }

        if (do_cross_agent) {
            applyCrossAgentExchangeParallel(current, travel_times, processing_times,
                                             travel_pitch, 3, tid, blockDim.x,
                                             pickup_ready, shared_data);
            if (tid == 0) {
                current_makespan = current->makespan;
                if (current_makespan < best->makespan) {
                    copySolutionVectorized(best, current, 0, 1);
                    best->makespan = current_makespan;
                    state->best_makespan = current_makespan;
                    tryUpdateGlobalBest(global_best, current, gpu_id, block_id, state->iteration);
                }
            }
            __syncthreads();
        }

    }
}

// ============================================================================
// INITIALIZATION KERNEL
// ============================================================================

__global__ void initALNSStateKernel(
    ALNSState* __restrict__ states,
    Solution* __restrict__ current_solutions,
    Solution* __restrict__ best_solutions,
    float initial_temperature,
    int num_instances
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_instances) return;

    ALNSState* state = &states[idx];

    // Initialize operator weights uniformly
    for (int i = 0; i < NUM_DESTROY_OPS; i++) {
        state->destroy_weights[i] = 1.0f;
        state->destroy_scores[i] = 0.0f;
        state->destroy_attempts[i] = 0;
    }

    for (int i = 0; i < NUM_REPAIR_OPS; i++) {
        state->repair_weights[i] = 1.0f;
        state->repair_scores[i] = 0.0f;
        state->repair_attempts[i] = 0;
    }

    // Initialize simulated annealing
    state->temperature = initial_temperature;
    state->initial_temperature = initial_temperature;

    // Initialize counters
    state->iteration = 0;
    state->improvements = 0;
    state->acceptances = 0;
    state->last_improvement_iter = 0;

    // Copy initial solution makespan
    state->best_makespan = best_solutions[idx].makespan;
    state->current_makespan = current_solutions[idx].makespan;
}

// ============================================================================
// HOST INTERFACE
// ============================================================================

extern "C" {

void launchALNSMainLoop(
    Solution* d_current,
    Solution* d_best,
    Solution* d_working,
    RemovedBank* d_removed,
    ALNSState* d_states,
    const float* d_travel_times,
    const float* d_processing_times,
    int travel_pitch,
    SharedBestSolution* d_global_best,
    int iterations_per_launch,
    int num_blocks,
    int gpu_id,
    cudaStream_t stream
) {
    int shared_mem_size =
        MAX_CUSTOMERS * sizeof(float) +           // pickup_ready
        BLOCK_SIZE * sizeof(float) +              // costs for parallel repair
        4 * BLOCK_SIZE * sizeof(int);             // drop_agents, drop_pos, pick_pos, customer_idx

    alnsMainLoopKernel<<<num_blocks, BLOCK_SIZE, shared_mem_size, stream>>>(
        d_current, d_best, d_working, d_removed, d_states,
        d_travel_times, d_processing_times, travel_pitch,
        d_global_best, iterations_per_launch, gpu_id
    );
}

void launchInitALNSState(
    ALNSState* d_states,
    Solution* d_current,
    Solution* d_best,
    float initial_temperature,
    int num_instances,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_instances + threads - 1) / threads;

    initALNSStateKernel<<<blocks, threads, 0, stream>>>(
        d_states, d_current, d_best, initial_temperature, num_instances
    );
}

}  // extern "C"
