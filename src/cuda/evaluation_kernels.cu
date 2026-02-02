#include "data_structures.cuh"
#include "utils.cuh"

// ============================================================================
// CONSTANT MEMORY
// ============================================================================

__constant__ ProblemParams d_params;

// ============================================================================
// EVALUATE SINGLE ROUTE (device function)
// ============================================================================

// Evaluate a single agent's route and return completion time
// Called by a single warp (32 threads) for one agent
__device__ float evaluateRouteWarp(
    const Solution* __restrict__ sol,
    const float* __restrict__ travel_times,
    const float* __restrict__ processing_times,
    int travel_pitch,
    int agent,
    float* __restrict__ shared_pickup_ready,  // Shared across all agents
    bool* __restrict__ out_feasible
) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int route_len = sol->route_lengths[agent];

    if (route_len == 0) {
        return 0.0f;
    }

    // Sequential timing propagation (route operations are sequential)
    // We parallelize constraint checking within each segment

    float current_time = 0.0f;
    int current_location = 0;  // Depot
    int inventory = d_params.resources_per_agent;
    bool feasible = true;

    // Process route in chunks of WARP_SIZE
    for (int base = 0; base < route_len; base += WARP_SIZE) {
        int idx = base + lane;
        bool valid = (idx < route_len);

        // Load operation data
        OperationID op_id = valid ? sol->route_ops[agent][idx] : 0;
        int customer = getCustomer(op_id);
        int op_type = getOpType(op_id);

        // For sequential timing, lane 0 processes sequentially through chunk
        if (lane == 0) {
            for (int i = base; i < min(base + WARP_SIZE, route_len); i++) {
                OperationID op = sol->route_ops[agent][i];
                int c = getCustomer(op);
                int type = getOpType(op);

                // Travel to customer location
                float travel = travel_times[current_location * travel_pitch + (c + 1)];
                current_time += travel;

                if (type == OP_DROP_OFF) {
                    // Check inventory constraint
                    if (inventory <= 0) {
                        feasible = false;
                    }
                    inventory--;

                    // Record drop-off time and pickup ready time
                    float ready = current_time + processing_times[c];
                    shared_pickup_ready[c] = ready;

                } else {  // PICK_UP
                    // Check inventory constraint
                    if (inventory >= d_params.resources_per_agent) {
                        feasible = false;
                    }

                    // Wait for processing to complete
                    float ready_time = shared_pickup_ready[c];
                    if (current_time < ready_time) {
                        current_time = ready_time;
                    }

                    inventory++;
                }

                current_location = c + 1;
            }
        }

        __syncwarp();
    }

    // Return to depot
    float return_travel = travel_times[current_location * travel_pitch + 0];

    // Broadcast result from lane 0
    current_time = __shfl_sync(0xFFFFFFFF, current_time, 0);
    feasible = __shfl_sync(0xFFFFFFFF, feasible ? 1 : 0, 0);

    *out_feasible = feasible;
    return current_time + return_travel;
}

// ============================================================================
// EVALUATE SOLUTION KERNEL
// ============================================================================

// One block evaluates one solution
// Each warp handles one agent (up to 8 warps = 8 agents with 256 threads)
__global__ void evaluateSolutionKernel(
    Solution* __restrict__ solutions,
    const float* __restrict__ travel_times,
    const float* __restrict__ processing_times,
    int travel_pitch,
    int num_solutions
) {
    const int sol_idx = blockIdx.x;
    if (sol_idx >= num_solutions) return;

    Solution* sol = &solutions[sol_idx];

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int num_warps = blockDim.x / WARP_SIZE;

    // Shared memory for pickup ready times (needed for cross-agent precedence)
    extern __shared__ char shared_mem[];
    float* pickup_ready = reinterpret_cast<float*>(shared_mem);
    float* agent_completion = pickup_ready + d_params.num_customers;
    bool* agent_feasible = reinterpret_cast<bool*>(agent_completion + MAX_AGENTS);

    // Initialize shared memory
    for (int i = tid; i < d_params.num_customers; i += blockDim.x) {
        pickup_ready[i] = 0.0f;
    }
    if (tid < MAX_AGENTS) {
        agent_completion[tid] = 0.0f;
        agent_feasible[tid] = true;
    }
    __syncthreads();

    // Each warp evaluates one agent
    for (int agent = warp_id; agent < d_params.num_agents; agent += num_warps) {
        bool feasible = true;
        float completion = evaluateRouteWarp(
            sol, travel_times, processing_times, travel_pitch,
            agent, pickup_ready, &feasible
        );

        if (lane == 0) {
            agent_completion[agent] = completion;
            agent_feasible[agent] = feasible;
        }
    }
    __syncthreads();

    // Compute makespan (max completion time) using first warp
    if (warp_id == 0) {
        float my_completion = (lane < d_params.num_agents) ?
                              agent_completion[lane] : 0.0f;
        bool my_feasible = (lane < d_params.num_agents) ?
                           agent_feasible[lane] : true;

        // Warp reduction for max
        float max_completion = my_completion;
        bool all_feasible = my_feasible;

        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            float other_comp = __shfl_down_sync(0xFFFFFFFF, max_completion, offset);
            bool other_feas = __shfl_down_sync(0xFFFFFFFF, all_feasible ? 1 : 0, offset);

            max_completion = fmaxf(max_completion, other_comp);
            all_feasible = all_feasible && other_feas;
        }

        if (lane == 0) {
            sol->makespan = max_completion;
            sol->feasibility_flags = all_feasible ? FEASIBILITY_OK :
                                     FEASIBILITY_INVENTORY_VIOLATION;

            // Store individual completion times
            for (int a = 0; a < d_params.num_agents; a++) {
                sol->completion_times[a] = agent_completion[a];
            }
        }
    }
}

// ============================================================================
// FAST MAKESPAN UPDATE (incremental after single insertion/removal)
// ============================================================================

// Re-evaluate timing for a single agent after modification
__device__ float evaluateSingleAgentDevice(
    Solution* __restrict__ sol,
    const float* __restrict__ travel_times,
    const float* __restrict__ processing_times,
    int travel_pitch,
    int agent,
    float* __restrict__ pickup_ready,  // Pre-computed from other agents
    bool* __restrict__ out_feasible
) {
    const int route_len = sol->route_lengths[agent];

    if (route_len == 0) {
        *out_feasible = true;
        return 0.0f;
    }

    float current_time = 0.0f;
    int current_location = 0;
    int inventory = d_params.resources_per_agent;
    bool feasible = true;

    for (int i = 0; i < route_len; i++) {
        OperationID op = sol->route_ops[agent][i];
        int c = getCustomer(op);
        int type = getOpType(op);

        float travel = travel_times[current_location * travel_pitch + (c + 1)];
        current_time += travel;

        if (type == OP_DROP_OFF) {
            if (inventory <= 0) feasible = false;
            inventory--;
            pickup_ready[c] = current_time + processing_times[c];
        } else {
            if (inventory >= d_params.resources_per_agent) feasible = false;
            float ready = pickup_ready[c];
            current_time = fmaxf(current_time, ready);
            inventory++;
        }

        current_location = c + 1;
    }

    float return_travel = travel_times[current_location * travel_pitch + 0];
    *out_feasible = feasible;
    return current_time + return_travel;
}

// ============================================================================
// COMPUTE INSERTION COST
// ============================================================================

// Compute the cost delta of inserting drop-off at pos_d and pick-up at pos_p
// Returns FLT_MAX if infeasible
__device__ float computeInsertionCost(
    const Solution* __restrict__ sol,
    const float* __restrict__ travel_times,
    const float* __restrict__ processing_times,
    int travel_pitch,
    int agent,
    int customer,
    int drop_pos,  // Insert drop-off before this position
    int pick_pos,  // Insert pick-up before this position (after drop insertion)
    bool cross_agent_pickup,  // If true, check precedence from global state
    float pickup_ready_time   // Used when cross_agent_pickup is true
) {
    const int route_len = sol->route_lengths[agent];

    // Quick feasibility check: positions must be valid
    if (drop_pos < 0 || drop_pos > route_len) return FLT_MAX;
    if (pick_pos < drop_pos || pick_pos > route_len + 1) return FLT_MAX;

    // Simulate the route with insertion
    float original_time = 0.0f;
    float new_time = 0.0f;
    int inventory = d_params.resources_per_agent;
    int location = 0;
    float drop_time = 0.0f;

    int new_pos = 0;
    for (int old_pos = 0; old_pos <= route_len; old_pos++) {
        // Insert drop-off
        if (new_pos == drop_pos) {
            float travel = travel_times[location * travel_pitch + (customer + 1)];
            new_time += travel;

            if (inventory <= 0) return FLT_MAX;  // Infeasible
            inventory--;
            drop_time = new_time;
            location = customer + 1;
            new_pos++;
        }

        // Insert pick-up
        if (new_pos == pick_pos + 1) {  // +1 because drop-off was inserted
            float travel = travel_times[location * travel_pitch + (customer + 1)];
            new_time += travel;

            float ready = cross_agent_pickup ? pickup_ready_time :
                          (drop_time + processing_times[customer]);
            new_time = fmaxf(new_time, ready);

            if (inventory >= d_params.resources_per_agent) return FLT_MAX;
            inventory++;
            location = customer + 1;
            new_pos++;
        }

        // Process original operation
        if (old_pos < route_len) {
            OperationID op = sol->route_ops[agent][old_pos];
            int c = getCustomer(op);
            int type = getOpType(op);

            float travel = travel_times[location * travel_pitch + (c + 1)];
            new_time += travel;
            original_time += travel;

            if (type == OP_DROP_OFF) {
                if (inventory <= 0) return FLT_MAX;
                inventory--;
            } else {
                if (inventory >= d_params.resources_per_agent) return FLT_MAX;
                inventory++;
            }

            location = c + 1;
            new_pos++;
        }
    }

    // Return to depot
    float return_travel = travel_times[location * travel_pitch + 0];
    new_time += return_travel;

    return new_time - sol->completion_times[agent];
}

// ============================================================================
// HOST INTERFACE
// ============================================================================

extern "C" {

void copyProblemParamsToDevice(const ProblemParams& params) {
    CUDA_CHECK(cudaMemcpyToSymbol(d_params, &params, sizeof(ProblemParams)));
}

void launchEvaluateSolution(
    Solution* d_solutions,
    const float* d_travel_times,
    const float* d_processing_times,
    int travel_pitch,
    int num_solutions,
    cudaStream_t stream
) {
    int shared_mem_size = MAX_CUSTOMERS * sizeof(float) +  // pickup_ready
                          MAX_AGENTS * sizeof(float) +      // agent_completion
                          MAX_AGENTS * sizeof(bool);        // agent_feasible

    evaluateSolutionKernel<<<num_solutions, BLOCK_SIZE, shared_mem_size, stream>>>(
        d_solutions,
        d_travel_times,
        d_processing_times,
        travel_pitch,
        num_solutions
    );
}

}  // extern "C"
