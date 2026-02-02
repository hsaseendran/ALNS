#include "data_structures.cuh"
#include "utils.cuh"

extern __constant__ ProblemParams d_params;

// ============================================================================
// FORWARD DECLARATIONS
// ============================================================================

struct InsertionResult;

__device__ float estimateDropTime(
    const Solution* sol, const float* travel_times, int travel_pitch,
    int agent, int pos, int customer);

__device__ float computeDropInsertionCost(
    const Solution* sol, const float* travel_times, int travel_pitch,
    int agent, int pos, int customer);

__device__ float computePickInsertionCost(
    const Solution* sol, const float* travel_times, const float* processing_times,
    int travel_pitch, int agent, int pos, int customer,
    int drop_agent, int drop_pos, float pickup_ready);

__device__ float computeAgentCompletionWithInsertion(
    const Solution* sol, const float* travel_times, const float* processing_times,
    int travel_pitch, int agent, int customer, int drop_pos, int pick_pos,
    float pickup_ready, float* out_drop_time, bool skip_inventory_check = false);

__device__ __forceinline__
float computeCompletionWithInsertion(
    const Solution* sol, const float* travel_times, const float* processing_times,
    int travel_pitch, int agent, int customer, int drop_pos, int pick_pos,
    float* out_pickup_ready);

__device__ __forceinline__
float computeCompletionWithPickupMoved(
    const Solution* sol, const float* travel_times, const float* processing_times,
    int travel_pitch, int agent, int customer, int old_pick_pos, int new_pick_pos);

__device__ InsertionResult findBestInsertionForAgent(
    const Solution* sol, const float* travel_times, const float* processing_times,
    int travel_pitch, int customer, int drop_agent, bool makespan_bias);

// ============================================================================
// INSERT CUSTOMER INTO SOLUTION
// ============================================================================

// Insert drop-off at position drop_pos in drop_agent's route
// Insert pick-up at position pick_pos in pick_agent's route
// Handles both same-agent and cross-agent pickup
__device__ void insertCustomer(
    Solution* sol,
    int customer,
    int drop_agent,
    int drop_pos,
    int pick_agent,
    int pick_pos
) {
    // Insert drop-off
    int drop_route_len = sol->route_lengths[drop_agent];

    // Shift operations right to make room
    for (int i = drop_route_len; i > drop_pos; i--) {
        sol->route_ops[drop_agent][i] = sol->route_ops[drop_agent][i - 1];
    }

    // Insert the drop-off operation
    sol->route_ops[drop_agent][drop_pos] = makeOperationID(customer, OP_DROP_OFF, drop_agent);
    sol->route_lengths[drop_agent]++;

    // Update positions for operations that shifted
    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] == drop_agent && sol->dropoff_position[c] >= drop_pos) {
            sol->dropoff_position[c]++;
        }
        if (sol->pickup_agent[c] == drop_agent && sol->pickup_position[c] >= drop_pos) {
            sol->pickup_position[c]++;
        }
    }

    sol->dropoff_agent[customer] = drop_agent;
    sol->dropoff_position[customer] = drop_pos;

    // NOTE: pick_pos from findBestInsertion is already computed as the position
    // in the POST-DROP route. No adjustment needed.
    int adjusted_pick_pos = pick_pos;

    // Insert pick-up
    int pick_route_len = sol->route_lengths[pick_agent];

    for (int i = pick_route_len; i > adjusted_pick_pos; i--) {
        sol->route_ops[pick_agent][i] = sol->route_ops[pick_agent][i - 1];
    }

    sol->route_ops[pick_agent][adjusted_pick_pos] = makeOperationID(customer, OP_PICK_UP, pick_agent);
    sol->route_lengths[pick_agent]++;

    // Update positions
    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] == pick_agent && sol->dropoff_position[c] >= adjusted_pick_pos) {
            sol->dropoff_position[c]++;
        }
        if (sol->pickup_agent[c] == pick_agent && sol->pickup_position[c] >= adjusted_pick_pos) {
            sol->pickup_position[c]++;
        }
    }

    sol->pickup_agent[customer] = pick_agent;
    sol->pickup_position[customer] = adjusted_pick_pos;
}

// ============================================================================
// FIND BEST INSERTION POSITION
// ============================================================================

struct InsertionResult {
    float cost;
    int drop_agent;
    int drop_pos;
    int pick_agent;
    int pick_pos;
    bool feasible;
};

// Find best insertion for a customer considering cross-agent pickup
// Uses actual MAKESPAN impact, not just travel cost
__device__ InsertionResult findBestInsertion(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int customer,
    bool makespan_bias  // If true, optimize for makespan (recommended)
) {
    InsertionResult best;
    best.cost = FLT_MAX;
    best.feasible = false;

    // Track best same-agent and best cross-agent separately
    InsertionResult best_same;
    best_same.cost = FLT_MAX;
    best_same.feasible = false;

    InsertionResult best_cross;
    best_cross.cost = FLT_MAX;
    best_cross.feasible = false;

    // Current makespan (for computing delta)
    float current_makespan = sol->makespan;

    // Try all (drop_agent, drop_pos, pick_agent, pick_pos) combinations
    for (int drop_agent = 0; drop_agent < d_params.num_agents; drop_agent++) {
        int drop_route_len = sol->route_lengths[drop_agent];

        for (int drop_pos = 0; drop_pos <= drop_route_len; drop_pos++) {
            // Quick feasibility check for drop
            float drop_feas = computeDropInsertionCost(
                sol, travel_times, travel_pitch, drop_agent, drop_pos, customer);
            if (drop_feas >= FLT_MAX * 0.5f) continue;

            // Compute actual completion time with drop inserted
            float drop_time_out = 0.0f;
            float new_drop_agent_completion = computeAgentCompletionWithInsertion(
                sol, travel_times, processing_times, travel_pitch,
                drop_agent, customer, drop_pos, -1, 0.0f, &drop_time_out);

            if (new_drop_agent_completion >= FLT_MAX * 0.5f) continue;

            float pickup_ready = drop_time_out + processing_times[customer];

            // Try all pick-up positions
            for (int pick_agent = 0; pick_agent < d_params.num_agents; pick_agent++) {
                int pick_route_len = sol->route_lengths[pick_agent];
                int extra = (pick_agent == drop_agent) ? 1 : 0;
                int start_pos = (pick_agent == drop_agent) ? drop_pos + 1 : 0;

                for (int pick_pos = start_pos; pick_pos <= pick_route_len + extra; pick_pos++) {
                    float new_pick_agent_completion;

                    if (pick_agent == drop_agent) {
                        // Same agent: compute with both insertions, normal inventory check
                        new_pick_agent_completion = computeAgentCompletionWithInsertion(
                            sol, travel_times, processing_times, travel_pitch,
                            drop_agent, customer, drop_pos, pick_pos, pickup_ready, nullptr, false);
                    } else {
                        // Different agents: skip inventory check for cross-agent
                        // (inventory will balance during full repair phase)
                        new_pick_agent_completion = computeAgentCompletionWithInsertion(
                            sol, travel_times, processing_times, travel_pitch,
                            pick_agent, customer, -1, pick_pos, pickup_ready, nullptr, true);
                    }

                    if (new_pick_agent_completion >= FLT_MAX * 0.5f) continue;

                    // Compute new makespan
                    float new_makespan = 0.0f;
                    for (int a = 0; a < d_params.num_agents; a++) {
                        float comp;
                        if (a == drop_agent && a == pick_agent) {
                            comp = new_pick_agent_completion;  // Already includes both
                        } else if (a == drop_agent) {
                            comp = new_drop_agent_completion;
                        } else if (a == pick_agent) {
                            comp = new_pick_agent_completion;
                        } else {
                            comp = sol->completion_times[a];
                        }
                        new_makespan = fmaxf(new_makespan, comp);
                    }

                    // Cost is the makespan delta
                    float cost = new_makespan - current_makespan;

                    // Tie-breaker: prefer balanced loads
                    if (makespan_bias) {
                        // Small penalty for unbalanced loads
                        float max_new = fmaxf(new_drop_agent_completion,
                                             pick_agent != drop_agent ? new_pick_agent_completion : 0.0f);
                        float balance_penalty = 0.001f * max_new;
                        cost += balance_penalty;
                    }

                    // Track separately for same-agent and cross-agent
                    bool is_cross_agent = (pick_agent != drop_agent);

                    if (is_cross_agent) {
                        if (cost < best_cross.cost) {
                            best_cross.cost = cost;
                            best_cross.drop_agent = drop_agent;
                            best_cross.drop_pos = drop_pos;
                            best_cross.pick_agent = pick_agent;
                            best_cross.pick_pos = pick_pos;
                            best_cross.feasible = true;
                        }
                    } else {
                        if (cost < best_same.cost) {
                            best_same.cost = cost;
                            best_same.drop_agent = drop_agent;
                            best_same.drop_pos = drop_pos;
                            best_same.pick_agent = pick_agent;
                            best_same.pick_pos = pick_pos;
                            best_same.feasible = true;
                        }
                    }
                }
            }
        }
    }

    // For now, prefer same-agent to ensure inventory feasibility
    // Cross-agent requires careful position selection to avoid inventory overflow
    // TODO: Implement dedicated cross-agent swap operator
    if (best_same.feasible) {
        return best_same;
    }
    return best_cross;  // Fall back to cross-agent only if same-agent not feasible
}

// Helper: estimate drop-off completion time
__device__ float estimateDropTime(
    const Solution* sol,
    const float* travel_times,
    int travel_pitch,
    int agent,
    int pos,
    int customer
) {
    // Simple estimation: sum of travel times up to insertion point
    float time = 0.0f;
    int location = 0;  // Depot

    for (int i = 0; i < pos; i++) {
        int c = getCustomer(sol->route_ops[agent][i]);
        time += travel_times[location * travel_pitch + (c + 1)];
        location = c + 1;
    }

    time += travel_times[location * travel_pitch + (customer + 1)];
    return time;
}

// Helper: compute drop-off insertion cost (travel delta only, used for quick filtering)
__device__ float computeDropInsertionCost(
    const Solution* sol,
    const float* travel_times,
    int travel_pitch,
    int agent,
    int pos,
    int customer
) {
    int route_len = sol->route_lengths[agent];

    // Check inventory constraint (must have resource available)
    int inventory = d_params.resources_per_agent;
    for (int i = 0; i < pos; i++) {
        int type = getOpType(sol->route_ops[agent][i]);
        inventory += (type == OP_PICK_UP) ? 1 : -1;
    }

    if (inventory <= 0) return FLT_MAX;  // No resource to drop

    // Get predecessor and successor locations
    int pred_loc = (pos > 0) ?
        getCustomer(sol->route_ops[agent][pos - 1]) + 1 : 0;
    int succ_loc = (pos < route_len) ?
        getCustomer(sol->route_ops[agent][pos]) + 1 : 0;
    int curr_loc = customer + 1;

    // Cost = new edges - old edge
    float old_cost = (pos < route_len || pos > 0) ?
        travel_times[pred_loc * travel_pitch + succ_loc] : 0.0f;
    float new_cost = travel_times[pred_loc * travel_pitch + curr_loc] +
                     travel_times[curr_loc * travel_pitch + succ_loc];

    return new_cost - old_cost;
}

// Helper: compute actual completion time for an agent after insertion
// skip_inventory_check: if true, skip inventory feasibility (for cross-agent during repair)
__device__ float computeAgentCompletionWithInsertion(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int agent,
    int customer,
    int drop_pos,   // -1 if drop not on this agent
    int pick_pos,   // -1 if pick not on this agent
    float pickup_ready,  // When pickup becomes ready (from drop_time + processing)
    float* out_drop_time,  // Output: when drop completes (only if drop_pos >= 0)
    bool skip_inventory_check  // Skip inventory check for cross-agent
) {
    int route_len = sol->route_lengths[agent];

    float current_time = 0.0f;
    int location = 0;  // Depot
    int inventory = d_params.resources_per_agent;
    float drop_time = 0.0f;

    int new_idx = 0;
    for (int old_idx = 0; old_idx <= route_len; old_idx++) {
        // Insert drop at drop_pos
        if (drop_pos >= 0 && new_idx == drop_pos) {
            float travel = travel_times[location * travel_pitch + (customer + 1)];
            current_time += travel;
            if (!skip_inventory_check && inventory <= 0) return FLT_MAX;  // Infeasible
            inventory--;
            drop_time = current_time;
            location = customer + 1;
            new_idx++;
        }

        // Insert pick at pick_pos (adjusted for drop insertion if same agent)
        int adj_pick_pos = (drop_pos >= 0 && pick_pos >= 0) ? pick_pos : pick_pos;
        if (pick_pos >= 0 && new_idx == adj_pick_pos) {
            float travel = travel_times[location * travel_pitch + (customer + 1)];
            current_time += travel;

            // Wait for processing if needed
            float ready = (drop_pos >= 0) ? (drop_time + processing_times[customer]) : pickup_ready;
            current_time = fmaxf(current_time, ready);

            if (!skip_inventory_check && inventory >= d_params.resources_per_agent) {
                return FLT_MAX;
            }
            inventory++;
            location = customer + 1;
            new_idx++;
        }

        // Process original operation
        if (old_idx < route_len) {
            OperationID op = sol->route_ops[agent][old_idx];
            int c = getCustomer(op);
            int type = getOpType(op);

            float travel = travel_times[location * travel_pitch + (c + 1)];
            current_time += travel;

            if (type == OP_DROP_OFF) {
                if (!skip_inventory_check && inventory <= 0) {
                    return FLT_MAX;
                }
                inventory--;
            } else {
                if (!skip_inventory_check && inventory >= d_params.resources_per_agent) {
                    return FLT_MAX;
                }
                inventory++;
            }
            location = c + 1;
            new_idx++;
        }
    }

    // Return to depot
    float return_travel = travel_times[location * travel_pitch + 0];
    current_time += return_travel;

    if (out_drop_time) *out_drop_time = drop_time;
    return current_time;
}

// Helper: compute pick-up insertion cost
__device__ float computePickInsertionCost(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int agent,
    int pos,
    int customer,
    int drop_agent,
    int drop_pos,
    float pickup_ready
) {
    int route_len = sol->route_lengths[agent];

    // Adjust route_len and pos if drop was inserted in same route before this
    int adj_route_len = route_len;
    if (agent == drop_agent) {
        adj_route_len++;  // Drop was inserted
    }

    // Check inventory constraint
    int inventory = d_params.resources_per_agent;
    for (int i = 0; i < pos; i++) {
        // Account for inserted drop-off
        if (agent == drop_agent && i == drop_pos) {
            inventory--;  // Drop-off
        }

        if (i < route_len) {
            int type = getOpType(sol->route_ops[agent][i]);
            inventory += (type == OP_PICK_UP) ? 1 : -1;
        }
    }

    // For pick-up, need room in inventory
    if (inventory >= d_params.resources_per_agent) return FLT_MAX;

    // Get predecessor and successor (accounting for drop insertion)
    int pred_loc, succ_loc;

    if (agent == drop_agent) {
        // Complex case: drop was inserted
        if (pos <= drop_pos) {
            pred_loc = (pos > 0) ? getCustomer(sol->route_ops[agent][pos - 1]) + 1 : 0;
            succ_loc = (pos < route_len) ? getCustomer(sol->route_ops[agent][pos]) + 1 :
                       (customer + 1);  // The drop we inserted
        } else {
            // After drop position
            if (pos == drop_pos + 1) {
                pred_loc = customer + 1;  // The drop we inserted
            } else {
                pred_loc = getCustomer(sol->route_ops[agent][pos - 2]) + 1;
            }
            succ_loc = (pos - 1 < route_len) ?
                getCustomer(sol->route_ops[agent][pos - 1]) + 1 : 0;
        }
    } else {
        pred_loc = (pos > 0) ? getCustomer(sol->route_ops[agent][pos - 1]) + 1 : 0;
        succ_loc = (pos < route_len) ? getCustomer(sol->route_ops[agent][pos]) + 1 : 0;
    }

    int curr_loc = customer + 1;

    float old_cost = travel_times[pred_loc * travel_pitch + succ_loc];
    float new_cost = travel_times[pred_loc * travel_pitch + curr_loc] +
                     travel_times[curr_loc * travel_pitch + succ_loc];

    return new_cost - old_cost;
}

// ============================================================================
// GREEDY REPAIR
// ============================================================================

// Helper: update completion times for all agents after insertions
__device__ void updateCompletionTimes(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch
) {
    // Temporary buffer for pickup ready times
    float pickup_ready[MAX_CUSTOMERS];
    for (int c = 0; c < d_params.num_customers; c++) {
        pickup_ready[c] = 0.0f;
    }

    float makespan = 0.0f;

    // First pass: compute drop times and pickup ready times
    for (int agent = 0; agent < d_params.num_agents; agent++) {
        int route_len = sol->route_lengths[agent];
        float time = 0.0f;
        int location = 0;

        for (int i = 0; i < route_len; i++) {
            OperationID op = sol->route_ops[agent][i];
            int c = getCustomer(op);
            int type = getOpType(op);

            time += travel_times[location * travel_pitch + (c + 1)];

            if (type == OP_DROP_OFF) {
                pickup_ready[c] = time + processing_times[c];
            }
            location = c + 1;
        }
    }

    // Second pass: compute actual completion times with waiting
    for (int agent = 0; agent < d_params.num_agents; agent++) {
        int route_len = sol->route_lengths[agent];
        float time = 0.0f;
        int location = 0;

        for (int i = 0; i < route_len; i++) {
            OperationID op = sol->route_ops[agent][i];
            int c = getCustomer(op);
            int type = getOpType(op);

            time += travel_times[location * travel_pitch + (c + 1)];

            if (type == OP_PICK_UP) {
                time = fmaxf(time, pickup_ready[c]);
            }
            location = c + 1;
        }

        // Return to depot
        time += travel_times[location * travel_pitch + 0];
        sol->completion_times[agent] = time;
        makespan = fmaxf(makespan, time);
    }

    sol->makespan = makespan;
}

__device__ void repairGreedy(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    bool makespan_bias
) {
    // Insert customers one by one in order of lowest insertion cost
    while (removed->count > 0) {
        int best_idx = -1;
        InsertionResult best_result;
        best_result.cost = FLT_MAX;

        // Find customer with lowest insertion cost
        for (int i = 0; i < removed->count; i++) {
            int customer = removed->customer_ids[i];
            InsertionResult result = findBestInsertion(
                sol, travel_times, processing_times, travel_pitch,
                customer, makespan_bias);

            if (result.feasible && result.cost < best_result.cost) {
                best_result = result;
                best_idx = i;
            }
        }

        if (best_idx < 0) {
            // No feasible insertion found - this shouldn't happen
            break;
        }

        // Insert the customer
        int customer = removed->customer_ids[best_idx];
        insertCustomer(sol, customer,
                       best_result.drop_agent, best_result.drop_pos,
                       best_result.pick_agent, best_result.pick_pos);

        // Update completion times after insertion for accurate next insertion
        updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);

        // Remove from bank (swap with last)
        removed->customer_ids[best_idx] = removed->customer_ids[removed->count - 1];
        removed->count--;
    }
}

// ============================================================================
// REGRET-K REPAIR
// ============================================================================

__device__ void repairRegretK(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int k,  // Regret order (2, 3, or num_agents for regret-M)
    bool makespan_bias
) {
    while (removed->count > 0) {
        int best_idx = -1;
        float best_regret = -FLT_MAX;
        InsertionResult best_result;

        // For each removed customer, compute regret value
        for (int i = 0; i < removed->count; i++) {
            int customer = removed->customer_ids[i];

            // Find k-best insertions for this customer
            float costs[MAX_AGENTS];
            InsertionResult results[MAX_AGENTS];
            int num_results = 0;

            // Try each agent as drop-off agent
            for (int drop_agent = 0; drop_agent < d_params.num_agents; drop_agent++) {
                InsertionResult result = findBestInsertionForAgent(
                    sol, travel_times, processing_times, travel_pitch,
                    customer, drop_agent, makespan_bias);

                if (result.feasible) {
                    costs[num_results] = result.cost;
                    results[num_results] = result;
                    num_results++;
                }
            }

            if (num_results == 0) continue;

            // Sort costs to find k-best
            for (int a = 0; a < num_results - 1; a++) {
                for (int b = a + 1; b < num_results; b++) {
                    if (costs[b] < costs[a]) {
                        float temp_c = costs[a];
                        costs[a] = costs[b];
                        costs[b] = temp_c;

                        InsertionResult temp_r = results[a];
                        results[a] = results[b];
                        results[b] = temp_r;
                    }
                }
            }

            // Compute regret value
            float regret = 0.0f;
            int effective_k = min(k, num_results);

            for (int j = 1; j < effective_k; j++) {
                regret += costs[j] - costs[0];
            }

            // Tie-break by lowest cost
            if (regret > best_regret ||
                (regret == best_regret && costs[0] < best_result.cost)) {
                best_regret = regret;
                best_result = results[0];
                best_idx = i;
            }
        }

        if (best_idx < 0) break;

        // Insert customer with highest regret
        int customer = removed->customer_ids[best_idx];
        insertCustomer(sol, customer,
                       best_result.drop_agent, best_result.drop_pos,
                       best_result.pick_agent, best_result.pick_pos);

        // Update completion times after insertion
        updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);

        removed->customer_ids[best_idx] = removed->customer_ids[removed->count - 1];
        removed->count--;
    }
}

// Helper: find best insertion with drop-off in specific agent
__device__ InsertionResult findBestInsertionForAgent(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int customer,
    int drop_agent,
    bool makespan_bias
) {
    InsertionResult best;
    best.cost = FLT_MAX;
    best.feasible = false;

    int drop_route_len = sol->route_lengths[drop_agent];

    for (int drop_pos = 0; drop_pos <= drop_route_len; drop_pos++) {
        float drop_cost = computeDropInsertionCost(
            sol, travel_times, travel_pitch, drop_agent, drop_pos, customer);

        if (drop_cost >= FLT_MAX * 0.5f) continue;

        float drop_time = estimateDropTime(sol, travel_times, travel_pitch,
                                           drop_agent, drop_pos, customer);
        float pickup_ready = drop_time + processing_times[customer];

        // Try all pick-up agents and positions
        for (int pick_agent = 0; pick_agent < d_params.num_agents; pick_agent++) {
            int pick_route_len = sol->route_lengths[pick_agent];
            int extra = (pick_agent == drop_agent) ? 1 : 0;
            int start_pos = (pick_agent == drop_agent) ? drop_pos + 1 : 0;

            for (int pick_pos = start_pos; pick_pos <= pick_route_len + extra; pick_pos++) {
                float pick_cost = computePickInsertionCost(
                    sol, travel_times, processing_times, travel_pitch,
                    pick_agent, pick_pos, customer,
                    drop_agent, drop_pos, pickup_ready);

                if (pick_cost >= FLT_MAX * 0.5f) continue;

                float total_cost = drop_cost + pick_cost;

                if (total_cost < best.cost) {
                    best.cost = total_cost;
                    best.drop_agent = drop_agent;
                    best.drop_pos = drop_pos;
                    best.pick_agent = pick_agent;
                    best.pick_pos = pick_pos;
                    best.feasible = true;
                }
            }
        }
    }

    return best;
}

// ============================================================================
// CROSS-AGENT EXCHANGE LOCAL SEARCH
// ============================================================================

// Remove pickup from one agent and insert on another
// Returns new completion time for the affected agent, or FLT_MAX if infeasible
__device__ float movePickupToAgent(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int customer,
    int new_agent,
    int new_pos,
    float* out_completion
) {
    int old_agent = sol->pickup_agent[customer];
    int old_pos = sol->pickup_position[customer];

    if (old_agent < 0 || new_agent == old_agent) return FLT_MAX;

    // Check pickup-ready time (from existing drop)
    float pickup_ready = sol->dropoff_time[customer] + processing_times[customer];

    // Evaluate new agent completion with pickup inserted
    float new_completion = computeAgentCompletionWithInsertion(
        sol, travel_times, processing_times, travel_pitch,
        new_agent, customer, -1, new_pos, pickup_ready, nullptr, true);  // skip inventory check temporarily

    if (out_completion) *out_completion = new_completion;
    return new_completion;
}

// Try to swap pickups between two agents
// Returns improvement in makespan (negative = better)
__device__ float evaluatePickupSwap(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int cust1, int cust2,  // Customers whose pickups will be swapped
    int* best_pos1, int* best_pos2  // Output: best positions for new pickups
) {
    int agent1 = sol->pickup_agent[cust1];  // Will move cust1's pickup FROM agent1 TO agent2
    int agent2 = sol->pickup_agent[cust2];  // Will move cust2's pickup FROM agent2 TO agent1

    if (agent1 < 0 || agent2 < 0 || agent1 == agent2) return FLT_MAX;

    // Current state
    float current_makespan = sol->makespan;
    float current_comp1 = sol->completion_times[agent1];
    float current_comp2 = sol->completion_times[agent2];

    // Pickup ready times
    float pickup_ready1 = sol->dropoff_time[cust1] + processing_times[cust1];
    float pickup_ready2 = sol->dropoff_time[cust2] + processing_times[cust2];

    int route_len1 = sol->route_lengths[agent1];
    int route_len2 = sol->route_lengths[agent2];

    float best_new_makespan = FLT_MAX;
    *best_pos1 = -1;
    *best_pos2 = -1;

    // Try all position combinations
    // Agent1: remove pickup of cust1, add pickup of cust2
    // Agent2: remove pickup of cust2, add pickup of cust1
    for (int pos1 = 0; pos1 <= route_len1; pos1++) {
        for (int pos2 = 0; pos2 <= route_len2; pos2++) {
            // Simulate swap: agent1 gets cust2's pickup, agent2 gets cust1's pickup

            // For agent1: remove cust1 pickup (at old_pos1), insert cust2 pickup (at pos1)
            // We need to compute the modified route
            int old_pos1 = sol->pickup_position[cust1];
            int old_pos2 = sol->pickup_position[cust2];

            // Compute new completion for agent1 after swap
            // This is complex - we need to simulate the route with:
            // - cust1's pickup removed
            // - cust2's pickup inserted at pos1
            float time1 = 0.0f;
            int location1 = 0;
            int inventory1 = d_params.resources_per_agent;
            bool feasible1 = true;

            int adj_pos1 = pos1;
            if (pos1 > old_pos1) adj_pos1--;  // Adjust for removal

            int new_idx1 = 0;
            for (int i = 0; i < route_len1; i++) {
                if (i == old_pos1) continue;  // Skip removed pickup

                // Insert cust2's pickup here?
                if (new_idx1 == adj_pos1) {
                    int c = cust2;
                    time1 += travel_times[location1 * travel_pitch + (c + 1)];
                    time1 = fmaxf(time1, pickup_ready2);
                    if (inventory1 >= d_params.resources_per_agent) { feasible1 = false; break; }
                    inventory1++;
                    location1 = c + 1;
                    new_idx1++;
                }

                OperationID op = sol->route_ops[agent1][i];
                int c = getCustomer(op);
                int type = getOpType(op);

                time1 += travel_times[location1 * travel_pitch + (c + 1)];
                if (type == OP_DROP_OFF) {
                    if (inventory1 <= 0) { feasible1 = false; break; }
                    inventory1--;
                } else {
                    if (inventory1 >= d_params.resources_per_agent) { feasible1 = false; break; }
                    inventory1++;
                }
                location1 = c + 1;
                new_idx1++;
            }

            // Insert at end if needed
            if (feasible1 && new_idx1 == adj_pos1) {
                int c = cust2;
                time1 += travel_times[location1 * travel_pitch + (c + 1)];
                time1 = fmaxf(time1, pickup_ready2);
                if (inventory1 >= d_params.resources_per_agent) feasible1 = false;
                else {
                    inventory1++;
                    location1 = c + 1;
                }
            }

            if (!feasible1) continue;

            // Return to depot
            time1 += travel_times[location1 * travel_pitch + 0];

            // Similarly compute for agent2
            float time2 = 0.0f;
            int location2 = 0;
            int inventory2 = d_params.resources_per_agent;
            bool feasible2 = true;

            int adj_pos2 = pos2;
            if (pos2 > old_pos2) adj_pos2--;

            int new_idx2 = 0;
            for (int i = 0; i < route_len2; i++) {
                if (i == old_pos2) continue;  // Skip removed pickup

                // Insert cust1's pickup here?
                if (new_idx2 == adj_pos2) {
                    int c = cust1;
                    time2 += travel_times[location2 * travel_pitch + (c + 1)];
                    time2 = fmaxf(time2, pickup_ready1);
                    if (inventory2 >= d_params.resources_per_agent) { feasible2 = false; break; }
                    inventory2++;
                    location2 = c + 1;
                    new_idx2++;
                }

                OperationID op = sol->route_ops[agent2][i];
                int c = getCustomer(op);
                int type = getOpType(op);

                time2 += travel_times[location2 * travel_pitch + (c + 1)];
                if (type == OP_DROP_OFF) {
                    if (inventory2 <= 0) { feasible2 = false; break; }
                    inventory2--;
                } else {
                    if (inventory2 >= d_params.resources_per_agent) { feasible2 = false; break; }
                    inventory2++;
                }
                location2 = c + 1;
                new_idx2++;
            }

            // Insert at end if needed
            if (feasible2 && new_idx2 == adj_pos2) {
                int c = cust1;
                time2 += travel_times[location2 * travel_pitch + (c + 1)];
                time2 = fmaxf(time2, pickup_ready1);
                if (inventory2 >= d_params.resources_per_agent) feasible2 = false;
                else {
                    inventory2++;
                    location2 = c + 1;
                }
            }

            if (!feasible2) continue;

            time2 += travel_times[location2 * travel_pitch + 0];

            // Compute new makespan
            float new_makespan = 0.0f;
            for (int a = 0; a < d_params.num_agents; a++) {
                float comp;
                if (a == agent1) comp = time1;
                else if (a == agent2) comp = time2;
                else comp = sol->completion_times[a];
                new_makespan = fmaxf(new_makespan, comp);
            }

            if (new_makespan < best_new_makespan) {
                best_new_makespan = new_makespan;
                *best_pos1 = pos1;
                *best_pos2 = pos2;
            }
        }
    }

    return best_new_makespan - current_makespan;  // Return improvement
}

// Apply the pickup swap
__device__ void applyPickupSwap(
    Solution* sol,
    int cust1, int cust2,
    int new_pos1, int new_pos2  // Position for cust2's pickup on agent1, cust1's pickup on agent2
) {
    int agent1 = sol->pickup_agent[cust1];
    int agent2 = sol->pickup_agent[cust2];
    int old_pos1 = sol->pickup_position[cust1];
    int old_pos2 = sol->pickup_position[cust2];

    // Remove both pickups first
    // Remove from agent1 (cust1's pickup)
    for (int i = old_pos1; i < sol->route_lengths[agent1] - 1; i++) {
        sol->route_ops[agent1][i] = sol->route_ops[agent1][i + 1];
    }
    sol->route_lengths[agent1]--;

    // Update positions
    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] == agent1 && sol->dropoff_position[c] > old_pos1) {
            sol->dropoff_position[c]--;
        }
        if (sol->pickup_agent[c] == agent1 && sol->pickup_position[c] > old_pos1) {
            sol->pickup_position[c]--;
        }
    }

    // Remove from agent2 (cust2's pickup) - adjust if same position shifted
    int adj_old_pos2 = old_pos2;
    for (int i = adj_old_pos2; i < sol->route_lengths[agent2] - 1; i++) {
        sol->route_ops[agent2][i] = sol->route_ops[agent2][i + 1];
    }
    sol->route_lengths[agent2]--;

    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] == agent2 && sol->dropoff_position[c] > adj_old_pos2) {
            sol->dropoff_position[c]--;
        }
        if (sol->pickup_agent[c] == agent2 && sol->pickup_position[c] > adj_old_pos2) {
            sol->pickup_position[c]--;
        }
    }

    // Insert cust2's pickup on agent1
    int adj_new_pos1 = new_pos1;
    if (new_pos1 > old_pos1) adj_new_pos1--;  // Adjusted for removal

    for (int i = sol->route_lengths[agent1]; i > adj_new_pos1; i--) {
        sol->route_ops[agent1][i] = sol->route_ops[agent1][i - 1];
    }
    sol->route_ops[agent1][adj_new_pos1] = makeOperationID(cust2, OP_PICK_UP, agent1);
    sol->route_lengths[agent1]++;

    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] == agent1 && sol->dropoff_position[c] >= adj_new_pos1) {
            sol->dropoff_position[c]++;
        }
        if (sol->pickup_agent[c] == agent1 && sol->pickup_position[c] >= adj_new_pos1) {
            sol->pickup_position[c]++;
        }
    }
    sol->pickup_agent[cust2] = agent1;
    sol->pickup_position[cust2] = adj_new_pos1;

    // Insert cust1's pickup on agent2
    int adj_new_pos2 = new_pos2;
    if (new_pos2 > adj_old_pos2) adj_new_pos2--;  // Adjusted for removal

    for (int i = sol->route_lengths[agent2]; i > adj_new_pos2; i--) {
        sol->route_ops[agent2][i] = sol->route_ops[agent2][i - 1];
    }
    sol->route_ops[agent2][adj_new_pos2] = makeOperationID(cust1, OP_PICK_UP, agent2);
    sol->route_lengths[agent2]++;

    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] == agent2 && sol->dropoff_position[c] >= adj_new_pos2) {
            sol->dropoff_position[c]++;
        }
        if (sol->pickup_agent[c] == agent2 && sol->pickup_position[c] >= adj_new_pos2) {
            sol->pickup_position[c]++;
        }
    }
    sol->pickup_agent[cust1] = agent2;
    sol->pickup_position[cust1] = adj_new_pos2;
}

// Evaluate completion time with an existing pickup moved to a new position
// Returns FLT_MAX if infeasible
__device__ __forceinline__
float computeCompletionWithPickupMoved(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int agent,
    int customer,      // Customer whose pickup to move
    int old_pick_pos,  // Current pickup position (to skip)
    int new_pick_pos   // New pickup position (in route WITHOUT the old pickup)
) {
    int route_len = sol->route_lengths[agent];
    int cust_loc = customer + 1;

    // Simulate the route with pickup at new position
    float time = 0.0f;
    int location = 0;
    int inventory = d_params.resources_per_agent;

    // Track pickup ready times
    float pickup_ready[MAX_CUSTOMERS];
    for (int c = 0; c < d_params.num_customers; c++) {
        pickup_ready[c] = sol->pickup_ready_time[c];
    }

    // Iterate through route, skipping old pickup and inserting at new position
    int new_pos = 0;  // Position in the "virtual" new route
    bool pickup_inserted = false;

    for (int i = 0; i < route_len; i++) {
        // Check if we should insert the moved pickup here
        if (!pickup_inserted && new_pos == new_pick_pos) {
            // Insert pickup for customer at this position
            time += travel_times[location * travel_pitch + cust_loc];
            time = fmaxf(time, pickup_ready[customer]);  // Wait for processing
            if (inventory >= d_params.resources_per_agent) return FLT_MAX;
            inventory++;
            location = cust_loc;
            pickup_inserted = true;
            // Don't increment new_pos yet - process the current original op next
        }

        // Skip the old pickup position
        if (i == old_pick_pos) continue;

        OperationID op = sol->route_ops[agent][i];
        int op_customer = getCustomer(op);
        int op_type = getOpType(op);
        int op_loc = op_customer + 1;

        // Travel to this operation
        time += travel_times[location * travel_pitch + op_loc];

        if (op_type == OP_DROP_OFF) {
            if (inventory <= 0) return FLT_MAX;
            inventory--;
            pickup_ready[op_customer] = time + processing_times[op_customer];
        } else {  // OP_PICK_UP
            time = fmaxf(time, pickup_ready[op_customer]);
            if (inventory >= d_params.resources_per_agent) return FLT_MAX;
            inventory++;
        }

        location = op_loc;
        new_pos++;
    }

    // Insert pickup at end if not yet inserted
    if (!pickup_inserted) {
        time += travel_times[location * travel_pitch + cust_loc];
        time = fmaxf(time, pickup_ready[customer]);
        if (inventory >= d_params.resources_per_agent) return FLT_MAX;
        inventory++;
        location = cust_loc;
    }

    // Return to depot
    time += travel_times[location * travel_pitch + 0];
    return time;
}

// Pickup repositioning local search (within same agent)
// Tries moving pickups to different positions within the same route
__device__ void applyPickupRepositioning(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int max_iterations
) {
    for (int iter = 0; iter < max_iterations; iter++) {
        float best_improvement = 0.0f;
        int best_customer = -1;
        int best_agent = -1;
        int best_new_pos = -1;  // Position in route WITHOUT old pickup
        int best_old_pos = -1;

        float current_makespan = sol->makespan;

        // Try repositioning each pickup
        for (int c = 0; c < d_params.num_customers; c++) {
            int agent = sol->pickup_agent[c];
            if (agent < 0) continue;

            // Only consider pickups belonging to bottleneck agent (or close to it)
            if (sol->completion_times[agent] < current_makespan - 100.0f) continue;

            int drop_pos = sol->dropoff_position[c];
            int curr_pick_pos = sol->pickup_position[c];
            int route_len = sol->route_lengths[agent];

            // Compute position in "virtual" route without this pickup
            // (positions after curr_pick_pos shift down by 1)
            int virtual_route_len = route_len - 1;

            // Minimum pickup position is after the drop
            // In virtual route, drop_pos stays the same since pickup is after drop
            int min_new_pos = drop_pos + 1;

            // Try all valid positions (different from current)
            for (int new_pos = min_new_pos; new_pos <= virtual_route_len; new_pos++) {
                // Skip if this is essentially the same position
                int actual_pos_in_orig = (new_pos >= curr_pick_pos) ? new_pos + 1 : new_pos;
                if (actual_pos_in_orig == curr_pick_pos) continue;

                // Compute new completion time with pickup moved
                float new_completion = computeCompletionWithPickupMoved(
                    sol, travel_times, processing_times, travel_pitch,
                    agent, c, curr_pick_pos, new_pos);

                if (new_completion >= FLT_MAX * 0.5f) continue;

                // Compute new makespan
                float new_makespan = new_completion;
                for (int a = 0; a < d_params.num_agents; a++) {
                    if (a != agent) {
                        new_makespan = fmaxf(new_makespan, sol->completion_times[a]);
                    }
                }

                float improvement = current_makespan - new_makespan;
                if (improvement > best_improvement) {
                    best_improvement = improvement;
                    best_customer = c;
                    best_agent = agent;
                    best_new_pos = new_pos;
                    best_old_pos = curr_pick_pos;
                }
            }
        }

        // Apply best improvement if found
        if (best_customer >= 0 && best_improvement > 0.001f) {
            // Remove pickup from current position
            for (int i = best_old_pos; i < sol->route_lengths[best_agent] - 1; i++) {
                sol->route_ops[best_agent][i] = sol->route_ops[best_agent][i + 1];
            }
            sol->route_lengths[best_agent]--;

            // Update positions for shifted operations
            for (int c = 0; c < d_params.num_customers; c++) {
                if (sol->dropoff_agent[c] == best_agent && sol->dropoff_position[c] > best_old_pos)
                    sol->dropoff_position[c]--;
                if (sol->pickup_agent[c] == best_agent && sol->pickup_position[c] > best_old_pos)
                    sol->pickup_position[c]--;
            }

            // Insert pickup at new position (best_new_pos is in the shortened route)
            // Shift elements to make room
            for (int i = sol->route_lengths[best_agent]; i > best_new_pos; i--) {
                sol->route_ops[best_agent][i] = sol->route_ops[best_agent][i - 1];
            }
            sol->route_ops[best_agent][best_new_pos] = makeOperationID(best_customer, OP_PICK_UP, best_agent);
            sol->route_lengths[best_agent]++;

            // Update positions for shifted operations
            for (int c = 0; c < d_params.num_customers; c++) {
                if (sol->dropoff_agent[c] == best_agent && sol->dropoff_position[c] >= best_new_pos)
                    sol->dropoff_position[c]++;
                if (sol->pickup_agent[c] == best_agent && sol->pickup_position[c] >= best_new_pos)
                    sol->pickup_position[c]++;
            }
            sol->pickup_position[best_customer] = best_new_pos;

            updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);
        } else {
            break;  // No improvement
        }
    }
}

// Cross-agent exchange local search
// Tries swapping pickups between agents to improve makespan
__device__ void applyCrossAgentExchange(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int max_iterations
) {
    for (int iter = 0; iter < max_iterations; iter++) {
        float best_improvement = 0.0f;  // Only accept improving moves
        int best_cust1 = -1, best_cust2 = -1;
        int best_pos1 = -1, best_pos2 = -1;

        // Try all pairs of customers with pickups on different agents
        for (int c1 = 0; c1 < d_params.num_customers; c1++) {
            if (sol->pickup_agent[c1] < 0) continue;

            for (int c2 = c1 + 1; c2 < d_params.num_customers; c2++) {
                if (sol->pickup_agent[c2] < 0) continue;
                if (sol->pickup_agent[c1] == sol->pickup_agent[c2]) continue;

                int pos1, pos2;
                float improvement = evaluatePickupSwap(
                    sol, travel_times, processing_times, travel_pitch,
                    c1, c2, &pos1, &pos2);

                if (improvement < best_improvement) {  // Negative = better
                    best_improvement = improvement;
                    best_cust1 = c1;
                    best_cust2 = c2;
                    best_pos1 = pos1;
                    best_pos2 = pos2;
                }
            }
        }

        // Apply best improving swap
        if (best_cust1 >= 0 && best_improvement < -0.001f) {
            applyPickupSwap(sol, best_cust1, best_cust2, best_pos1, best_pos2);
            updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);
        } else {
            break;  // No improvement found
        }
    }
}

// ============================================================================
// GPU-PARALLEL REPAIR OPERATORS
// ============================================================================

// Shared memory structure for parallel insertion evaluation
struct ParallelInsertionData {
    float costs[BLOCK_SIZE];
    int drop_agents[BLOCK_SIZE];
    int drop_positions[BLOCK_SIZE];
    int pick_positions[BLOCK_SIZE];
    int best_customer_idx;
    float best_cost;
    int best_drop_agent;
    int best_drop_pos;
    int best_pick_pos;
};

// Fast travel cost computation for insertion (no full makespan, just travel delta)
__device__ __forceinline__
float computeFastInsertionCost(
    const Solution* sol,
    const float* travel_times,
    int travel_pitch,
    int agent,
    int drop_pos,
    int pick_pos,
    int customer
) {
    int route_len = sol->route_lengths[agent];

    // Check inventory feasibility
    int inventory = d_params.resources_per_agent;
    for (int i = 0; i < drop_pos; i++) {
        int type = getOpType(sol->route_ops[agent][i]);
        inventory += (type == OP_PICK_UP) ? 1 : -1;
    }
    if (inventory <= 0) return FLT_MAX;  // Can't drop

    // Check inventory at pickup
    for (int i = drop_pos; i < pick_pos - 1 && i < route_len; i++) {
        int type = getOpType(sol->route_ops[agent][i]);
        inventory += (type == OP_PICK_UP) ? 1 : -1;
    }
    inventory--;  // Account for our drop
    if (inventory >= d_params.resources_per_agent) return FLT_MAX;  // Can't pick

    // Compute travel cost delta for drop insertion
    int drop_pred_loc = (drop_pos > 0) ?
        getCustomer(sol->route_ops[agent][drop_pos - 1]) + 1 : 0;
    int drop_succ_loc = (drop_pos < route_len) ?
        getCustomer(sol->route_ops[agent][drop_pos]) + 1 : 0;
    int cust_loc = customer + 1;

    float drop_old = travel_times[drop_pred_loc * travel_pitch + drop_succ_loc];
    float drop_new = travel_times[drop_pred_loc * travel_pitch + cust_loc] +
                     travel_times[cust_loc * travel_pitch + drop_succ_loc];
    float drop_delta = drop_new - drop_old;

    // Adjust pick position and compute travel cost delta
    // After drop insertion, positions shift
    int adj_pick_pos = pick_pos;
    int new_route_len = route_len + 1;

    int pick_pred_loc, pick_succ_loc;
    if (adj_pick_pos == drop_pos + 1) {
        // Pick immediately after drop
        pick_pred_loc = cust_loc;
        pick_succ_loc = (drop_pos < route_len) ?
            getCustomer(sol->route_ops[agent][drop_pos]) + 1 : 0;
    } else if (adj_pick_pos <= drop_pos) {
        // This shouldn't happen for same-agent
        return FLT_MAX;
    } else {
        // Pick is after drop, need to account for shift
        int orig_pick_pred = adj_pick_pos - 2;  // -1 for 0-index, -1 for drop insertion
        int orig_pick_succ = adj_pick_pos - 1;

        if (orig_pick_pred < 0) {
            pick_pred_loc = 0;
        } else if (orig_pick_pred < drop_pos) {
            pick_pred_loc = getCustomer(sol->route_ops[agent][orig_pick_pred]) + 1;
        } else if (orig_pick_pred == drop_pos) {
            pick_pred_loc = cust_loc;
        } else {
            pick_pred_loc = getCustomer(sol->route_ops[agent][orig_pick_pred - 1]) + 1;
        }

        if (orig_pick_succ >= route_len) {
            pick_succ_loc = 0;
        } else if (orig_pick_succ < drop_pos) {
            pick_succ_loc = getCustomer(sol->route_ops[agent][orig_pick_succ]) + 1;
        } else {
            pick_succ_loc = getCustomer(sol->route_ops[agent][orig_pick_succ]) + 1;
        }
    }

    float pick_old = travel_times[pick_pred_loc * travel_pitch + pick_succ_loc];
    float pick_new = travel_times[pick_pred_loc * travel_pitch + cust_loc] +
                     travel_times[cust_loc * travel_pitch + pick_succ_loc];
    float pick_delta = pick_new - pick_old;

    return drop_delta + pick_delta;
}

// Compute completion time for an agent with a hypothetical insertion
// Returns the new completion time, or FLT_MAX if infeasible
__device__ __forceinline__
float computeCompletionWithInsertion(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int agent,
    int customer,
    int drop_pos,
    int pick_pos,  // Must be > drop_pos (position in NEW route after drop inserted)
    float* out_pickup_ready  // Output: when this customer's pickup becomes ready
) {
    int cust_loc = customer + 1;
    int route_len = sol->route_lengths[agent];
    float proc_time = processing_times[customer];

    // Track pickup ready times
    float pickup_ready[MAX_CUSTOMERS];
    for (int c = 0; c < d_params.num_customers; c++) {
        pickup_ready[c] = sol->pickup_ready_time[c];
    }

    // Simulate the route: iterate through NEW positions (0 to route_len + 2)
    float time = 0.0f;
    int location = 0;
    int inventory = d_params.resources_per_agent;
    int orig_idx = 0;  // Current position in original route

    int new_route_len = route_len + 2;  // +2 for drop and pick

    for (int pos = 0; pos < new_route_len; pos++) {
        int op_customer;
        int op_type;
        int op_loc;

        if (pos == drop_pos) {
            // Insert new drop
            op_customer = customer;
            op_type = OP_DROP_OFF;
            op_loc = cust_loc;
        } else if (pos == pick_pos) {
            // Insert new pick
            op_customer = customer;
            op_type = OP_PICK_UP;
            op_loc = cust_loc;
        } else {
            // Original operation
            if (orig_idx >= route_len) continue;  // No more original ops
            OperationID op = sol->route_ops[agent][orig_idx];
            op_customer = getCustomer(op);
            op_type = getOpType(op);
            op_loc = op_customer + 1;
            orig_idx++;
        }

        // Travel to this operation
        time += travel_times[location * travel_pitch + op_loc];

        if (op_type == OP_DROP_OFF) {
            if (inventory <= 0) return FLT_MAX;  // Can't drop - no inventory
            inventory--;
            pickup_ready[op_customer] = time + processing_times[op_customer];
            if (op_customer == customer && out_pickup_ready) {
                *out_pickup_ready = pickup_ready[customer];
            }
        } else {  // OP_PICK_UP
            time = fmaxf(time, pickup_ready[op_customer]);  // Wait for processing
            if (inventory >= d_params.resources_per_agent) return FLT_MAX;  // Can't pick - full
            inventory++;
        }

        location = op_loc;
    }

    // Return to depot
    time += travel_times[location * travel_pitch + 0];
    return time;
}

// Makespan-aware insertion with flexible pickup placement
// Tries multiple (drop_pos, pick_pos) combinations and chooses best makespan
__device__ __forceinline__
void makespanAwareInsertion(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int customer,
    int* out_drop_agent,
    int* out_drop_pos,
    int* out_pick_agent,
    int* out_pick_pos
) {
    int num_agents = d_params.num_agents;

    // Find current makespan
    float current_makespan = 0.0f;
    for (int a = 0; a < num_agents; a++) {
        current_makespan = fmaxf(current_makespan, sol->completion_times[a]);
    }

    // Track best insertion found
    float best_new_makespan = FLT_MAX;
    int best_agent = 0;
    int best_drop = 0;
    int best_pick = 1;

    // Try each agent
    for (int agent = 0; agent < num_agents; agent++) {
        int route_len = sol->route_lengths[agent];

        // Try each drop position
        for (int dp = 0; dp <= route_len; dp++) {
            // Try each pickup position after drop
            // Limit search to reduce complexity: try positions dp+1, dp+2, ..., min(dp+4, route_len+1), and end
            for (int pp = dp + 1; pp <= route_len + 1; pp++) {
                // Skip some middle positions if route is long (optimization)
                if (pp > dp + 3 && pp < route_len + 1) continue;

                float pickup_ready;
                float new_completion = computeCompletionWithInsertion(
                    sol, travel_times, processing_times, travel_pitch,
                    agent, customer, dp, pp, &pickup_ready);

                if (new_completion >= FLT_MAX * 0.5f) continue;  // Infeasible

                // Compute new makespan
                float new_makespan = new_completion;
                for (int a = 0; a < num_agents; a++) {
                    if (a != agent) {
                        new_makespan = fmaxf(new_makespan, sol->completion_times[a]);
                    }
                }

                // Prefer insertions that don't increase makespan
                if (new_makespan < best_new_makespan) {
                    best_new_makespan = new_makespan;
                    best_agent = agent;
                    best_drop = dp;
                    best_pick = pp;
                }
            }
        }
    }

    *out_drop_agent = best_agent;
    *out_drop_pos = best_drop;
    *out_pick_agent = best_agent;  // Same agent (cross-agent via periodic exchange)
    *out_pick_pos = best_pick;
}

// Fast nearest insertion: finds cheapest drop position, pick immediately after
__device__ __forceinline__
void fastNearestInsertion(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int customer,
    int* out_drop_agent,
    int* out_drop_pos,
    int* out_pick_agent,
    int* out_pick_pos
) {
    int cust_loc = customer + 1;
    int num_agents = d_params.num_agents;

    // Find current makespan (bottleneck agent)
    float current_makespan = 0.0f;
    for (int a = 0; a < num_agents; a++) {
        current_makespan = fmaxf(current_makespan, sol->completion_times[a]);
    }

    float best_cost = FLT_MAX;
    int best_agent = 0;
    int best_drop = 0;

    // Find minimum completion for load balancing reference
    float min_completion = FLT_MAX;
    for (int a = 0; a < num_agents; a++) {
        min_completion = fminf(min_completion, sol->completion_times[a]);
    }

    for (int agent = 0; agent < num_agents; agent++) {
        int route_len = sol->route_lengths[agent];
        float completion = sol->completion_times[agent];

        // Balanced penalty: proportional to how much above minimum
        float gap_to_min = completion - min_completion;
        float makespan_penalty = gap_to_min * 0.2f;  // 20% of the gap

        // Moderate penalty for bottleneck agent
        if (completion >= current_makespan - 10.0f) {
            makespan_penalty += 100.0f;
        }

        for (int dp = 0; dp <= route_len; dp++) {
            int drop_pred = (dp > 0) ? getCustomer(sol->route_ops[agent][dp-1]) + 1 : 0;
            int drop_succ = (dp < route_len) ? getCustomer(sol->route_ops[agent][dp]) + 1 : 0;

            float drop_old = travel_times[drop_pred * travel_pitch + drop_succ];
            float drop_new = travel_times[drop_pred * travel_pitch + cust_loc] +
                             travel_times[cust_loc * travel_pitch + drop_succ];
            float drop_delta = drop_new - drop_old;

            float total_cost = drop_delta + makespan_penalty;

            if (total_cost < best_cost) {
                best_cost = total_cost;
                best_agent = agent;
                best_drop = dp;
            }
        }
    }

    *out_drop_agent = best_agent;
    *out_drop_pos = best_drop;
    *out_pick_agent = best_agent;
    *out_pick_pos = best_drop + 1;
}

// GPU-parallel greedy repair: uses fast insertion + periodic makespan-aware refinement
__device__ void repairGreedyParallel(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int tid,
    int num_threads,
    float* shared_costs,
    int* shared_data
) {
    while (removed->count > 0) {
        int num_customers = removed->count;

        if (tid == 0) {
            for (int i = 0; i < num_customers; i++) {
                int customer = removed->customer_ids[i];
                int drop_agent, drop_pos, pick_agent, pick_pos;

                // Use fast insertion for speed
                fastNearestInsertion(sol, travel_times, processing_times, travel_pitch, customer,
                                     &drop_agent, &drop_pos, &pick_agent, &pick_pos);

                insertCustomer(sol, customer, drop_agent, drop_pos, pick_agent, pick_pos);
            }

            updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);
            removed->count = 0;
        }
        __syncthreads();
    }
}

// ============================================================================
// MAIN REPAIR DISPATCH (PARALLEL VERSION)
// ============================================================================

__device__ void applyRepairOperatorParallel(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int operator_id,
    int tid,
    int num_threads,
    float* shared_mem
) {
    // Use shared memory for parallel evaluation
    float* shared_costs = shared_mem;
    int* shared_data = reinterpret_cast<int*>(shared_mem + BLOCK_SIZE);

    // All operators use parallel greedy for now (most important for performance)
    repairGreedyParallel(sol, removed, travel_times, processing_times,
                         travel_pitch, tid, num_threads, shared_costs, shared_data);

    // Cross-agent exchange disabled - too expensive for every repair
    // Instead, controlled by main loop to run periodically
    __syncthreads();
}

// ============================================================================
// MAIN REPAIR DISPATCH (LEGACY SINGLE-THREADED VERSION)
// ============================================================================

__device__ void applyRepairOperator(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int operator_id
) {
    bool makespan_bias = true;  // Always use makespan-aware insertion for this problem

    switch (operator_id) {
        case REPAIR_GREEDY:
            repairGreedy(sol, removed, travel_times, processing_times,
                         travel_pitch, makespan_bias);
            break;

        case REPAIR_REGRET2:
            repairRegretK(sol, removed, travel_times, processing_times,
                          travel_pitch, 2, makespan_bias);
            break;

        case REPAIR_REGRET3:
            repairRegretK(sol, removed, travel_times, processing_times,
                          travel_pitch, 3, makespan_bias);
            break;

        case REPAIR_REGRETM:
            repairRegretK(sol, removed, travel_times, processing_times,
                          travel_pitch, d_params.num_agents, makespan_bias);
            break;

        default:
            repairGreedy(sol, removed, travel_times, processing_times,
                         travel_pitch, makespan_bias);
            break;
    }

    // Apply cross-agent exchange after repair to find balanced pickup swaps
    applyCrossAgentExchange(sol, travel_times, processing_times, travel_pitch, 5);
}
