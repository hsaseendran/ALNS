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
                        // Different agents: pickup-only insertion on pick_agent
                        // Inventory check is valid (pick agent's inventory is independent)
                        new_pick_agent_completion = computeAgentCompletionWithInsertion(
                            sol, travel_times, processing_times, travel_pitch,
                            pick_agent, customer, -1, pick_pos, pickup_ready, nullptr, false);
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

    // Return whichever insertion is better (same-agent or cross-agent)
    // Cross-agent pickups are valid in VRP-RPD: any agent can pick up from any customer
    if (best_same.feasible && best_cross.feasible) {
        return (best_same.cost <= best_cross.cost) ? best_same : best_cross;
    }
    if (best_same.feasible) return best_same;
    return best_cross;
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
// Two-pass approach: handles cross-agent pickups (D on agent A, P on agent B)
// Pass 1: Compute all DROP times and pickup_ready values
// Pass 2: Recompute with correct pickup_ready for cross-agent PICKs
__device__ void updateCompletionTimes(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch
) {
    float pickup_ready[MAX_CUSTOMERS];

    // Initialize pickup_ready to 0 (will be set by DROP operations)
    for (int c = 0; c < d_params.num_customers; c++) {
        pickup_ready[c] = 0.0f;
    }

    // Pass 1: Walk all routes — DROPs write correct pickup_ready,
    //         PICKs use whatever pickup_ready is available (may be 0 for cross-agent)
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
                sol->dropoff_time[c] = time;
                sol->pickup_ready_time[c] = pickup_ready[c];
            } else {
                time = fmaxf(time, pickup_ready[c]);
                sol->pickup_actual_time[c] = time;
            }
            location = c + 1;
        }

        time += travel_times[location * travel_pitch + 0];
        sol->completion_times[agent] = time;
    }

    // Pass 2: Recompute with correct pickup_ready for all PICKs
    // (needed when a PICK is on an earlier agent than its DROP)
    float makespan = 0.0f;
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
                sol->dropoff_time[c] = time;
                sol->pickup_ready_time[c] = pickup_ready[c];
            } else {
                time = fmaxf(time, pickup_ready[c]);
                sol->pickup_actual_time[c] = time;
            }
            location = c + 1;
        }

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
// CUSTOMER RELOCATION HELPERS (same-agent constraint: D+P always together)
// ============================================================================

// Simulate a route with a customer's D+P removed, returning completion time
__device__ float simulateRouteWithCustomerRemoved(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int agent,
    int customer_to_remove,
    float* pickup_ready  // Caller-provided buffer [MAX_CUSTOMERS]
) {
    float time = 0.0f;
    int location = 0;
    int inventory = d_params.resources_per_agent;

    for (int i = 0; i < sol->route_lengths[agent]; i++) {
        int c = getCustomer(sol->route_ops[agent][i]);
        if (c == customer_to_remove) continue;  // Skip this customer's D+P
        int type = getOpType(sol->route_ops[agent][i]);

        time += travel_times[location * travel_pitch + (c + 1)];

        if (type == OP_DROP_OFF) {
            inventory--;
            pickup_ready[c] = time + processing_times[c];
        } else {
            time = fmaxf(time, pickup_ready[c]);
            inventory++;
        }
        location = c + 1;
    }

    // Return to depot
    time += travel_times[location * travel_pitch + 0];
    return time;
}

// Simulate a route with a new customer's D+P inserted at given virtual positions
// Returns completion time, or FLT_MAX if infeasible
__device__ float simulateRouteWithCustomerInserted(
    const Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int agent,        // Target agent (existing route)
    int customer,     // Customer to insert
    int d_pos,        // Virtual position for dropoff (0..route_len)
    int p_pos,        // Virtual position for pickup (d_pos+1..route_len+1)
    float* pickup_ready  // Caller-provided buffer [MAX_CUSTOMERS]
) {
    float time = 0.0f;
    int location = 0;
    int inventory = d_params.resources_per_agent;

    int route_len = sol->route_lengths[agent];
    int op_idx = 0;

    for (int vi = 0; vi < route_len + 2; vi++) {
        int c, type;

        if (vi == d_pos) {
            c = customer;
            type = OP_DROP_OFF;
        } else if (vi == p_pos) {
            c = customer;
            type = OP_PICK_UP;
        } else {
            OperationID op = sol->route_ops[agent][op_idx++];
            c = getCustomer(op);
            type = getOpType(op);
        }

        time += travel_times[location * travel_pitch + (c + 1)];

        if (type == OP_DROP_OFF) {
            if (inventory <= 0) return FLT_MAX;
            inventory--;
            pickup_ready[c] = time + processing_times[c];
        } else {
            time = fmaxf(time, pickup_ready[c]);
            if (inventory >= d_params.resources_per_agent) return FLT_MAX;
            inventory++;
        }

        location = c + 1;
    }

    // Return to depot
    time += travel_times[location * travel_pitch + 0];
    return time;
}

// ============================================================================
// CROSS-AGENT EXCHANGE LOCAL SEARCH (legacy pickup-swap helpers below - unused)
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

// Pickup repositioning local search (same-agent + cross-agent)
// Tries moving pickups to different positions on same or different agents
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
        int best_src_agent = -1;
        int best_tgt_agent = -1;
        int best_new_pos = -1;
        int best_old_pos = -1;

        float current_makespan = sol->makespan;

        // Try repositioning each pickup
        for (int c = 0; c < d_params.num_customers; c++) {
            int src_agent = sol->pickup_agent[c];
            if (src_agent < 0) continue;

            // Only consider pickups on bottleneck or near-bottleneck agents
            if (sol->completion_times[src_agent] < current_makespan - 100.0f) continue;

            int drop_agent = sol->dropoff_agent[c];
            int drop_pos = sol->dropoff_position[c];
            int curr_pick_pos = sol->pickup_position[c];
            int src_route_len = sol->route_lengths[src_agent];
            float pickup_ready = sol->pickup_ready_time[c];

            // === Same-agent repositioning ===
            {
                int virtual_route_len = src_route_len - 1;
                int min_new_pos = (src_agent == drop_agent) ? drop_pos + 1 : 0;

                for (int new_pos = min_new_pos; new_pos <= virtual_route_len; new_pos++) {
                    int actual_pos_in_orig = (new_pos >= curr_pick_pos) ? new_pos + 1 : new_pos;
                    if (actual_pos_in_orig == curr_pick_pos) continue;

                    float new_completion = computeCompletionWithPickupMoved(
                        sol, travel_times, processing_times, travel_pitch,
                        src_agent, c, curr_pick_pos, new_pos);

                    if (new_completion >= FLT_MAX * 0.5f) continue;

                    float new_makespan = new_completion;
                    for (int a = 0; a < d_params.num_agents; a++) {
                        if (a != src_agent) {
                            new_makespan = fmaxf(new_makespan, sol->completion_times[a]);
                        }
                    }

                    float improvement = current_makespan - new_makespan;
                    if (improvement > best_improvement) {
                        best_improvement = improvement;
                        best_customer = c;
                        best_src_agent = src_agent;
                        best_tgt_agent = src_agent;  // same agent
                        best_new_pos = new_pos;
                        best_old_pos = curr_pick_pos;
                    }
                }
            }

            // === Cross-agent repositioning: move pickup to a different agent ===
            for (int tgt = 0; tgt < d_params.num_agents; tgt++) {
                if (tgt == src_agent) continue;

                int tgt_route_len = sol->route_lengths[tgt];

                // Compute src_agent completion WITHOUT this pickup
                // Simulate route skipping curr_pick_pos
                float src_new_completion = 0.0f;
                {
                    float time = 0.0f;
                    int location = 0;
                    for (int i = 0; i < src_route_len; i++) {
                        if (i == curr_pick_pos) continue;
                        OperationID op = sol->route_ops[src_agent][i];
                        int oc = getCustomer(op);
                        int otype = getOpType(op);
                        time += travel_times[location * travel_pitch + (oc + 1)];
                        if (otype == OP_PICK_UP) {
                            time = fmaxf(time, sol->pickup_ready_time[oc]);
                        }
                        location = oc + 1;
                    }
                    time += travel_times[location * travel_pitch + 0];
                    src_new_completion = time;
                }

                // Try each position on target agent
                int start_pos = (tgt == drop_agent) ? drop_pos + 1 : 0;
                for (int pp = start_pos; pp <= tgt_route_len; pp++) {
                    // Evaluate target agent with pickup inserted
                    float tgt_new_completion = computeAgentCompletionWithInsertion(
                        sol, travel_times, processing_times, travel_pitch,
                        tgt, c, -1, pp, pickup_ready, nullptr, false);

                    if (tgt_new_completion >= FLT_MAX * 0.5f) continue;

                    // Compute new makespan
                    float new_makespan = 0.0f;
                    for (int a = 0; a < d_params.num_agents; a++) {
                        float comp;
                        if (a == src_agent) comp = src_new_completion;
                        else if (a == tgt) comp = tgt_new_completion;
                        else comp = sol->completion_times[a];
                        new_makespan = fmaxf(new_makespan, comp);
                    }

                    float improvement = current_makespan - new_makespan;
                    if (improvement > best_improvement) {
                        best_improvement = improvement;
                        best_customer = c;
                        best_src_agent = src_agent;
                        best_tgt_agent = tgt;
                        best_new_pos = pp;
                        best_old_pos = curr_pick_pos;
                    }
                }
            }
        }

        // Apply best improvement if found
        if (best_customer >= 0 && best_improvement > 0.001f) {
            // Remove pickup from source agent
            for (int i = best_old_pos; i < sol->route_lengths[best_src_agent] - 1; i++) {
                sol->route_ops[best_src_agent][i] = sol->route_ops[best_src_agent][i + 1];
            }
            sol->route_lengths[best_src_agent]--;

            // Update positions for shifted operations on source agent
            for (int c2 = 0; c2 < d_params.num_customers; c2++) {
                if (sol->dropoff_agent[c2] == best_src_agent && sol->dropoff_position[c2] > best_old_pos)
                    sol->dropoff_position[c2]--;
                if (sol->pickup_agent[c2] == best_src_agent && sol->pickup_position[c2] > best_old_pos)
                    sol->pickup_position[c2]--;
            }

            // Insert pickup at new position on target agent
            for (int i = sol->route_lengths[best_tgt_agent]; i > best_new_pos; i--) {
                sol->route_ops[best_tgt_agent][i] = sol->route_ops[best_tgt_agent][i - 1];
            }
            sol->route_ops[best_tgt_agent][best_new_pos] =
                makeOperationID(best_customer, OP_PICK_UP, best_tgt_agent);
            sol->route_lengths[best_tgt_agent]++;

            // Update positions for shifted operations on target agent
            for (int c2 = 0; c2 < d_params.num_customers; c2++) {
                if (sol->dropoff_agent[c2] == best_tgt_agent && sol->dropoff_position[c2] >= best_new_pos)
                    sol->dropoff_position[c2]++;
                if (sol->pickup_agent[c2] == best_tgt_agent && sol->pickup_position[c2] >= best_new_pos)
                    sol->pickup_position[c2]++;
            }
            sol->pickup_agent[best_customer] = best_tgt_agent;
            sol->pickup_position[best_customer] = best_new_pos;

            updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);
        } else {
            break;  // No improvement
        }
    }
}

// Cross-agent customer relocation local search
// Moves entire customers (D+P) from bottleneck agent to lighter agents
// Handles case where D and P may already be on different agents
__device__ void applyCrossAgentExchange(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int max_iterations
) {
    float pickup_ready[MAX_CUSTOMERS];

    for (int iter = 0; iter < max_iterations; iter++) {
        // Find bottleneck agent (highest completion time)
        int bottleneck = 0;
        for (int a = 1; a < d_params.num_agents; a++) {
            if (sol->completion_times[a] > sol->completion_times[bottleneck])
                bottleneck = a;
        }

        float current_makespan = sol->makespan;
        float best_improvement = 0.0f;
        int best_customer = -1;
        int best_target = -1;
        int best_d_pos = -1, best_p_pos = -1;

        // Try relocating each customer that has ANY operation on bottleneck
        for (int c = 0; c < d_params.num_customers; c++) {
            if (sol->dropoff_agent[c] != bottleneck && sol->pickup_agent[c] != bottleneck) continue;

            // Compute residual completion for bottleneck without this customer
            float residual_comp = simulateRouteWithCustomerRemoved(
                sol, travel_times, processing_times, travel_pitch,
                bottleneck, c, pickup_ready);

            // Try inserting on each other agent
            for (int target = 0; target < d_params.num_agents; target++) {
                if (target == bottleneck) continue;

                int target_len = sol->route_lengths[target];

                // Try all valid (d_pos, p_pos) insertion positions
                for (int d = 0; d <= target_len; d++) {
                    for (int p = d + 1; p <= target_len + 1; p++) {
                        float target_comp = simulateRouteWithCustomerInserted(
                            sol, travel_times, processing_times, travel_pitch,
                            target, c, d, p, pickup_ready);

                        if (target_comp >= FLT_MAX * 0.5f) continue;

                        // Compute new makespan
                        float new_ms = fmaxf(residual_comp, target_comp);
                        for (int a = 0; a < d_params.num_agents; a++) {
                            if (a != bottleneck && a != target)
                                new_ms = fmaxf(new_ms, sol->completion_times[a]);
                        }

                        float improvement = current_makespan - new_ms;
                        if (improvement > best_improvement) {
                            best_improvement = improvement;
                            best_customer = c;
                            best_target = target;
                            best_d_pos = d;
                            best_p_pos = p;
                        }
                    }
                }
            }
        }

        // Apply best relocation if improving
        if (best_customer >= 0 && best_improvement > 0.001f) {
            int old_drop_agent = sol->dropoff_agent[best_customer];
            int old_pick_agent = sol->pickup_agent[best_customer];

            // Remove customer's operations from current agents
            if (old_drop_agent == old_pick_agent) {
                int new_len = 0;
                for (int i = 0; i < sol->route_lengths[old_drop_agent]; i++) {
                    if (getCustomer(sol->route_ops[old_drop_agent][i]) != best_customer)
                        sol->route_ops[old_drop_agent][new_len++] = sol->route_ops[old_drop_agent][i];
                }
                sol->route_lengths[old_drop_agent] = new_len;
            } else {
                // Remove DROP from drop agent
                int new_len = 0;
                for (int i = 0; i < sol->route_lengths[old_drop_agent]; i++) {
                    OperationID op = sol->route_ops[old_drop_agent][i];
                    if (getCustomer(op) == best_customer && getOpType(op) == OP_DROP_OFF) continue;
                    sol->route_ops[old_drop_agent][new_len++] = op;
                }
                sol->route_lengths[old_drop_agent] = new_len;
                // Remove PICK from pick agent
                new_len = 0;
                for (int i = 0; i < sol->route_lengths[old_pick_agent]; i++) {
                    OperationID op = sol->route_ops[old_pick_agent][i];
                    if (getCustomer(op) == best_customer && getOpType(op) == OP_PICK_UP) continue;
                    sol->route_ops[old_pick_agent][new_len++] = op;
                }
                sol->route_lengths[old_pick_agent] = new_len;
            }

            // Insert customer's D+P on target agent at best positions
            int target_len = sol->route_lengths[best_target];
            OperationID temp[MAX_ROUTE_LENGTH];
            for (int i = 0; i < target_len; i++)
                temp[i] = sol->route_ops[best_target][i];

            int new_target_len = 0;
            int op_idx = 0;
            for (int vi = 0; vi < target_len + 2; vi++) {
                if (vi == best_d_pos) {
                    sol->route_ops[best_target][new_target_len++] =
                        makeOperationID(best_customer, OP_DROP_OFF, best_target);
                } else if (vi == best_p_pos) {
                    sol->route_ops[best_target][new_target_len++] =
                        makeOperationID(best_customer, OP_PICK_UP, best_target);
                } else {
                    sol->route_ops[best_target][new_target_len++] = temp[op_idx++];
                }
            }
            sol->route_lengths[best_target] = new_target_len;

            // Update agent tracking
            sol->dropoff_agent[best_customer] = best_target;
            sol->pickup_agent[best_customer] = best_target;

            // Recompute position tracking for all affected agents
            int agents_to_update[3];
            int num_update = 0;
            agents_to_update[num_update++] = old_drop_agent;
            if (old_pick_agent != old_drop_agent) agents_to_update[num_update++] = old_pick_agent;
            if (best_target != old_drop_agent && best_target != old_pick_agent)
                agents_to_update[num_update++] = best_target;

            for (int ai = 0; ai < num_update; ai++) {
                int ag = agents_to_update[ai];
                for (int i = 0; i < sol->route_lengths[ag]; i++) {
                    int cc = getCustomer(sol->route_ops[ag][i]);
                    if (getOpType(sol->route_ops[ag][i]) == OP_DROP_OFF)
                        sol->dropoff_position[cc] = i;
                    else
                        sol->pickup_position[cc] = i;
                }
            }

            updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);
        } else {
            break;  // No improvement found
        }
    }
}

// ============================================================================
// PARALLEL LOCAL SEARCH OPERATORS (all threads participate)
// ============================================================================

// Parallel cross-agent customer relocation (supports cross-agent D/P)
// Moves entire customers (D+P) from bottleneck agent to lighter agents
// Handles case where D and P may already be on different agents
// shared_pickup_ready: [MAX_CUSTOMERS] floats - reused as int* for bottleneck customer list
// shared_data: [5 * BLOCK_SIZE] floats for reduction arrays
__device__ void applyCrossAgentExchangeParallel(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int max_iterations,
    int tid,
    int num_threads,
    float* shared_pickup_ready,
    float* shared_data
) {
    // Reuse pickup_ready area for bottleneck customer list
    int* bottleneck_customers = reinterpret_cast<int*>(shared_pickup_ready);

    // Reduction arrays in shared_data
    float* s_improvement = shared_data;
    int* s_customer = reinterpret_cast<int*>(shared_data + BLOCK_SIZE);
    int* s_target = reinterpret_cast<int*>(shared_data + 2 * BLOCK_SIZE);
    int* s_d_pos = reinterpret_cast<int*>(shared_data + 3 * BLOCK_SIZE);
    int* s_p_pos = reinterpret_cast<int*>(shared_data + 4 * BLOCK_SIZE);

    __shared__ int s_bottleneck;
    __shared__ int s_num_bn_cust;
    __shared__ float s_ms_before;
    __shared__ int s_found;

    for (int iter = 0; iter < max_iterations; iter++) {
        // Thread 0: find bottleneck agent and enumerate customers with ANY op on it
        if (tid == 0) {
            s_bottleneck = 0;
            for (int a = 1; a < d_params.num_agents; a++) {
                if (sol->completion_times[a] > sol->completion_times[s_bottleneck])
                    s_bottleneck = a;
            }
            s_ms_before = sol->makespan;

            int count = 0;
            for (int c = 0; c < d_params.num_customers; c++) {
                // Customer has DROP or PICK on bottleneck agent
                if (sol->dropoff_agent[c] == s_bottleneck ||
                    sol->pickup_agent[c] == s_bottleneck)
                    bottleneck_customers[count++] = c;
            }
            s_num_bn_cust = count;
            s_found = 0;
        }
        __syncthreads();

        if (s_num_bn_cust == 0) break;

        // Each thread evaluates different (customer, target_agent) pairs
        float my_best_impr = 0.0f;
        int my_best_cust = -1, my_best_tgt = -1;
        int my_best_d = -1, my_best_p = -1;

        // Thread-local pickup_ready buffer (spills to local memory, ~4KB)
        float pr[MAX_CUSTOMERS];

        int num_targets = d_params.num_agents - 1;
        int total_pairs = s_num_bn_cust * num_targets;

        for (int pair_idx = tid; pair_idx < total_pairs; pair_idx += num_threads) {
            int ci = pair_idx / num_targets;
            int ti = pair_idx % num_targets;

            int c = bottleneck_customers[ci];
            int target = (ti < s_bottleneck) ? ti : ti + 1;

            int cur_drop_agent = sol->dropoff_agent[c];
            int cur_pick_agent = sol->pickup_agent[c];

            // Skip if target is already where both D and P are
            if (target == cur_drop_agent && target == cur_pick_agent) continue;

            // Compute completion for affected agents WITHOUT this customer's operations
            // We need residual for:
            // - cur_drop_agent (without the DROP)
            // - cur_pick_agent (without the PICK, if different from drop agent)
            // - target agent (without any ops of this customer, if it happens to have some)

            float residual_drop_agent = FLT_MAX;
            float residual_pick_agent = FLT_MAX;

            // Simulate drop agent without this customer
            residual_drop_agent = simulateRouteWithCustomerRemoved(
                sol, travel_times, processing_times, travel_pitch,
                cur_drop_agent, c, pr);

            if (cur_pick_agent != cur_drop_agent) {
                // Also simulate pick agent without this customer's pickup
                float time = 0.0f;
                int location = 0;
                int pick_route_len = sol->route_lengths[cur_pick_agent];
                int pick_pos = sol->pickup_position[c];
                for (int i = 0; i < pick_route_len; i++) {
                    if (i == pick_pos) continue;
                    OperationID op = sol->route_ops[cur_pick_agent][i];
                    int oc = getCustomer(op);
                    int otype = getOpType(op);
                    time += travel_times[location * travel_pitch + (oc + 1)];
                    if (otype == OP_PICK_UP) {
                        time = fmaxf(time, sol->pickup_ready_time[oc]);
                    }
                    location = oc + 1;
                }
                time += travel_times[location * travel_pitch + 0];
                residual_pick_agent = time;
            } else {
                residual_pick_agent = residual_drop_agent;
            }

            int target_len = sol->route_lengths[target];

            // Try all valid (d_pos, p_pos) insertion positions on target
            for (int d = 0; d <= target_len; d++) {
                for (int p = d + 1; p <= target_len + 1; p++) {
                    // Limit p to within 10 of d, plus route end
                    if (p > d + 10 && p < target_len + 1) continue;

                    float tgt_comp = simulateRouteWithCustomerInserted(
                        sol, travel_times, processing_times, travel_pitch,
                        target, c, d, p, pr);

                    if (tgt_comp >= FLT_MAX * 0.5f) continue;

                    // Compute new makespan
                    float new_ms = tgt_comp;
                    for (int a = 0; a < d_params.num_agents; a++) {
                        float comp;
                        if (a == cur_drop_agent) comp = residual_drop_agent;
                        else if (a == cur_pick_agent && cur_pick_agent != cur_drop_agent)
                            comp = residual_pick_agent;
                        else if (a == target) comp = tgt_comp;
                        else comp = sol->completion_times[a];
                        new_ms = fmaxf(new_ms, comp);
                    }

                    float impr = s_ms_before - new_ms;
                    if (impr > my_best_impr) {
                        my_best_impr = impr;
                        my_best_cust = c;
                        my_best_tgt = target;
                        my_best_d = d;
                        my_best_p = p;
                    }
                }
            }
        }

        // Write per-thread results to shared memory
        s_improvement[tid] = my_best_impr;
        s_customer[tid] = my_best_cust;
        s_target[tid] = my_best_tgt;
        s_d_pos[tid] = my_best_d;
        s_p_pos[tid] = my_best_p;
        __syncthreads();

        // Tree reduction to find global best across all threads
        for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_improvement[tid + stride] > s_improvement[tid]) {
                    s_improvement[tid] = s_improvement[tid + stride];
                    s_customer[tid] = s_customer[tid + stride];
                    s_target[tid] = s_target[tid + stride];
                    s_d_pos[tid] = s_d_pos[tid + stride];
                    s_p_pos[tid] = s_p_pos[tid + stride];
                }
            }
            __syncthreads();
        }

        // Thread 0: apply best relocation if improving
        if (tid == 0) {
            if (s_customer[0] >= 0 && s_improvement[0] > 0.001f) {
                s_found = 1;
                int best_customer = s_customer[0];
                int best_target = s_target[0];
                int best_d_pos = s_d_pos[0];
                int best_p_pos = s_p_pos[0];

                int old_drop_agent = sol->dropoff_agent[best_customer];
                int old_pick_agent = sol->pickup_agent[best_customer];

                // Remove customer's operations from their current agents
                if (old_drop_agent == old_pick_agent) {
                    // Both on same agent: remove all ops of this customer
                    int new_len = 0;
                    for (int i = 0; i < sol->route_lengths[old_drop_agent]; i++) {
                        if (getCustomer(sol->route_ops[old_drop_agent][i]) != best_customer)
                            sol->route_ops[old_drop_agent][new_len++] = sol->route_ops[old_drop_agent][i];
                    }
                    sol->route_lengths[old_drop_agent] = new_len;
                } else {
                    // D and P on different agents: remove each separately
                    int new_len = 0;
                    for (int i = 0; i < sol->route_lengths[old_drop_agent]; i++) {
                        OperationID op = sol->route_ops[old_drop_agent][i];
                        if (getCustomer(op) == best_customer && getOpType(op) == OP_DROP_OFF)
                            continue;
                        sol->route_ops[old_drop_agent][new_len++] = op;
                    }
                    sol->route_lengths[old_drop_agent] = new_len;

                    new_len = 0;
                    for (int i = 0; i < sol->route_lengths[old_pick_agent]; i++) {
                        OperationID op = sol->route_ops[old_pick_agent][i];
                        if (getCustomer(op) == best_customer && getOpType(op) == OP_PICK_UP)
                            continue;
                        sol->route_ops[old_pick_agent][new_len++] = op;
                    }
                    sol->route_lengths[old_pick_agent] = new_len;
                }

                // Insert D+P on target agent
                int tgt_len = sol->route_lengths[best_target];
                OperationID temp[MAX_ROUTE_LENGTH];
                for (int i = 0; i < tgt_len; i++)
                    temp[i] = sol->route_ops[best_target][i];

                int new_tgt_len = 0;
                int op_idx = 0;
                for (int vi = 0; vi < tgt_len + 2; vi++) {
                    if (vi == best_d_pos)
                        sol->route_ops[best_target][new_tgt_len++] =
                            makeOperationID(best_customer, OP_DROP_OFF, best_target);
                    else if (vi == best_p_pos)
                        sol->route_ops[best_target][new_tgt_len++] =
                            makeOperationID(best_customer, OP_PICK_UP, best_target);
                    else
                        sol->route_ops[best_target][new_tgt_len++] = temp[op_idx++];
                }
                sol->route_lengths[best_target] = new_tgt_len;

                // Update agent tracking
                sol->dropoff_agent[best_customer] = best_target;
                sol->pickup_agent[best_customer] = best_target;

                // Recompute position tracking for ALL affected agents
                int agents_to_update[3];
                int num_update = 0;
                agents_to_update[num_update++] = old_drop_agent;
                if (old_pick_agent != old_drop_agent)
                    agents_to_update[num_update++] = old_pick_agent;
                if (best_target != old_drop_agent && best_target != old_pick_agent)
                    agents_to_update[num_update++] = best_target;

                for (int ai = 0; ai < num_update; ai++) {
                    int ag = agents_to_update[ai];
                    for (int i = 0; i < sol->route_lengths[ag]; i++) {
                        int cc = getCustomer(sol->route_ops[ag][i]);
                        if (getOpType(sol->route_ops[ag][i]) == OP_DROP_OFF)
                            sol->dropoff_position[cc] = i;
                        else
                            sol->pickup_position[cc] = i;
                    }
                }

                updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);
            }
        }
        __syncthreads();

        if (!s_found) break;
    }
}

// Parallel pickup repositioning local search (same-agent + cross-agent)
// Distributes (customer, target_agent) evaluation across all threads
// shared_data: [4 * BLOCK_SIZE] floats for reduction arrays
__device__ void applyPickupRepositioningParallel(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int max_iterations,
    int tid,
    int num_threads,
    float* shared_data
) {
    float* s_improvement = shared_data;
    int* s_customer = reinterpret_cast<int*>(shared_data + BLOCK_SIZE);
    int* s_new_pos = reinterpret_cast<int*>(shared_data + 2 * BLOCK_SIZE);
    int* s_tgt_agent = reinterpret_cast<int*>(shared_data + 3 * BLOCK_SIZE);

    __shared__ float s_pr_ms_before;
    __shared__ int s_pr_found;

    for (int iter = 0; iter < max_iterations; iter++) {
        if (tid == 0) {
            s_pr_ms_before = sol->makespan;
            s_pr_found = 0;
        }
        __syncthreads();

        float my_best_impr = 0.0f;
        int my_best_cust = -1;
        int my_best_pos = -1;
        int my_best_tgt = -1;

        // Distribute (customer, target_agent) pairs across threads
        int total_pairs = d_params.num_customers * d_params.num_agents;
        for (int idx = tid; idx < total_pairs; idx += num_threads) {
            int c = idx / d_params.num_agents;
            int tgt = idx % d_params.num_agents;

            int src_agent = sol->pickup_agent[c];
            if (src_agent < 0) continue;

            // Only consider pickups on agents near bottleneck
            if (sol->completion_times[src_agent] < s_pr_ms_before - 100.0f) continue;

            int drop_agent = sol->dropoff_agent[c];
            int drop_pos = sol->dropoff_position[c];
            int curr_pick_pos = sol->pickup_position[c];
            float pickup_ready = sol->pickup_ready_time[c];

            if (tgt == src_agent) {
                // === Same-agent repositioning ===
                int route_len = sol->route_lengths[src_agent];
                int virtual_route_len = route_len - 1;
                int min_new_pos = (src_agent == drop_agent) ? drop_pos + 1 : 0;

                for (int new_pos = min_new_pos; new_pos <= virtual_route_len; new_pos++) {
                    int actual_pos = (new_pos >= curr_pick_pos) ? new_pos + 1 : new_pos;
                    if (actual_pos == curr_pick_pos) continue;

                    float new_completion = computeCompletionWithPickupMoved(
                        sol, travel_times, processing_times, travel_pitch,
                        src_agent, c, curr_pick_pos, new_pos);

                    if (new_completion >= FLT_MAX * 0.5f) continue;

                    float new_makespan = new_completion;
                    for (int a = 0; a < d_params.num_agents; a++) {
                        if (a != src_agent)
                            new_makespan = fmaxf(new_makespan, sol->completion_times[a]);
                    }

                    float impr = s_pr_ms_before - new_makespan;
                    if (impr > my_best_impr) {
                        my_best_impr = impr;
                        my_best_cust = c;
                        my_best_pos = new_pos;
                        my_best_tgt = src_agent;  // same agent
                    }
                }
            } else {
                // === Cross-agent repositioning ===
                int src_route_len = sol->route_lengths[src_agent];
                int tgt_route_len = sol->route_lengths[tgt];

                // Compute src_agent completion WITHOUT this pickup
                float src_new_completion = 0.0f;
                {
                    float time = 0.0f;
                    int location = 0;
                    for (int i = 0; i < src_route_len; i++) {
                        if (i == curr_pick_pos) continue;
                        OperationID op = sol->route_ops[src_agent][i];
                        int oc = getCustomer(op);
                        int otype = getOpType(op);
                        time += travel_times[location * travel_pitch + (oc + 1)];
                        if (otype == OP_PICK_UP) {
                            time = fmaxf(time, sol->pickup_ready_time[oc]);
                        }
                        location = oc + 1;
                    }
                    time += travel_times[location * travel_pitch + 0];
                    src_new_completion = time;
                }

                // Try each position on target agent
                int start_pos = (tgt == drop_agent) ? drop_pos + 1 : 0;
                for (int pp = start_pos; pp <= tgt_route_len; pp++) {
                    float tgt_new_completion = computeAgentCompletionWithInsertion(
                        sol, travel_times, processing_times, travel_pitch,
                        tgt, c, -1, pp, pickup_ready, nullptr, false);


                    if (tgt_new_completion >= FLT_MAX * 0.5f) continue;

                    float new_makespan = 0.0f;
                    for (int a = 0; a < d_params.num_agents; a++) {
                        float comp;
                        if (a == src_agent) comp = src_new_completion;
                        else if (a == tgt) comp = tgt_new_completion;
                        else comp = sol->completion_times[a];
                        new_makespan = fmaxf(new_makespan, comp);
                    }

                    float impr = s_pr_ms_before - new_makespan;
                    if (impr > my_best_impr) {
                        my_best_impr = impr;
                        my_best_cust = c;
                        my_best_pos = pp;
                        my_best_tgt = tgt;
                    }
                }
            }
        }

        // Store and reduce
        s_improvement[tid] = my_best_impr;
        s_customer[tid] = my_best_cust;
        s_new_pos[tid] = my_best_pos;
        s_tgt_agent[tid] = my_best_tgt;
        __syncthreads();

        for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_improvement[tid + stride] > s_improvement[tid]) {
                    s_improvement[tid] = s_improvement[tid + stride];
                    s_customer[tid] = s_customer[tid + stride];
                    s_new_pos[tid] = s_new_pos[tid + stride];
                    s_tgt_agent[tid] = s_tgt_agent[tid + stride];
                }
            }
            __syncthreads();
        }

        // Thread 0: apply best repositioning
        if (tid == 0) {
            if (s_customer[0] >= 0 && s_improvement[0] > 0.001f) {
                s_pr_found = 1;
                int best_customer = s_customer[0];
                int best_new_pos = s_new_pos[0];
                int best_tgt_agent = s_tgt_agent[0];
                int src_agent = sol->pickup_agent[best_customer];
                int old_pos = sol->pickup_position[best_customer];

                // Remove pickup from source agent
                for (int i = old_pos; i < sol->route_lengths[src_agent] - 1; i++)
                    sol->route_ops[src_agent][i] = sol->route_ops[src_agent][i + 1];
                sol->route_lengths[src_agent]--;

                for (int cc = 0; cc < d_params.num_customers; cc++) {
                    if (sol->dropoff_agent[cc] == src_agent && sol->dropoff_position[cc] > old_pos)
                        sol->dropoff_position[cc]--;
                    if (sol->pickup_agent[cc] == src_agent && sol->pickup_position[cc] > old_pos)
                        sol->pickup_position[cc]--;
                }

                // Insert at new position on target agent
                for (int i = sol->route_lengths[best_tgt_agent]; i > best_new_pos; i--)
                    sol->route_ops[best_tgt_agent][i] = sol->route_ops[best_tgt_agent][i - 1];
                sol->route_ops[best_tgt_agent][best_new_pos] =
                    makeOperationID(best_customer, OP_PICK_UP, best_tgt_agent);
                sol->route_lengths[best_tgt_agent]++;

                for (int cc = 0; cc < d_params.num_customers; cc++) {
                    if (sol->dropoff_agent[cc] == best_tgt_agent && sol->dropoff_position[cc] >= best_new_pos)
                        sol->dropoff_position[cc]++;
                    if (sol->pickup_agent[cc] == best_tgt_agent && sol->pickup_position[cc] >= best_new_pos)
                        sol->pickup_position[cc]++;
                }
                sol->pickup_agent[best_customer] = best_tgt_agent;
                sol->pickup_position[best_customer] = best_new_pos;

                updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);
            }
        }
        __syncthreads();

        if (!s_pr_found) break;
    }
}

// Drop-only repositioning: Move just the DROP to a different agent
// This creates asymmetry needed for cross-agent pickups to be feasible
// When DROP moves from A to B:
//   - Agent A now has fewer DROPs than PICKs (can't happen on valid route)
//   - Agent B now has more DROPs than PICKs (creates room for cross-agent pickup)
// So we must move DROP and PICK together, but to DIFFERENT target agents:
//   - Move DROP from A to B
//   - Move PICK from A to C (or keep on A)
// This is complex. Simpler approach: move DROP to target, then PICK follows naturally
// via applyPickupRepositioningParallel which can now find feasible cross-agent positions.
//
// Actually, the constraint is: each route must have equal DROPs and PICKs for inventory
// to return to K at the end. So we CAN'T just move the DROP without the PICK.
//
// The only way to enable cross-agent is to insert D and P on different agents FROM THE START.
// This requires modifying the REPAIR phase to allow asymmetric insertion.
//
// New approach: In repair, when inserting customer c:
//   1. Find best (agent_d, pos_d) for DROP
//   2. Insert DROP there, decrementing agent_d's inventory at that point
//   3. Find best (agent_p, pos_p) for PICK across ALL agents
//      - If agent_p == agent_d and pos_p > pos_d, feasible (same-agent)
//      - If agent_p != agent_d, feasible only if agent_p has inventory < K at pos_p
//   4. The key insight: after inserting DROP on agent_d, agent_d's inventory profile changes.
//      Before pos_d: unchanged. At and after pos_d: -1 from current.
//      So agent_d now has room for an extra PICK from pos_d onwards!
//
// This means cross-agent PICK should target the SAME agent as DROP, just at a different position.
// But that's same-agent, not cross-agent.
//
// For TRUE cross-agent (PICK on different agent), that agent needs pre-existing asymmetry.
// Pre-existing asymmetry can only come from earlier cross-agent moves.
// It's a chicken-and-egg problem.
//
// Solution: Use destroy-repair with regret-based insertion that considers cross-agent.
// Or, modify initial solution to build asymmetric routes.
//
// For now, skip DROP repositioning as it doesn't help directly.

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

// Makespan-aware insertion with cross-agent pickup support
// Tries all (drop_agent, drop_pos, pick_agent, pick_pos) combinations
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

    // Track best insertion found
    float best_new_makespan = FLT_MAX;
    int best_da = 0;
    int best_dp = 0;
    int best_pa = 0;
    int best_pp = 1;

    // Try each drop agent
    for (int da = 0; da < num_agents; da++) {
        int drop_route_len = sol->route_lengths[da];

        // Try each drop position
        for (int dp = 0; dp <= drop_route_len; dp++) {
            // Quick feasibility: check inventory at drop position
            float drop_feas = computeDropInsertionCost(
                sol, travel_times, travel_pitch, da, dp, customer);
            if (drop_feas >= FLT_MAX * 0.5f) continue;

            // Compute drop agent completion and drop time
            float drop_time_out = 0.0f;
            float new_drop_completion = computeAgentCompletionWithInsertion(
                sol, travel_times, processing_times, travel_pitch,
                da, customer, dp, -1, 0.0f, &drop_time_out, false);
            if (new_drop_completion >= FLT_MAX * 0.5f) continue;

            float pickup_ready = drop_time_out + processing_times[customer];

            // Try each pickup agent
            for (int pa = 0; pa < num_agents; pa++) {
                int pick_route_len = sol->route_lengths[pa];
                int extra = (pa == da) ? 1 : 0;
                int start_pos = (pa == da) ? dp + 1 : 0;
                int end_pos = pick_route_len + extra;

                for (int pp = start_pos; pp <= end_pos; pp++) {
                    // Skip some middle positions if route is very long (>20)
                    // Keep pruning light to ensure good cross-agent positions are found
                    if (pa == da && end_pos > 20 && pp > dp + 6 && pp < end_pos - 3) continue;
                    // No pruning for cross-agent - always evaluate all positions
                    // if (pa != da && end_pos > 20 && pp > 6 && pp < end_pos - 3) continue;

                    float new_pick_completion;
                    if (pa == da) {
                        // Same agent: evaluate with both D and P
                        new_pick_completion = computeAgentCompletionWithInsertion(
                            sol, travel_times, processing_times, travel_pitch,
                            da, customer, dp, pp, pickup_ready, nullptr, false);
                    } else {
                        // Cross-agent: evaluate pickup only on pick agent
                        new_pick_completion = computeAgentCompletionWithInsertion(
                            sol, travel_times, processing_times, travel_pitch,
                            pa, customer, -1, pp, pickup_ready, nullptr, false);
                    }
                    if (new_pick_completion >= FLT_MAX * 0.5f) continue;

                    // Compute new makespan
                    float new_makespan = 0.0f;
                    for (int a = 0; a < num_agents; a++) {
                        float comp;
                        if (a == da && a == pa) {
                            comp = new_pick_completion;  // includes both
                        } else if (a == da) {
                            comp = new_drop_completion;
                        } else if (a == pa) {
                            comp = new_pick_completion;
                        } else {
                            comp = sol->completion_times[a];
                        }
                        new_makespan = fmaxf(new_makespan, comp);
                    }

                    if (new_makespan < best_new_makespan) {
                        best_new_makespan = new_makespan;
                        best_da = da;
                        best_dp = dp;
                        best_pa = pa;
                        best_pp = pp;
                    }
                }
            }
        }
    }

    *out_drop_agent = best_da;
    *out_drop_pos = best_dp;
    *out_pick_agent = best_pa;
    *out_pick_pos = best_pp;
}

// Fast nearest insertion: finds cheapest drop position, then best pickup across ALL agents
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

    float best_drop_cost = FLT_MAX;
    int best_drop_agent = 0;
    int best_drop_pos = 0;

    // Find minimum completion for load balancing reference
    float min_completion = FLT_MAX;
    for (int a = 0; a < num_agents; a++) {
        min_completion = fminf(min_completion, sol->completion_times[a]);
    }

    // Step 1: Find best drop position across all agents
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

            if (total_cost < best_drop_cost) {
                best_drop_cost = total_cost;
                best_drop_agent = agent;
                best_drop_pos = dp;
            }
        }
    }

    // Step 2: Estimate drop time for pickup_ready calculation
    float drop_time = estimateDropTime(sol, travel_times, travel_pitch,
                                        best_drop_agent, best_drop_pos, customer);
    float pickup_ready = drop_time + processing_times[customer];

    // Step 3: Find best pickup position across ALL agents
    float best_pick_cost = FLT_MAX;
    int best_pick_agent = best_drop_agent;
    int best_pick_pos = best_drop_pos + 1;  // default: same agent after drop

    for (int pa = 0; pa < num_agents; pa++) {
        int route_len = sol->route_lengths[pa];
        float completion = sol->completion_times[pa];

        // For same agent as drop: account for the extra position from drop insertion
        int extra = (pa == best_drop_agent) ? 1 : 0;
        int start_pos = (pa == best_drop_agent) ? best_drop_pos + 1 : 0;

        // Pickup makespan penalty: prefer agents with more slack
        float pick_gap = completion - min_completion;
        float pick_penalty = pick_gap * 0.2f;
        if (completion >= current_makespan - 10.0f) {
            pick_penalty += 50.0f;  // lighter penalty for pickup than drop
        }

        // Track inventory at each position to check feasibility
        // For same-agent: the DROP we're inserting decrements inventory
        // For cross-agent: we're only inserting a PICK, need inventory < K at that position
        int inventory_at_pos[MAX_ROUTE_LENGTH + 2];
        int inv = d_params.resources_per_agent;
        inventory_at_pos[0] = inv;
        for (int i = 0; i < route_len; i++) {
            OperationID op = sol->route_ops[pa][i];
            if (getOpType(op) == OP_DROP_OFF) inv--;
            else inv++;
            inventory_at_pos[i + 1] = inv;
        }
        inventory_at_pos[route_len + 1] = inv;  // after all ops

        for (int pp = start_pos; pp <= route_len + extra; pp++) {
            // Check inventory feasibility at this specific position
            int inv_at_insert;
            if (pa == best_drop_agent) {
                // Same agent: we've already inserted DROP at best_drop_pos
                // Positions before drop: same as original
                // Position at drop: inventory decremented
                // Positions after drop: inventory decremented by 1 from original
                if (pp <= best_drop_pos) {
                    // Shouldn't happen (start_pos = drop_pos + 1)
                    continue;
                } else {
                    // After drop insertion, inventory is original - 1
                    int orig_pos = pp - 1;  // position in original route
                    if (orig_pos <= route_len) {
                        inv_at_insert = inventory_at_pos[orig_pos] - 1;  // -1 for the DROP we inserted
                    } else {
                        inv_at_insert = inventory_at_pos[route_len] - 1;
                    }
                }
            } else {
                // Cross-agent: just check inventory at this position in original route
                if (pp <= route_len) {
                    inv_at_insert = inventory_at_pos[pp];
                } else {
                    inv_at_insert = inventory_at_pos[route_len];
                }
            }

            // Pickup needs inventory < K (room to increment)
            if (inv_at_insert >= d_params.resources_per_agent) {
                continue;  // Can't insert pickup here
            }
            // Compute travel delta for pickup insertion
            int pick_pred, pick_succ;
            if (pa == best_drop_agent) {
                // Same agent: account for the inserted drop operation
                // Virtual route: [0..drop_pos-1] DROP [drop_pos..route_len-1]
                if (pp == best_drop_pos + 1) {
                    // Pick right after drop
                    pick_pred = cust_loc;  // predecessor is the drop we just inserted
                    pick_succ = (best_drop_pos < route_len) ?
                        getCustomer(sol->route_ops[pa][best_drop_pos]) + 1 : 0;
                } else if (pp <= best_drop_pos) {
                    // Not reachable (start_pos = drop_pos + 1 for same agent)
                    continue;
                } else {
                    // After drop: positions shifted by 1
                    int orig_idx = pp - 1;  // original route index (before drop insertion)
                    pick_pred = (orig_idx > 0 && orig_idx - 1 < route_len) ?
                        getCustomer(sol->route_ops[pa][orig_idx - 1]) + 1 :
                        ((orig_idx == best_drop_pos + 1) ? cust_loc :
                        ((orig_idx > 0) ? getCustomer(sol->route_ops[pa][orig_idx - 1]) + 1 : 0));
                    pick_succ = (orig_idx < route_len) ?
                        getCustomer(sol->route_ops[pa][orig_idx]) + 1 : 0;

                    // Simplified: just use the actual predecessor/successor in virtual route
                    if (pp - 1 == best_drop_pos) {
                        pick_pred = cust_loc;  // predecessor is the dropped customer
                    } else if (pp - 1 > best_drop_pos) {
                        pick_pred = getCustomer(sol->route_ops[pa][pp - 2]) + 1;
                    } else {
                        pick_pred = (pp > 0) ? getCustomer(sol->route_ops[pa][pp - 1]) + 1 : 0;
                    }
                    if (pp - 1 < route_len) {
                        pick_succ = getCustomer(sol->route_ops[pa][pp - 1]) + 1;
                    } else {
                        pick_succ = 0;  // depot
                    }
                }
            } else {
                // Different agent: simple, no drop modification
                pick_pred = (pp > 0) ? getCustomer(sol->route_ops[pa][pp - 1]) + 1 : 0;
                pick_succ = (pp < route_len) ? getCustomer(sol->route_ops[pa][pp]) + 1 : 0;
            }

            float pick_old = travel_times[pick_pred * travel_pitch + pick_succ];
            float pick_new = travel_times[pick_pred * travel_pitch + cust_loc] +
                             travel_times[cust_loc * travel_pitch + pick_succ];
            float pick_delta = pick_new - pick_old;

            float total_pick_cost = pick_delta + pick_penalty;

            if (total_pick_cost < best_pick_cost) {
                best_pick_cost = total_pick_cost;
                best_pick_agent = pa;
                best_pick_pos = pp;
            }
        }
    }

    *out_drop_agent = best_drop_agent;
    *out_drop_pos = best_drop_pos;
    *out_pick_agent = best_pick_agent;
    *out_pick_pos = best_pick_pos;
}

// Helper: insert only the DROP for a customer
__device__ void insertDropOnly(
    Solution* sol,
    int customer,
    int drop_agent,
    int drop_pos
) {
    int drop_route_len = sol->route_lengths[drop_agent];

    // Shift operations right
    for (int i = drop_route_len; i > drop_pos; i--) {
        sol->route_ops[drop_agent][i] = sol->route_ops[drop_agent][i - 1];
    }

    // Insert drop
    sol->route_ops[drop_agent][drop_pos] = makeOperationID(customer, OP_DROP_OFF, drop_agent);
    sol->route_lengths[drop_agent]++;

    // Update positions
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
    sol->pickup_agent[customer] = -1;  // Not yet assigned
    sol->pickup_position[customer] = -1;
}

// Helper: insert only the PICK for a customer (DROP already inserted)
__device__ void insertPickOnly(
    Solution* sol,
    int customer,
    int pick_agent,
    int pick_pos
) {
    int pick_route_len = sol->route_lengths[pick_agent];

    // Shift operations right
    for (int i = pick_route_len; i > pick_pos; i--) {
        sol->route_ops[pick_agent][i] = sol->route_ops[pick_agent][i - 1];
    }

    // Insert pick
    sol->route_ops[pick_agent][pick_pos] = makeOperationID(customer, OP_PICK_UP, pick_agent);
    sol->route_lengths[pick_agent]++;

    // Update positions
    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] == pick_agent && sol->dropoff_position[c] >= pick_pos) {
            sol->dropoff_position[c]++;
        }
        if (sol->pickup_agent[c] == pick_agent && sol->pickup_position[c] >= pick_pos) {
            sol->pickup_position[c]++;
        }
    }

    sol->pickup_agent[customer] = pick_agent;
    sol->pickup_position[customer] = pick_pos;
}

// Find best DROP position (travel cost + makespan penalty + optional noise)
__device__ void findBestDropPosition(
    Solution* sol,
    const float* travel_times,
    int travel_pitch,
    int customer,
    int* out_agent,
    int* out_pos,
    float noise_level = 0.0f,
    XorShift128* rng = nullptr
) {
    int cust_loc = customer + 1;
    int num_agents = d_params.num_agents;

    float current_makespan = 0.0f;
    float min_completion = FLT_MAX;
    for (int a = 0; a < num_agents; a++) {
        current_makespan = fmaxf(current_makespan, sol->completion_times[a]);
        min_completion = fminf(min_completion, sol->completion_times[a]);
    }

    float best_cost = FLT_MAX;
    int best_agent = 0, best_pos = 0;

    for (int agent = 0; agent < num_agents; agent++) {
        int route_len = sol->route_lengths[agent];
        float completion = sol->completion_times[agent];

        float gap = completion - min_completion;
        float penalty = gap * 0.2f;
        if (completion >= current_makespan - 10.0f) penalty += 100.0f;

        // Track inventory at each position to check feasibility
        int inventory = d_params.resources_per_agent;

        for (int dp = 0; dp <= route_len; dp++) {
            // Check inventory feasibility at this insertion point
            if (inventory > 0) {
                int pred = (dp > 0) ? getCustomer(sol->route_ops[agent][dp-1]) + 1 : 0;
                int succ = (dp < route_len) ? getCustomer(sol->route_ops[agent][dp]) + 1 : 0;

                float old_travel = travel_times[pred * travel_pitch + succ];
                float new_travel = travel_times[pred * travel_pitch + cust_loc] +
                                   travel_times[cust_loc * travel_pitch + succ];
                float cost = (new_travel - old_travel) + penalty;

                // Add noise for exploration diversity
                if (noise_level > 0.0f && rng) {
                    cost += noise_level * (rng->nextFloat() - 0.5f) * 2.0f;
                }

                if (cost < best_cost) {
                    best_cost = cost;
                    best_agent = agent;
                    best_pos = dp;
                }
            }

            // Update inventory after this position's operation
            if (dp < route_len) {
                int type = getOpType(sol->route_ops[agent][dp]);
                inventory += (type == OP_PICK_UP) ? 1 : -1;
            }
        }
    }

    *out_agent = best_agent;
    *out_pos = best_pos;
}

// Find best PICK position across all agents
__device__ void findBestPickPosition(
    Solution* sol,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int customer,
    float pickup_ready,
    int* out_agent,
    int* out_pos,
    float noise_level = 0.0f,
    XorShift128* rng = nullptr
) {
    int cust_loc = customer + 1;
    int num_agents = d_params.num_agents;
    int drop_agent = sol->dropoff_agent[customer];
    int drop_pos = sol->dropoff_position[customer];

    float current_makespan = 0.0f;
    int bottleneck_agent = 0;
    for (int a = 0; a < num_agents; a++) {
        if (sol->completion_times[a] > current_makespan) {
            current_makespan = sol->completion_times[a];
            bottleneck_agent = a;
        }
    }

    float best_cost = FLT_MAX;
    int best_agent = drop_agent;
    int best_pos = drop_pos + 1;

    for (int pa = 0; pa < num_agents; pa++) {
        int route_len = sol->route_lengths[pa];
        float completion = sol->completion_times[pa];

        int start_pos = (pa == drop_agent) ? drop_pos + 1 : 0;

        // Track inventory at each position for feasibility check
        int inventory = d_params.resources_per_agent;
        for (int i = 0; i < start_pos; i++) {
            int type = getOpType(sol->route_ops[pa][i]);
            inventory += (type == OP_PICK_UP) ? 1 : -1;
        }

        for (int pp = start_pos; pp <= route_len; pp++) {
            // Check inventory feasibility: need room for pickup (inventory < max)
            if (inventory >= d_params.resources_per_agent) {
                // Update inventory and skip this position
                if (pp < route_len) {
                    int type = getOpType(sol->route_ops[pa][pp]);
                    inventory += (type == OP_PICK_UP) ? 1 : -1;
                }
                continue;
            }

            // Compute insertion travel cost
            int pred, succ;
            if (pp > 0) {
                pred = getCustomer(sol->route_ops[pa][pp-1]) + 1;
            } else {
                pred = 0;
            }
            if (pp < route_len) {
                succ = getCustomer(sol->route_ops[pa][pp]) + 1;
            } else {
                succ = 0;
            }

            float old_travel = travel_times[pred * travel_pitch + succ];
            float new_travel = travel_times[pred * travel_pitch + cust_loc] +
                               travel_times[cust_loc * travel_pitch + succ];
            float travel_delta = new_travel - old_travel;

            // Estimate new completion time for this agent after inserting pickup
            // Simple estimate: completion + travel_delta + wait time for pickup_ready
            float earliest_arrival = completion;  // Rough: agent's route hasn't changed except for pickup
            if (pp == route_len) {
                // Inserting at end, before return to depot
                earliest_arrival = completion - travel_times[pred * travel_pitch + 0];  // Subtract depot return
                earliest_arrival += new_travel;  // Add pickup detour
            } else {
                // Inserting in middle - rough estimate: add travel delta
                earliest_arrival = completion + travel_delta;
            }

            // Wait for pickup_ready if needed
            float pickup_time = fmaxf(earliest_arrival, pickup_ready);
            float new_completion = pickup_time + travel_times[cust_loc * travel_pitch + 0];  // + return to depot (rough)
            if (pp < route_len) {
                new_completion = completion + travel_delta;  // More accurate for mid-route
            }

            // MAKESPAN COST: What matters is how this affects the overall makespan
            float new_makespan;
            if (pa == bottleneck_agent) {
                // Adding to bottleneck directly increases makespan
                new_makespan = completion + travel_delta;
            } else {
                // Adding to non-bottleneck: only matters if it becomes new bottleneck
                float agent_new_completion = completion + travel_delta;
                new_makespan = fmaxf(current_makespan, agent_new_completion);
            }

            // Cost = makespan impact + small travel tiebreaker
            float cost = (new_makespan - current_makespan) + travel_delta * 0.01f;

            // Add noise for exploration diversity
            if (noise_level > 0.0f && rng) {
                cost += noise_level * (rng->nextFloat() - 0.5f) * 2.0f;
            }

            if (cost < best_cost) {
                best_cost = cost;
                best_agent = pa;
                best_pos = pp;
            }

            // Update inventory after this position's operation
            if (pp < route_len) {
                int type = getOpType(sol->route_ops[pa][pp]);
                inventory += (type == OP_PICK_UP) ? 1 : -1;
            }
        }
    }

    *out_agent = best_agent;
    *out_pos = best_pos;
}

// Fast greedy repair: insert D+P per customer using fast heuristic cost functions.
// Interleaves D+P for each customer to maintain proper inventory throughout.
// Supports cross-agent pickups (findBestPickPosition searches all agents).
// Uses noise injection for diverse neighborhood exploration.
__device__ void repairGreedyParallel(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    const float* processing_times,
    int travel_pitch,
    int tid,
    int num_threads,
    float* shared_costs,
    int* shared_data,
    XorShift128* rng = nullptr
) {
    while (removed->count > 0) {
        int num_customers = removed->count;

        if (tid == 0) {
            int customers_to_insert[MAX_CUSTOMERS];

            // Copy customer list
            for (int i = 0; i < num_customers; i++) {
                customers_to_insert[i] = removed->customer_ids[i];
            }

            // Compute noise level based on max travel time (scale-independent)
            // Noise helps explore diverse neighborhoods in large instances
            float noise_level = 0.0f;
            if (rng) {
                // Find approximate average travel cost for scaling
                float max_completion = 0.0f;
                for (int a = 0; a < d_params.num_agents; a++) {
                    max_completion = fmaxf(max_completion, sol->completion_times[a]);
                }
                // Noise magnitude: ~5% of average per-customer cost
                noise_level = max_completion / d_params.num_customers * 0.1f;
            }

            // Insert each customer's D+P together before moving to next
            for (int i = 0; i < num_customers; i++) {
                int customer = customers_to_insert[i];

                // Find and insert best DROP position
                int drop_agent, drop_pos;
                findBestDropPosition(sol, travel_times, travel_pitch, customer,
                                     &drop_agent, &drop_pos, noise_level, rng);
                insertDropOnly(sol, customer, drop_agent, drop_pos);

                // Update timing to get correct pickup_ready_time
                updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);

                // Find and insert best PICK position (searches all agents)
                float pickup_ready = sol->pickup_ready_time[customer];
                int pick_agent, pick_pos;
                findBestPickPosition(sol, travel_times, processing_times, travel_pitch,
                                     customer, pickup_ready, &pick_agent, &pick_pos,
                                     noise_level, rng);
                insertPickOnly(sol, customer, pick_agent, pick_pos);

                // Update timing for next customer
                updateCompletionTimes(sol, travel_times, processing_times, travel_pitch);
            }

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
    float* shared_mem,
    XorShift128* rng = nullptr
) {
    // For small instances, use correct single-threaded repair operators with
    // full route simulation (findBestInsertion + insertCustomer). These insert
    // D+P together with proper inventory tracking and makespan optimization.
    // For large instances, use the fast interleaved heuristic.
    if (d_params.num_customers <= 100) {
        if (tid == 0) {
            bool makespan_bias = true;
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
        }
    } else {
        // Fast interleaved D+P repair for large instances with noise for exploration
        float* shared_costs = shared_mem;
        int* shared_data = reinterpret_cast<int*>(shared_mem + BLOCK_SIZE);
        repairGreedyParallel(sol, removed, travel_times, processing_times,
                             travel_pitch, tid, num_threads, shared_costs, shared_data, rng);
    }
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
