#include "data_structures.cuh"
#include "utils.cuh"

extern __constant__ ProblemParams d_params;

// ============================================================================
// FORWARD DECLARATIONS
// ============================================================================

__device__ float computeRemovalCost(
    const Solution* __restrict__ sol,
    const float* __restrict__ travel_times,
    int travel_pitch,
    int customer
);

// ============================================================================
// DESTROY OPERATORS
// ============================================================================

// Remove customer's operations from the solution
__device__ void removeCustomer(
    Solution* sol,
    int customer
) {
    int drop_agent = sol->dropoff_agent[customer];
    int pick_agent = sol->pickup_agent[customer];

    // Remove drop-off
    if (drop_agent >= 0) {
        int drop_pos = sol->dropoff_position[customer];
        int route_len = sol->route_lengths[drop_agent];

        // Shift operations left
        for (int i = drop_pos; i < route_len - 1; i++) {
            sol->route_ops[drop_agent][i] = sol->route_ops[drop_agent][i + 1];
        }
        sol->route_lengths[drop_agent]--;

        // Update positions of operations after the removed one
        for (int c = 0; c < d_params.num_customers; c++) {
            if (sol->dropoff_agent[c] == drop_agent &&
                sol->dropoff_position[c] > drop_pos) {
                sol->dropoff_position[c]--;
            }
            if (sol->pickup_agent[c] == drop_agent &&
                sol->pickup_position[c] > drop_pos) {
                sol->pickup_position[c]--;
            }
        }

        sol->dropoff_agent[customer] = -1;
        sol->dropoff_position[customer] = -1;
    }

    // Remove pick-up
    if (pick_agent >= 0) {
        int pick_pos = sol->pickup_position[customer];
        int route_len = sol->route_lengths[pick_agent];

        for (int i = pick_pos; i < route_len - 1; i++) {
            sol->route_ops[pick_agent][i] = sol->route_ops[pick_agent][i + 1];
        }
        sol->route_lengths[pick_agent]--;

        // Update positions
        for (int c = 0; c < d_params.num_customers; c++) {
            if (sol->dropoff_agent[c] == pick_agent &&
                sol->dropoff_position[c] > pick_pos) {
                sol->dropoff_position[c]--;
            }
            if (sol->pickup_agent[c] == pick_agent &&
                sol->pickup_position[c] > pick_pos) {
                sol->pickup_position[c]--;
            }
        }

        sol->pickup_agent[customer] = -1;
        sol->pickup_position[customer] = -1;
    }
}

// ============================================================================
// RANDOM REMOVAL
// ============================================================================

__device__ void destroyRandom(
    Solution* sol,
    RemovedBank* removed,
    XorShift128& rng,
    int num_to_remove
) {
    removed->count = 0;

    // Build list of assigned customers
    int assigned[MAX_CUSTOMERS];
    int num_assigned = 0;

    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] >= 0) {
            assigned[num_assigned++] = c;
        }
    }

    // Fisher-Yates shuffle and take first num_to_remove
    for (int i = 0; i < min(num_to_remove, num_assigned); i++) {
        int j = i + rng.nextInt(num_assigned - i);

        // Swap
        int temp = assigned[i];
        assigned[i] = assigned[j];
        assigned[j] = temp;

        // Remove this customer
        int customer = assigned[i];
        removed->customer_ids[removed->count++] = customer;
        removeCustomer(sol, customer);
    }
}

// ============================================================================
// WORST REMOVAL
// ============================================================================

__device__ void destroyWorst(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    int travel_pitch,
    XorShift128& rng,
    int num_to_remove
) {
    removed->count = 0;

    // Compute removal gain for each customer
    float removal_gain[MAX_CUSTOMERS];
    int customer_ids[MAX_CUSTOMERS];
    int num_assigned = 0;

    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] >= 0) {
            removal_gain[num_assigned] = computeRemovalCost(
                sol, travel_times, travel_pitch, c);
            customer_ids[num_assigned] = c;
            num_assigned++;
        }
    }

    // Determinism parameter (higher = more deterministic selection)
    const float p = 6.0f;

    // Remove customers with highest gain
    for (int i = 0; i < min(num_to_remove, num_assigned); i++) {
        // Find customer with randomized worst removal
        float y = powf(rng.nextFloat(), p);
        int rank = static_cast<int>(y * (num_assigned - i));

        // Simple partial sort to find rank-th element
        // Find the element with rank-th highest gain
        int best_idx = -1;
        float threshold = -FLT_MAX;

        // Count how many have higher gain than each candidate
        for (int j = i; j < num_assigned; j++) {
            int count_higher = 0;
            for (int k = i; k < num_assigned; k++) {
                if (k != j && removal_gain[k] > removal_gain[j]) {
                    count_higher++;
                }
            }
            if (count_higher == rank) {
                best_idx = j;
                break;
            }
        }

        if (best_idx < 0) best_idx = i;

        // Swap to front
        float temp_gain = removal_gain[i];
        removal_gain[i] = removal_gain[best_idx];
        removal_gain[best_idx] = temp_gain;

        int temp_id = customer_ids[i];
        customer_ids[i] = customer_ids[best_idx];
        customer_ids[best_idx] = temp_id;

        // Remove customer
        int customer = customer_ids[i];
        removed->customer_ids[removed->count++] = customer;
        removeCustomer(sol, customer);
    }
}

// ============================================================================
// SHAW (RELATED) REMOVAL
// ============================================================================

// Compute relatedness between two customers (lower = more related)
__device__ float computeRelatedness(
    const Solution* sol,
    const float* travel_times,
    int travel_pitch,
    int i, int j
) {
    // Weights from ALNS paper
    const float phi = 9.0f;   // Distance weight
    const float chi = 3.0f;   // Time weight
    const float omega = 5.0f; // Agent weight

    // Distance term
    float dist = travel_times[(i + 1) * travel_pitch + (j + 1)];
    float distance_term = phi * dist;

    // Time term (similarity in scheduled times)
    float time_diff = fabsf(sol->dropoff_time[i] - sol->dropoff_time[j]);
    float time_term = chi * time_diff;

    // Agent term (same agent = more related)
    float agent_term = 0.0f;
    if (sol->dropoff_agent[i] != sol->dropoff_agent[j]) {
        agent_term += omega * 0.5f;
    }
    if (sol->pickup_agent[i] != sol->pickup_agent[j]) {
        agent_term += omega * 0.5f;
    }

    return distance_term + time_term + agent_term;
}

__device__ void destroyShaw(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    int travel_pitch,
    XorShift128& rng,
    int num_to_remove
) {
    removed->count = 0;

    // Build list of assigned customers
    int assigned[MAX_CUSTOMERS];
    int num_assigned = 0;
    bool is_removed[MAX_CUSTOMERS] = {false};

    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] >= 0) {
            assigned[num_assigned++] = c;
        }
    }

    if (num_assigned == 0) return;

    // Select random seed customer
    int seed_idx = rng.nextInt(num_assigned);
    int seed = assigned[seed_idx];

    removed->customer_ids[removed->count++] = seed;
    is_removed[seed] = true;
    removeCustomer(sol, seed);

    const float p = 6.0f;  // Determinism parameter

    // Iteratively add most related customers
    while (removed->count < min(num_to_remove, num_assigned)) {
        // Find customer most related to removed set
        float best_relatedness = FLT_MAX;
        int best_customer = -1;

        // Use randomized selection based on relatedness
        float relatedness_scores[MAX_CUSTOMERS];
        int candidates[MAX_CUSTOMERS];
        int num_candidates = 0;

        for (int c = 0; c < d_params.num_customers; c++) {
            if (sol->dropoff_agent[c] >= 0 && !is_removed[c]) {
                // Find minimum relatedness to any removed customer
                float min_rel = FLT_MAX;
                for (int r = 0; r < removed->count; r++) {
                    float rel = computeRelatedness(
                        sol, travel_times, travel_pitch,
                        c, removed->customer_ids[r]);
                    min_rel = fminf(min_rel, rel);
                }

                relatedness_scores[num_candidates] = min_rel;
                candidates[num_candidates] = c;
                num_candidates++;
            }
        }

        if (num_candidates == 0) break;

        // Sort by relatedness and select with randomization
        // Simple insertion sort for small arrays
        for (int i = 1; i < num_candidates; i++) {
            float key_rel = relatedness_scores[i];
            int key_cust = candidates[i];
            int j = i - 1;

            while (j >= 0 && relatedness_scores[j] > key_rel) {
                relatedness_scores[j + 1] = relatedness_scores[j];
                candidates[j + 1] = candidates[j];
                j--;
            }
            relatedness_scores[j + 1] = key_rel;
            candidates[j + 1] = key_cust;
        }

        // Select using randomized position
        float y = powf(rng.nextFloat(), p);
        int pos = static_cast<int>(y * num_candidates);
        pos = min(pos, num_candidates - 1);

        int customer = candidates[pos];
        removed->customer_ids[removed->count++] = customer;
        is_removed[customer] = true;
        removeCustomer(sol, customer);
    }
}

// ============================================================================
// CLUSTER REMOVAL
// ============================================================================

__device__ void destroyCluster(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    int travel_pitch,
    XorShift128& rng,
    int num_to_remove
) {
    // For VRP-RPD, use distance-based clustering
    // Similar to Shaw but purely geographic

    removed->count = 0;
    bool is_removed[MAX_CUSTOMERS] = {false};

    // Find cluster center (random customer)
    int assigned[MAX_CUSTOMERS];
    int num_assigned = 0;

    for (int c = 0; c < d_params.num_customers; c++) {
        if (sol->dropoff_agent[c] >= 0) {
            assigned[num_assigned++] = c;
        }
    }

    if (num_assigned == 0) return;

    int center = assigned[rng.nextInt(num_assigned)];

    // Compute distances to center and sort
    float distances[MAX_CUSTOMERS];
    int sorted_customers[MAX_CUSTOMERS];

    for (int i = 0; i < num_assigned; i++) {
        int c = assigned[i];
        distances[i] = travel_times[(center + 1) * travel_pitch + (c + 1)];
        sorted_customers[i] = c;
    }

    // Sort by distance (bubble sort for simplicity, small N)
    for (int i = 0; i < num_assigned - 1; i++) {
        for (int j = 0; j < num_assigned - i - 1; j++) {
            if (distances[j] > distances[j + 1]) {
                float temp_d = distances[j];
                distances[j] = distances[j + 1];
                distances[j + 1] = temp_d;

                int temp_c = sorted_customers[j];
                sorted_customers[j] = sorted_customers[j + 1];
                sorted_customers[j + 1] = temp_c;
            }
        }
    }

    // Remove nearest num_to_remove customers
    for (int i = 0; i < min(num_to_remove, num_assigned); i++) {
        int customer = sorted_customers[i];
        removed->customer_ids[removed->count++] = customer;
        removeCustomer(sol, customer);
    }
}

// ============================================================================
// ROUTE REMOVAL
// ============================================================================

__device__ void destroyRoute(
    Solution* sol,
    RemovedBank* removed,
    XorShift128& rng,
    int num_to_remove
) {
    removed->count = 0;

    // Select a random non-empty route
    int non_empty_routes[MAX_AGENTS];
    int num_non_empty = 0;

    for (int a = 0; a < d_params.num_agents; a++) {
        if (sol->route_lengths[a] > 0) {
            non_empty_routes[num_non_empty++] = a;
        }
    }

    if (num_non_empty == 0) return;

    int agent = non_empty_routes[rng.nextInt(num_non_empty)];

    // Remove all customers from this route (up to num_to_remove)
    int route_len = sol->route_lengths[agent];
    int customers_to_remove[MAX_ROUTE_LENGTH];
    int count = 0;

    // Collect unique customers from this route
    bool seen[MAX_CUSTOMERS] = {false};

    for (int i = 0; i < route_len && count < num_to_remove; i++) {
        int customer = getCustomer(sol->route_ops[agent][i]);
        if (!seen[customer]) {
            seen[customer] = true;
            customers_to_remove[count++] = customer;
        }
    }

    // Remove them
    for (int i = 0; i < count; i++) {
        removed->customer_ids[removed->count++] = customers_to_remove[i];
        removeCustomer(sol, customers_to_remove[i]);
    }
}

// ============================================================================
// CRITICAL PATH REMOVAL (Makespan-specific)
// ============================================================================

__device__ void destroyCriticalPath(
    Solution* sol,
    RemovedBank* removed,
    XorShift128& rng,
    int num_to_remove
) {
    removed->count = 0;

    // Find the critical agent (determines makespan)
    int critical_agent = 0;
    float max_completion = 0.0f;

    for (int a = 0; a < d_params.num_agents; a++) {
        if (sol->completion_times[a] > max_completion) {
            max_completion = sol->completion_times[a];
            critical_agent = a;
        }
    }

    // Remove customers from the critical route
    int route_len = sol->route_lengths[critical_agent];

    if (route_len == 0) {
        // Fall back to random removal
        destroyRandom(sol, removed, rng, num_to_remove);
        return;
    }

    // Collect unique customers from critical route
    int customers[MAX_ROUTE_LENGTH];
    int count = 0;
    bool seen[MAX_CUSTOMERS] = {false};

    for (int i = 0; i < route_len && count < num_to_remove; i++) {
        int customer = getCustomer(sol->route_ops[critical_agent][i]);
        if (!seen[customer]) {
            seen[customer] = true;
            customers[count++] = customer;
        }
    }

    // Shuffle and remove
    for (int i = count - 1; i > 0; i--) {
        int j = rng.nextInt(i + 1);
        int temp = customers[i];
        customers[i] = customers[j];
        customers[j] = temp;
    }

    for (int i = 0; i < min(num_to_remove, count); i++) {
        removed->customer_ids[removed->count++] = customers[i];
        removeCustomer(sol, customers[i]);
    }

    // If we need more, remove from other routes
    if (removed->count < num_to_remove) {
        int additional = num_to_remove - removed->count;

        for (int a = 0; a < d_params.num_agents && additional > 0; a++) {
            if (a == critical_agent) continue;

            route_len = sol->route_lengths[a];
            for (int i = 0; i < route_len && additional > 0; i++) {
                int customer = getCustomer(sol->route_ops[a][i]);
                if (sol->dropoff_agent[customer] >= 0) {  // Not already removed
                    removed->customer_ids[removed->count++] = customer;
                    removeCustomer(sol, customer);
                    additional--;
                }
            }
        }
    }
}

// ============================================================================
// MAIN DESTROY DISPATCH
// ============================================================================

__device__ void applyDestroyOperator(
    Solution* sol,
    RemovedBank* removed,
    const float* travel_times,
    int travel_pitch,
    XorShift128& rng,
    int operator_id,
    int num_to_remove
) {
    switch (operator_id) {
        case DESTROY_RANDOM:
            destroyRandom(sol, removed, rng, num_to_remove);
            break;

        case DESTROY_WORST:
            destroyWorst(sol, removed, travel_times, travel_pitch, rng, num_to_remove);
            break;

        case DESTROY_SHAW:
            destroyShaw(sol, removed, travel_times, travel_pitch, rng, num_to_remove);
            break;

        case DESTROY_CLUSTER:
            destroyCluster(sol, removed, travel_times, travel_pitch, rng, num_to_remove);
            break;

        case DESTROY_ROUTE:
            destroyRoute(sol, removed, rng, num_to_remove);
            break;

        case DESTROY_CRITICAL:
            destroyCriticalPath(sol, removed, rng, num_to_remove);
            break;

        default:
            destroyRandom(sol, removed, rng, num_to_remove);
            break;
    }
}

// ============================================================================
// COMPUTE REMOVAL COST
// ============================================================================

// Compute the cost delta of removing customer's operations from solution
__device__ float computeRemovalCost(
    const Solution* __restrict__ sol,
    const float* __restrict__ travel_times,
    int travel_pitch,
    int customer
) {
    float total_delta = 0.0f;

    int drop_agent = sol->dropoff_agent[customer];
    int pick_agent = sol->pickup_agent[customer];

    // For simplicity, estimate removal gain as saved travel distance
    if (drop_agent >= 0) {
        int drop_pos = sol->dropoff_position[customer];
        int route_len = sol->route_lengths[drop_agent];

        // Get predecessor and successor locations
        int pred_loc = (drop_pos > 0) ?
            getCustomer(sol->route_ops[drop_agent][drop_pos - 1]) + 1 : 0;
        int curr_loc = customer + 1;
        int succ_loc = (drop_pos < route_len - 1) ?
            getCustomer(sol->route_ops[drop_agent][drop_pos + 1]) + 1 : 0;

        float old_cost = travel_times[pred_loc * travel_pitch + curr_loc] +
                         travel_times[curr_loc * travel_pitch + succ_loc];
        float new_cost = travel_times[pred_loc * travel_pitch + succ_loc];

        total_delta += new_cost - old_cost;
    }

    if (pick_agent >= 0 && pick_agent != drop_agent) {
        int pick_pos = sol->pickup_position[customer];
        int route_len = sol->route_lengths[pick_agent];

        int pred_loc = (pick_pos > 0) ?
            getCustomer(sol->route_ops[pick_agent][pick_pos - 1]) + 1 : 0;
        int curr_loc = customer + 1;
        int succ_loc = (pick_pos < route_len - 1) ?
            getCustomer(sol->route_ops[pick_agent][pick_pos + 1]) + 1 : 0;

        float old_cost = travel_times[pred_loc * travel_pitch + curr_loc] +
                         travel_times[curr_loc * travel_pitch + succ_loc];
        float new_cost = travel_times[pred_loc * travel_pitch + succ_loc];

        total_delta += new_cost - old_cost;
    }

    return -total_delta;  // Return as "gain" (positive = good to remove)
}
