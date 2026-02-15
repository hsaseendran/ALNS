#include "vrp_rpd.h"
#include <algorithm>
#include <cfloat>
#include <random>
#include <iostream>
#include <queue>
#include <set>
#include <cmath>

namespace vrp_rpd {

// Forward declarations
void applyLocalSearch(SolutionCPU& solution, const Problem& problem);

// ============================================================================
// SWEEP-BASED CLUSTERING
// ============================================================================
// Use distance relationships to create geographic sectors for each agent

struct CustomerInfo {
    int id;
    float depot_dist;
    float angle;  // Pseudo-angle based on distance relationships
};

// Compute pseudo-angle for each customer based on distance matrix
// This creates a consistent ordering even without explicit coordinates
std::vector<CustomerInfo> computeCustomerAngles(const Problem& problem) {
    const int N = problem.num_customers;
    std::vector<CustomerInfo> infos(N);

    // Find two reference customers for angle computation
    // Use the two farthest customers from depot as reference axis
    int ref1 = 0, ref2 = 0;
    float max_dist1 = 0, max_dist2 = 0;

    for (int c = 0; c < N; c++) {
        float d = problem.getTravel(0, c + 1);
        if (d > max_dist1) {
            max_dist2 = max_dist1;
            ref2 = ref1;
            max_dist1 = d;
            ref1 = c;
        } else if (d > max_dist2) {
            max_dist2 = d;
            ref2 = c;
        }
    }

    // Compute pseudo-angle for each customer using triangulation
    for (int c = 0; c < N; c++) {
        float d_depot = problem.getTravel(0, c + 1);
        float d_ref1 = problem.getTravel(ref1 + 1, c + 1);
        float d_ref2 = problem.getTravel(ref2 + 1, c + 1);

        // Use ratio of distances to create angular ordering
        // atan2 of normalized distance differences gives reasonable angular spread
        float x = (d_ref1 - d_ref2) / (max_dist1 + 1.0f);
        float y = (d_depot - (d_ref1 + d_ref2) / 2.0f) / (max_dist1 + 1.0f);

        infos[c].id = c;
        infos[c].depot_dist = d_depot;
        infos[c].angle = std::atan2(y, x);
    }

    // Sort by angle
    std::sort(infos.begin(), infos.end(),
              [](const CustomerInfo& a, const CustomerInfo& b) {
                  return a.angle < b.angle;
              });

    return infos;
}

// ============================================================================
// MAKESPAN-AWARE INITIAL SOLUTION
// ============================================================================
// Key improvement: Assign customers to minimize estimated makespan, not just travel

SolutionCPU constructNearestNeighbor(const Problem& problem) {
    const int N = problem.num_customers;
    const int M = problem.num_agents;
    const int K = problem.resources_per_agent;

    SolutionCPU solution;
    solution.routes.resize(M);

    for (int a = 0; a < M; a++) {
        solution.routes[a].agent_id = a;
    }

    // Get customers sorted by pseudo-angle (creates geographic sectors)
    auto sorted_customers = computeCustomerAngles(problem);

    // Divide customers into M sectors
    std::vector<std::vector<int>> agent_customers(M);
    int customers_per_agent = (N + M - 1) / M;

    for (int i = 0; i < N; i++) {
        int agent = std::min(i / customers_per_agent, M - 1);
        agent_customers[agent].push_back(sorted_customers[i].id);
    }

    // Rebalance based on estimated workload
    std::vector<float> agent_workload(M, 0.0f);
    for (int a = 0; a < M; a++) {
        for (int c : agent_customers[a]) {
            // Estimate: 2x depot distance + processing time
            agent_workload[a] += 2.0f * problem.getTravel(0, c + 1) + problem.processing_times[c];
        }
    }

    // Move customers from overloaded to underloaded agents
    for (int iter = 0; iter < 10; iter++) {
        int max_agent = 0, min_agent = 0;
        for (int a = 1; a < M; a++) {
            if (agent_workload[a] > agent_workload[max_agent]) max_agent = a;
            if (agent_workload[a] < agent_workload[min_agent]) min_agent = a;
        }

        if (agent_workload[max_agent] - agent_workload[min_agent] < agent_workload[max_agent] * 0.1f)
            break;  // Within 10% balance

        if (agent_customers[max_agent].size() <= 1) break;

        // Move the customer closest to min_agent's region
        int best_c_idx = -1;
        float best_fit = FLT_MAX;

        for (size_t i = 0; i < agent_customers[max_agent].size(); i++) {
            int c = agent_customers[max_agent][i];
            // Compute average distance to min_agent's customers
            float avg_dist = 0;
            for (int other : agent_customers[min_agent]) {
                avg_dist += problem.getTravel(c + 1, other + 1);
            }
            if (!agent_customers[min_agent].empty()) {
                avg_dist /= agent_customers[min_agent].size();
            } else {
                avg_dist = problem.getTravel(0, c + 1);
            }

            if (avg_dist < best_fit) {
                best_fit = avg_dist;
                best_c_idx = i;
            }
        }

        if (best_c_idx >= 0) {
            int c = agent_customers[max_agent][best_c_idx];
            float work = 2.0f * problem.getTravel(0, c + 1) + problem.processing_times[c];
            agent_workload[max_agent] -= work;
            agent_workload[min_agent] += work;
            agent_customers[min_agent].push_back(c);
            agent_customers[max_agent].erase(agent_customers[max_agent].begin() + best_c_idx);
        }
    }

    // =======================================================================
    // BUILD FEASIBLE SOLUTION (same-agent initial, ALNS explores cross-agent)
    // =======================================================================

    float makespan = 0.0f;
    float total_travel = 0.0f;

    for (int a = 0; a < M; a++) {
        const auto& customers = agent_customers[a];
        if (customers.empty()) {
            solution.routes[a].completion_time = 0.0f;
            continue;
        }

        // Build route using nearest neighbor for this agent's customers
        std::set<int> unvisited_drop(customers.begin(), customers.end());
        std::vector<std::pair<float, int>> pending_pickups;  // (ready_time, customer)

        int location = 0;  // Start at depot
        float time = 0.0f;
        int inventory = K;

        while (!unvisited_drop.empty() || !pending_pickups.empty()) {
            int best_customer = -1;
            int best_op = -1;  // 0 = drop, 1 = pick
            float best_cost = FLT_MAX;
            float best_arrival = 0.0f;

            // Option 1: Do a drop-off
            if (inventory > 0 && !unvisited_drop.empty()) {
                for (int c : unvisited_drop) {
                    float travel = problem.getTravel(location, c + 1);
                    if (travel < best_cost) {
                        best_cost = travel;
                        best_customer = c;
                        best_op = 0;
                        best_arrival = time + travel;
                    }
                }
            }

            // Option 2: Do a pickup (only if we have pending pickups)
            if (inventory < K && !pending_pickups.empty()) {
                for (const auto& p : pending_pickups) {
                    int c = p.second;
                    float ready_time = p.first;
                    float travel = problem.getTravel(location, c + 1);
                    float arrival = time + travel;
                    float wait = std::max(0.0f, ready_time - arrival);
                    float cost = travel + wait;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_customer = c;
                        best_op = 1;
                        best_arrival = std::max(arrival, ready_time);
                    }
                }
            }

            // If inventory is empty and we have pending pickups, force a pickup
            if (inventory == 0 && !pending_pickups.empty() && best_op != 1) {
                float min_ready = FLT_MAX;
                int best_p = -1;
                for (size_t i = 0; i < pending_pickups.size(); i++) {
                    if (pending_pickups[i].first < min_ready) {
                        min_ready = pending_pickups[i].first;
                        best_p = i;
                    }
                }
                if (best_p >= 0) {
                    best_customer = pending_pickups[best_p].second;
                    best_op = 1;
                    float travel = problem.getTravel(location, best_customer + 1);
                    best_arrival = std::max(time + travel, pending_pickups[best_p].first);
                }
            }

            if (best_customer < 0) break;

            // Execute the operation
            Operation op;
            op.customer = best_customer;
            op.type = best_op;
            op.scheduled_time = best_arrival;

            float travel = problem.getTravel(location, best_customer + 1);
            total_travel += travel;

            time = best_arrival;
            location = best_customer + 1;

            if (best_op == 0) {  // DROP_OFF
                unvisited_drop.erase(best_customer);
                inventory--;
                float ready = time + problem.processing_times[best_customer];
                pending_pickups.push_back({ready, best_customer});
            } else {  // PICK_UP
                for (auto it = pending_pickups.begin(); it != pending_pickups.end(); ++it) {
                    if (it->second == best_customer) {
                        pending_pickups.erase(it);
                        break;
                    }
                }
                inventory++;
            }

            solution.routes[a].operations.push_back(op);
        }

        // Return to depot
        if (location != 0) {
            float travel = problem.getTravel(location, 0);
            time += travel;
            total_travel += travel;
        }

        solution.routes[a].completion_time = time;
        makespan = std::max(makespan, time);
    }

    solution.makespan = makespan;
    solution.total_travel_time = total_travel;
    solution.is_feasible = solution.validate(problem);

    // Apply local search to improve initial solution
    applyLocalSearch(solution, problem);

    std::cout << "Initial solution constructed (nearest neighbor):" << std::endl;
    std::cout << "  Makespan: " << solution.makespan << std::endl;
    std::cout << "  Total travel: " << solution.total_travel_time << std::endl;
    std::cout << "  Feasible: " << (solution.is_feasible ? "yes" : "no") << std::endl;

    return solution;
}

// ============================================================================
// LOCAL SEARCH IMPROVEMENT
// ============================================================================

// Evaluate route completion time
float evaluateRoute(const Route& route, const Problem& problem,
                    std::vector<float>& pickup_ready) {
    float time = 0.0f;
    int location = 0;

    for (const auto& op : route.operations) {
        time += problem.getTravel(location, op.customer + 1);

        if (op.type == 0) {  // DROP
            pickup_ready[op.customer] = time + problem.processing_times[op.customer];
        } else {  // PICK
            time = std::max(time, pickup_ready[op.customer]);
        }
        location = op.customer + 1;
    }

    time += problem.getTravel(location, 0);  // Return to depot
    return time;
}

// Check if route is feasible (inventory constraints)
// For same-agent: checks inventory + drop-before-pick
// For cross-agent pickups: pass the set of customers dropped on OTHER agents
bool isRouteFeasible(const Route& route, int resources_per_agent,
                     const std::set<int>* external_drops = nullptr) {
    int inventory = resources_per_agent;
    std::set<int> dropped;

    for (const auto& op : route.operations) {
        if (op.type == 0) {  // DROP
            if (inventory <= 0) return false;
            if (dropped.count(op.customer)) return false;
            inventory--;
            dropped.insert(op.customer);
        } else {  // PICK
            if (inventory >= resources_per_agent) return false;
            // For cross-agent: customer may have been dropped by another agent
            bool was_dropped = dropped.count(op.customer) > 0;
            if (external_drops) {
                was_dropped = was_dropped || external_drops->count(op.customer) > 0;
            }
            if (!was_dropped) return false;  // Must drop before pick (on some agent)
            inventory++;
        }
    }
    return true;
}

// Try relocating a customer's operations from critical agent to another
bool tryRelocateFromCritical(SolutionCPU& solution, const Problem& problem) {
    // Find critical agent (highest completion time)
    int critical_agent = 0;
    float max_time = 0;
    for (size_t a = 0; a < solution.routes.size(); a++) {
        if (solution.routes[a].completion_time > max_time) {
            max_time = solution.routes[a].completion_time;
            critical_agent = a;
        }
    }

    // Find agent with most slack
    int slack_agent = 0;
    float min_time = FLT_MAX;
    for (size_t a = 0; a < solution.routes.size(); a++) {
        if ((int)a != critical_agent && solution.routes[a].completion_time < min_time) {
            min_time = solution.routes[a].completion_time;
            slack_agent = a;
        }
    }

    if (max_time - min_time < 100) return false;  // Not enough gap to improve

    auto& critical_route = solution.routes[critical_agent];
    auto& slack_route = solution.routes[slack_agent];

    // Find a customer near the end of critical route that could move
    std::vector<float> pickup_ready(problem.num_customers, 0.0f);

    for (int i = critical_route.operations.size() - 1; i >= 0; i--) {
        const auto& op = critical_route.operations[i];
        if (op.type == 0) {  // Found a DROP
            int customer = op.customer;

            // Check if this customer could fit in slack agent
            // Create trial routes
            Route trial_critical = critical_route;
            Route trial_slack = slack_route;

            // Remove customer from critical (both drop and pick)
            trial_critical.operations.erase(
                std::remove_if(trial_critical.operations.begin(),
                              trial_critical.operations.end(),
                              [customer](const Operation& o) { return o.customer == customer; }),
                trial_critical.operations.end());

            // Add to slack agent (at end for simplicity)
            Operation drop_op = {customer, 0, 0.0f};
            Operation pick_op = {customer, 1, 0.0f};
            trial_slack.operations.push_back(drop_op);
            trial_slack.operations.push_back(pick_op);

            // Check feasibility
            if (!isRouteFeasible(trial_critical, problem.resources_per_agent)) continue;
            if (!isRouteFeasible(trial_slack, problem.resources_per_agent)) continue;

            // Evaluate new completion times - use fresh copies to avoid side-effect corruption
            std::vector<float> pr1 = pickup_ready;
            float new_critical_time = evaluateRoute(trial_critical, problem, pr1);
            std::vector<float> pr2 = pickup_ready;
            float new_slack_time = evaluateRoute(trial_slack, problem, pr2);
            float new_makespan = std::max(new_critical_time, new_slack_time);

            // Also check other agents
            for (size_t a = 0; a < solution.routes.size(); a++) {
                if ((int)a != critical_agent && (int)a != slack_agent) {
                    new_makespan = std::max(new_makespan, solution.routes[a].completion_time);
                }
            }

            if (new_makespan < max_time - 50) {  // Significant improvement
                // Apply the move
                critical_route = trial_critical;
                slack_route = trial_slack;
                critical_route.completion_time = new_critical_time;
                slack_route.completion_time = new_slack_time;
                solution.makespan = new_makespan;
                return true;
            }
        }
    }
    return false;
}

// Try moving pickup from bottleneck agent to a different agent (cross-agent pickup)
bool tryPickupRelocation(SolutionCPU& solution, const Problem& problem) {
    int M = solution.routes.size();
    int N = problem.num_customers;

    // Find critical agent (highest completion time)
    int critical_agent = 0;
    float max_time = 0;
    for (int a = 0; a < M; a++) {
        if (solution.routes[a].completion_time > max_time) {
            max_time = solution.routes[a].completion_time;
            critical_agent = a;
        }
    }

    // Compute pickup_ready for all customers (two-pass for cross-agent correctness)
    std::vector<float> pickup_ready(N, 0.0f);
    for (const auto& route : solution.routes) {
        float time = 0.0f;
        int location = 0;
        for (const auto& op : route.operations) {
            time += problem.getTravel(location, op.customer + 1);
            if (op.type == 0) {
                pickup_ready[op.customer] = time + problem.processing_times[op.customer];
            } else {
                time = std::max(time, pickup_ready[op.customer]);
            }
            location = op.customer + 1;
        }
    }
    // Second pass for correct cross-agent timing
    for (auto& route : solution.routes) {
        float time = 0.0f;
        int location = 0;
        for (auto& op : route.operations) {
            time += problem.getTravel(location, op.customer + 1);
            if (op.type == 0) {
                pickup_ready[op.customer] = time + problem.processing_times[op.customer];
            } else {
                time = std::max(time, pickup_ready[op.customer]);
            }
            op.scheduled_time = time;
            location = op.customer + 1;
        }
        time += problem.getTravel(location, 0);
        route.completion_time = time;
    }

    auto& critical_route = solution.routes[critical_agent];

    // Try each PICK operation on the critical agent
    for (int i = (int)critical_route.operations.size() - 1; i >= 0; i--) {
        if (critical_route.operations[i].type != 1) continue;  // Only pickups
        int customer = critical_route.operations[i].customer;
        float ready = pickup_ready[customer];

        float best_improvement = 50.0f;  // Minimum threshold
        int best_target = -1;
        int best_pos = -1;

        // Build set of customers dropped on critical agent (for cross-agent feasibility)
        std::set<int> critical_drops;
        for (const auto& op : critical_route.operations) {
            if (op.type == 0) critical_drops.insert(op.customer);
        }

        for (int tgt = 0; tgt < M; tgt++) {
            if (tgt == critical_agent) continue;

            auto& tgt_route = solution.routes[tgt];
            int tgt_len = tgt_route.operations.size();

            for (int p = 0; p <= tgt_len; p++) {
                // Try inserting the pickup at position p
                Route trial = tgt_route;
                Operation pick_op = {customer, 1, 0.0f};
                trial.operations.insert(trial.operations.begin() + p, pick_op);

                // Cross-agent: the customer was dropped on critical agent, not target
                if (!isRouteFeasible(trial, problem.resources_per_agent, &critical_drops)) continue;

                // Use fresh copy of pickup_ready for EACH evaluation to avoid side-effect corruption
                std::vector<float> pr1 = pickup_ready;
                float new_tgt_time = evaluateRoute(trial, problem, pr1);

                // Evaluate critical route without the pickup - use fresh copy
                Route trial_crit = critical_route;
                trial_crit.operations.erase(trial_crit.operations.begin() + i);
                std::vector<float> pr2 = pickup_ready;
                float new_crit_time = evaluateRoute(trial_crit, problem, pr2);

                float new_ms = std::max(new_crit_time, new_tgt_time);
                for (int a = 0; a < M; a++) {
                    if (a != critical_agent && a != tgt)
                        new_ms = std::max(new_ms, solution.routes[a].completion_time);
                }

                float impr = max_time - new_ms;
                if (impr > best_improvement) {
                    best_improvement = impr;
                    best_target = tgt;
                    best_pos = p;
                }
            }
        }

        if (best_target >= 0) {
            // Apply the pickup relocation
            Operation pick_op = critical_route.operations[i];
            critical_route.operations.erase(critical_route.operations.begin() + i);
            solution.routes[best_target].operations.insert(
                solution.routes[best_target].operations.begin() + best_pos, pick_op);

            // Recompute timing (two-pass)
            std::vector<float> pr(N, 0.0f);
            for (auto& route : solution.routes)
                route.completion_time = evaluateRoute(route, problem, pr);
            for (auto& route : solution.routes)
                route.completion_time = evaluateRoute(route, problem, pr);

            solution.makespan = 0;
            for (const auto& route : solution.routes)
                solution.makespan = std::max(solution.makespan, route.completion_time);

            return true;
        }
    }
    return false;
}

void applyLocalSearch(SolutionCPU& solution, const Problem& problem) {
    // Try relocating customers from critical agent to balance load
    int improvements = 0;
    for (int iter = 0; iter < 20; iter++) {
        if (tryRelocateFromCritical(solution, problem)) {
            improvements++;
        } else {
            break;
        }
    }

    // Try cross-agent pickup relocation
    for (int iter = 0; iter < 20; iter++) {
        if (tryPickupRelocation(solution, problem)) {
            improvements++;
        } else {
            break;
        }
    }

    if (improvements > 0) {
        // Recompute total travel
        float total_travel = 0.0f;
        for (const auto& route : solution.routes) {
            int loc = 0;
            for (const auto& op : route.operations) {
                total_travel += problem.getTravel(loc, op.customer + 1);
                loc = op.customer + 1;
            }
            total_travel += problem.getTravel(loc, 0);
        }
        solution.total_travel_time = total_travel;
        solution.is_feasible = solution.validate(problem);
    }
}

// ============================================================================
// RANDOM CONSTRUCTION (for population diversity)
// ============================================================================

SolutionCPU constructRandom(const Problem& problem, uint64_t seed) {
    const int N = problem.num_customers;
    const int M = problem.num_agents;
    const int K = problem.resources_per_agent;

    std::mt19937_64 rng(seed);

    SolutionCPU solution;
    solution.routes.resize(M);

    for (int a = 0; a < M; a++) {
        solution.routes[a].agent_id = a;
    }

    // Randomly assign customers to agents
    std::vector<int> customer_order(N);
    for (int i = 0; i < N; i++) {
        customer_order[i] = i;
    }
    std::shuffle(customer_order.begin(), customer_order.end(), rng);

    std::vector<std::vector<int>> agent_customers(M);
    for (int i = 0; i < N; i++) {
        agent_customers[i % M].push_back(customer_order[i]);
    }

    // Build route for each agent
    float makespan = 0.0f;
    float total_travel = 0.0f;

    for (int a = 0; a < M; a++) {
        auto& customers = agent_customers[a];
        if (customers.empty()) {
            solution.routes[a].completion_time = 0.0f;
            continue;
        }

        // Shuffle order for this agent
        std::shuffle(customers.begin(), customers.end(), rng);

        std::vector<std::pair<float, int>> pending_pickups;
        int location = 0;
        float time = 0.0f;
        int inventory = K;

        size_t drop_idx = 0;

        while (drop_idx < customers.size() || !pending_pickups.empty()) {
            // Decide: drop or pick?
            bool do_drop = false;
            if (inventory > 0 && drop_idx < customers.size()) {
                if (pending_pickups.empty()) {
                    do_drop = true;
                } else {
                    // Random choice, but bias toward drops to fill pending
                    do_drop = (rng() % 3) != 0;  // 2/3 chance to drop
                }
            }

            if (do_drop) {
                int c = customers[drop_idx++];
                float travel = problem.getTravel(location, c + 1);
                time += travel;

                Operation op;
                op.customer = c;
                op.type = 0;
                op.scheduled_time = time;
                solution.routes[a].operations.push_back(op);

                inventory--;
                float ready = time + problem.processing_times[c];
                pending_pickups.push_back({ready, c});
                location = c + 1;
                total_travel += travel;
            } else if (!pending_pickups.empty()) {
                // Pick the earliest ready one
                std::sort(pending_pickups.begin(), pending_pickups.end());
                auto p = pending_pickups[0];
                pending_pickups.erase(pending_pickups.begin());

                int c = p.second;
                float ready_time = p.first;
                float travel = problem.getTravel(location, c + 1);
                time += travel;
                time = std::max(time, ready_time);

                Operation op;
                op.customer = c;
                op.type = 1;
                op.scheduled_time = time;
                solution.routes[a].operations.push_back(op);

                inventory++;
                location = c + 1;
                total_travel += travel;
            }
        }

        // Return to depot
        if (location != 0) {
            float travel = problem.getTravel(location, 0);
            time += travel;
            total_travel += travel;
        }

        solution.routes[a].completion_time = time;
        makespan = std::max(makespan, time);
    }

    solution.makespan = makespan;
    solution.total_travel_time = total_travel;
    solution.is_feasible = solution.validate(problem);

    return solution;
}

}  // namespace vrp_rpd
