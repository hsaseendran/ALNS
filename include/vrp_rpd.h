#pragma once

#include <string>
#include <vector>
#include <memory>

namespace vrp_rpd {

// ============================================================================
// PROBLEM DEFINITION
// ============================================================================

struct Problem {
    int num_customers;
    int num_agents;
    int resources_per_agent;

    std::vector<float> travel_times;     // (N+1) x (N+1) flattened
    std::vector<float> processing_times; // N elements

    // Optional coordinates
    std::vector<float> coord_x;
    std::vector<float> coord_y;

    float getTravel(int from, int to) const {
        int n = num_customers + 1;
        return travel_times[from * n + to];
    }

    void setTravel(int from, int to, float value) {
        int n = num_customers + 1;
        travel_times[from * n + to] = value;
    }
};

// ============================================================================
// SOLUTION REPRESENTATION (CPU SIDE)
// ============================================================================

struct Operation {
    int customer;
    int type;  // 0 = DROP_OFF, 1 = PICK_UP
    float scheduled_time;
};

struct Route {
    int agent_id;
    std::vector<Operation> operations;
    float completion_time;
};

struct SolutionCPU {
    std::vector<Route> routes;
    float makespan;
    float total_travel_time;
    bool is_feasible;

    void print() const;
    bool validate(const Problem& problem) const;
};

// ============================================================================
// CONFIGURATION
// ============================================================================

struct ALNSConfig {
    // Termination
    int64_t max_iterations = 25000;
    double max_time_seconds = 300.0;
    int64_t max_no_improvement = 5000;
    double target_makespan = -1.0;

    // Multi-GPU
    int num_gpus = -1;  // -1 = auto-detect
    int solutions_per_gpu = 32;

    // ALNS parameters
    float initial_temp_factor = 0.05f;
    float cooling_rate = 0.99975f;
    float reaction_factor = 0.1f;
    float max_removal_fraction = 0.4f;

    // Output
    bool verbose = true;
    int log_interval = 1000;
};

// ============================================================================
// SOLVER INTERFACE
// ============================================================================

class ALNSSolver {
public:
    ALNSSolver(const ALNSConfig& config = ALNSConfig());
    ~ALNSSolver();

    // Solve the problem
    SolutionCPU solve(const Problem& problem);

    // Get statistics
    struct Statistics {
        uint64_t total_iterations;
        double elapsed_seconds;
        uint64_t improvements;
        float initial_makespan;
        float final_makespan;
        std::vector<float> convergence_history;
    };

    Statistics getStatistics() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// PROBLEM LOADING
// ============================================================================

// Load distance matrix from CSV (no header, comma-separated)
// First row/column is depot (index 0)
std::vector<float> loadDistanceMatrix(const std::string& filepath, int& size);

// Load processing times from CSV (with header: customer_id, processing_time)
std::vector<float> loadProcessingTimes(const std::string& filepath, int expected_customers);

// Load complete problem from files
Problem loadProblem(const std::string& distance_matrix_path,
                    const std::string& processing_times_path,
                    int num_agents,
                    int resources_per_agent);

// ============================================================================
// INITIAL SOLUTION CONSTRUCTION
// ============================================================================

// Nearest neighbor construction heuristic
SolutionCPU constructNearestNeighbor(const Problem& problem);

// Random construction
SolutionCPU constructRandom(const Problem& problem, uint64_t seed = 12345);

}  // namespace vrp_rpd
