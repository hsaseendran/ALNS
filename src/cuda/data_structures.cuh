#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cfloat>
#include <cstdio>
#include <cstdlib>

// ============================================================================
// COMPILE-TIME CONSTANTS
// ============================================================================

constexpr int MAX_CUSTOMERS = 1024;
constexpr int MAX_AGENTS = 32;
constexpr int MAX_OPERATIONS = 2048;  // 2 * MAX_CUSTOMERS
constexpr int MAX_ROUTE_LENGTH = 512;
constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 256;
constexpr int SOLUTIONS_PER_GPU = 32;

// ALNS Parameters (from Ropke & Pisinger paper)
constexpr float SCORE_GLOBAL_BEST = 33.0f;  // sigma_1
constexpr float SCORE_IMPROVED = 9.0f;       // sigma_2
constexpr float SCORE_ACCEPTED = 13.0f;      // sigma_3
constexpr float SCORE_REJECTED = 0.0f;
constexpr float REACTION_FACTOR = 0.1f;      // r
constexpr float COOLING_RATE = 0.9998f;      // c (faster cooling, rely on reheating)
constexpr float INITIAL_TEMP_FACTOR = 0.30f; // w - higher temp for large problems to accept more moves
constexpr float MAX_REMOVAL_FRACTION = 0.05f; // xi - reduced for faster iteration with cross-agent repair
constexpr int MIN_REMOVAL = 4;
constexpr int WEIGHT_UPDATE_INTERVAL = 100;
constexpr int BEST_CHECK_INTERVAL = 1000;
constexpr int STAGNATION_THRESHOLD = 2000;   // Reheat after this many iterations without improvement
constexpr float REHEAT_FACTOR = 0.5f;        // Reheat to 50% of initial temperature (more aggressive)

// Destroy operator IDs
constexpr int DESTROY_RANDOM = 0;
constexpr int DESTROY_WORST = 1;
constexpr int DESTROY_SHAW = 2;
constexpr int DESTROY_CLUSTER = 3;
constexpr int DESTROY_ROUTE = 4;
constexpr int DESTROY_CRITICAL = 5;
constexpr int NUM_DESTROY_OPS = 6;

// Repair operator IDs
constexpr int REPAIR_GREEDY = 0;
constexpr int REPAIR_REGRET2 = 1;
constexpr int REPAIR_REGRET3 = 2;
constexpr int REPAIR_REGRETM = 3;
constexpr int NUM_REPAIR_OPS = 4;

// ============================================================================
// OPERATION ID ENCODING
// ============================================================================
// 16-bit encoding:
//   Bits [0-9]:   customer_id (0-1023)
//   Bit  [10]:    operation_type (0=DROP_OFF, 1=PICK_UP)
//   Bits [11-15]: agent_id (0-31)

typedef uint16_t OperationID;

constexpr int OP_DROP_OFF = 0;
constexpr int OP_PICK_UP = 1;

__host__ __device__ __forceinline__
OperationID makeOperationID(int customer, int op_type, int agent) {
    return static_cast<OperationID>(
        (customer & 0x3FF) |
        ((op_type & 0x1) << 10) |
        ((agent & 0x1F) << 11)
    );
}

__host__ __device__ __forceinline__
int getCustomer(OperationID op_id) {
    return op_id & 0x3FF;
}

__host__ __device__ __forceinline__
int getOpType(OperationID op_id) {
    return (op_id >> 10) & 0x1;
}

__host__ __device__ __forceinline__
int getAgent(OperationID op_id) {
    return (op_id >> 11) & 0x1F;
}

// ============================================================================
// PROBLEM DATA STRUCTURES
// ============================================================================

// Problem parameters - stored in constant memory
struct ProblemParams {
    int num_customers;       // N
    int num_agents;          // M
    int resources_per_agent; // K
    int num_locations;       // N + 1 (including depot)
    float max_travel_time;   // For normalization
};

// Customer data - Structure of Arrays for coalesced access
struct alignas(128) CustomerData {
    float processing_time[MAX_CUSTOMERS];
    int16_t coord_x[MAX_CUSTOMERS];  // Optional: for cluster removal
    int16_t coord_y[MAX_CUSTOMERS];
};

// Travel time matrix - row-major layout
// Access: travel_times[from * pitch + to]
struct TravelTimeMatrix {
    float* data;
    int pitch;  // Padded row width for alignment
    int size;   // Number of locations
};

// ============================================================================
// SOLUTION REPRESENTATION
// ============================================================================

struct alignas(256) Solution {
    // Per-agent route data (Structure of Arrays for coalesced access)
    OperationID route_ops[MAX_AGENTS][MAX_ROUTE_LENGTH];
    int16_t route_lengths[MAX_AGENTS];
    float completion_times[MAX_AGENTS];

    // Customer-indexed data for O(1) lookup
    // Which agent does each operation? (-1 = unassigned)
    int8_t dropoff_agent[MAX_CUSTOMERS];
    int8_t pickup_agent[MAX_CUSTOMERS];

    // Position in route for each operation (for O(1) removal)
    int16_t dropoff_position[MAX_CUSTOMERS];
    int16_t pickup_position[MAX_CUSTOMERS];

    // Timing information
    float dropoff_time[MAX_CUSTOMERS];
    float pickup_ready_time[MAX_CUSTOMERS];  // dropoff_time + processing_time
    float pickup_actual_time[MAX_CUSTOMERS];

    // Solution quality metrics
    float makespan;
    float total_travel_time;  // Secondary metric
    uint32_t hash;            // For duplicate detection

    // Feasibility: 0 = feasible, non-zero = infeasible (bitflags for constraint types)
    uint32_t feasibility_flags;

    // Padding for alignment
    uint32_t _padding[2];
};

// Feasibility flag bits
constexpr uint32_t FEASIBILITY_OK = 0;
constexpr uint32_t FEASIBILITY_INVENTORY_VIOLATION = 1 << 0;
constexpr uint32_t FEASIBILITY_PRECEDENCE_VIOLATION = 1 << 1;
constexpr uint32_t FEASIBILITY_CAPACITY_VIOLATION = 1 << 2;

// ============================================================================
// ALNS OPERATOR DATA STRUCTURES
// ============================================================================

// Bank of removed customers during destroy phase
struct alignas(64) RemovedBank {
    uint16_t customer_ids[MAX_CUSTOMERS / 2];  // Up to 50% removal
    int count;
    int _padding[15];  // Pad to 64 bytes
};

// Insertion candidate for repair phase
struct InsertionCandidate {
    float cost;
    int16_t drop_pos;
    int16_t pick_pos;
    int8_t drop_agent;
    int8_t pick_agent;
    int16_t _padding;
};

// Per-customer insertion cache
struct alignas(128) InsertionCache {
    // Best K insertion options per customer
    static constexpr int TOP_K = 8;
    float costs[MAX_CUSTOMERS][TOP_K];
    int16_t drop_positions[MAX_CUSTOMERS][TOP_K];
    int16_t pick_positions[MAX_CUSTOMERS][TOP_K];
    int8_t drop_agents[MAX_CUSTOMERS][TOP_K];
    int8_t pick_agents[MAX_CUSTOMERS][TOP_K];
};

// ============================================================================
// ALNS STATE
// ============================================================================

struct ALNSState {
    // Operator weights (adaptive selection)
    float destroy_weights[NUM_DESTROY_OPS];
    float repair_weights[NUM_REPAIR_OPS];

    // Score accumulators (reset after weight update)
    float destroy_scores[NUM_DESTROY_OPS];
    float repair_scores[NUM_REPAIR_OPS];
    int destroy_attempts[NUM_DESTROY_OPS];
    int repair_attempts[NUM_REPAIR_OPS];

    // Simulated annealing
    float temperature;
    float initial_temperature;

    // Progress tracking
    uint64_t iteration;
    uint64_t improvements;
    uint64_t acceptances;
    uint64_t last_improvement_iter;

    // Best solution tracking
    float best_makespan;
    float current_makespan;
};

// ============================================================================
// MULTI-GPU COORDINATION
// ============================================================================

// Shared best solution across all GPUs (in unified memory)
struct alignas(256) SharedBestSolution {
    Solution solution;
    float makespan;
    int source_gpu;
    int source_block;
    uint64_t found_at_iteration;
    int lock;  // Spinlock for atomic updates
    int _padding[3];
};

// ============================================================================
// TERMINATION CONFIGURATION
// ============================================================================

struct TerminationConfig {
    int64_t max_iterations;        // -1 to disable
    double max_time_seconds;       // -1 to disable
    int64_t max_no_improvement;    // -1 to disable
    double target_makespan;        // -1 to disable
};

// ============================================================================
// LAUNCH CONFIGURATION
// ============================================================================

struct LaunchConfig {
    static constexpr int ALNS_BLOCK_SIZE = 256;
    static constexpr int ALNS_BLOCKS_PER_GPU = 32;
    static constexpr int ITERATIONS_PER_LAUNCH = 100;

    // Shared memory requirements
    static constexpr int EVAL_SHARED_MEM =
        MAX_CUSTOMERS * sizeof(float) +  // pickup_ready_times
        MAX_AGENTS * sizeof(float);       // agent_completion

    static constexpr int REPAIR_SHARED_MEM =
        MAX_AGENTS * MAX_ROUTE_LENGTH * sizeof(float);  // insertion costs
};

// ============================================================================
// CUDA ERROR CHECKING
// ============================================================================

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// HOST-SIDE PROBLEM STRUCTURE
// Defined in vrp_rpd.h (uses std::vector which isn't available in device code)
