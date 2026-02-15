#include "vrp_rpd.h"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <algorithm>
#include <cmath>

namespace vrp_rpd {

// ============================================================================
// CSV PARSING UTILITIES
// ============================================================================

static std::vector<std::string> splitLine(const std::string& line, char delimiter = ',') {
    std::vector<std::string> tokens;
    std::stringstream ss(line);
    std::string token;

    while (std::getline(ss, token, delimiter)) {
        // Trim whitespace
        size_t start = token.find_first_not_of(" \t\r\n");
        size_t end = token.find_last_not_of(" \t\r\n");
        if (start != std::string::npos) {
            tokens.push_back(token.substr(start, end - start + 1));
        } else {
            tokens.push_back("");
        }
    }

    return tokens;
}

static float parseFloat(const std::string& s) {
    if (s.empty()) {
        return 0.0f;
    }
    try {
        return std::stof(s);
    } catch (...) {
        throw std::runtime_error("Failed to parse float: " + s);
    }
}

static int parseInt(const std::string& s) {
    if (s.empty()) {
        return 0;
    }
    try {
        return std::stoi(s);
    } catch (...) {
        throw std::runtime_error("Failed to parse int: " + s);
    }
}

// ============================================================================
// LOAD DISTANCE MATRIX
// ============================================================================

std::vector<float> loadDistanceMatrix(const std::string& filepath, int& size) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open distance matrix file: " + filepath);
    }

    std::vector<std::vector<float>> rows;
    std::string line;

    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;  // Skip empty lines and comments
        }

        auto tokens = splitLine(line, ',');
        if (tokens.empty()) {
            continue;
        }

        std::vector<float> row;
        for (const auto& token : tokens) {
            if (!token.empty()) {
                row.push_back(parseFloat(token));
            }
        }

        if (!row.empty()) {
            rows.push_back(row);
        }
    }

    if (rows.empty()) {
        throw std::runtime_error("Empty distance matrix file: " + filepath);
    }

    size = static_cast<int>(rows.size());

    // Verify square matrix
    for (const auto& row : rows) {
        if (static_cast<int>(row.size()) != size) {
            throw std::runtime_error("Distance matrix is not square");
        }
    }

    // Flatten to 1D
    std::vector<float> matrix(size * size);
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            matrix[i * size + j] = rows[i][j];
        }
    }

    std::cout << "Loaded distance matrix: " << size << " x " << size << std::endl;

    return matrix;
}

// ============================================================================
// LOAD PROCESSING TIMES
// ============================================================================

std::vector<float> loadProcessingTimes(const std::string& filepath, int expected_customers) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open processing times file: " + filepath);
    }

    std::vector<float> times(expected_customers, 0.0f);
    std::string line;
    bool header_skipped = false;

    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }

        auto tokens = splitLine(line, ',');
        if (tokens.size() < 2) {
            continue;
        }

        // Check if this is the header line
        if (!header_skipped) {
            // Try to parse first token as number
            try {
                std::stoi(tokens[0]);
            } catch (...) {
                // It's a header, skip it
                header_skipped = true;
                continue;
            }
            header_skipped = true;
        }

        int customer_id = parseInt(tokens[0]);
        float proc_time = parseFloat(tokens[1]);

        // Customer IDs are 1-indexed in the file, but our internal representation
        // uses 0-indexed (where 0 is depot)
        if (customer_id >= 1 && customer_id <= expected_customers) {
            times[customer_id - 1] = proc_time;
        }
    }

    std::cout << "Loaded processing times for " << expected_customers << " customers" << std::endl;

    return times;
}

// ============================================================================
// LOAD COMPLETE PROBLEM
// ============================================================================

Problem loadProblem(const std::string& distance_matrix_path,
                    const std::string& processing_times_path,
                    int num_agents,
                    int resources_per_agent) {
    Problem problem;

    // Load distance matrix
    int matrix_size;
    problem.travel_times = loadDistanceMatrix(distance_matrix_path, matrix_size);

    // Number of customers = matrix size - 1 (excluding depot)
    problem.num_customers = matrix_size - 1;
    problem.num_agents = num_agents;
    problem.resources_per_agent = resources_per_agent;

    // Load processing times
    problem.processing_times = loadProcessingTimes(processing_times_path, problem.num_customers);

    // Validate
    if (problem.num_customers <= 0) {
        throw std::runtime_error("Invalid number of customers");
    }
    if (problem.num_agents <= 0) {
        throw std::runtime_error("Invalid number of agents");
    }
    if (problem.resources_per_agent <= 0) {
        throw std::runtime_error("Invalid resources per agent");
    }

    // Compute max travel time for normalization
    float max_travel = 0.0f;
    for (float t : problem.travel_times) {
        max_travel = std::max(max_travel, t);
    }

    std::cout << "Problem loaded:" << std::endl;
    std::cout << "  Customers: " << problem.num_customers << std::endl;
    std::cout << "  Agents: " << problem.num_agents << std::endl;
    std::cout << "  Resources per agent: " << problem.resources_per_agent << std::endl;
    std::cout << "  Max travel time: " << max_travel << std::endl;

    return problem;
}

// ============================================================================
// SOLUTION UTILITIES
// ============================================================================

void SolutionCPU::print() const {
    std::cout << "Solution (makespan: " << makespan
              << ", feasible: " << (is_feasible ? "yes" : "no") << ")" << std::endl;

    for (const auto& route : routes) {
        std::cout << "  Agent " << route.agent_id << " (completion: "
                  << route.completion_time << "): ";

        for (const auto& op : route.operations) {
            // Display 1-indexed customer IDs (matching input files)
            std::cout << (op.type == 0 ? "D" : "P") << (op.customer + 1) << " ";
        }
        std::cout << std::endl;
    }
}

bool SolutionCPU::validate(const Problem& problem) const {
    // Check all customers are served
    std::vector<bool> dropped(problem.num_customers, false);
    std::vector<bool> picked(problem.num_customers, false);
    std::vector<float> dropoff_times(problem.num_customers, -1.0f);

    // PASS 1: Collect all DROPs and their times (needed for cross-agent pickup validation)
    for (const auto& route : routes) {
        int location = 0;
        float time = 0.0f;
        int inventory = problem.resources_per_agent;

        for (const auto& op : route.operations) {
            int customer = op.customer;
            float travel = problem.getTravel(location, customer + 1);
            time += travel;

            if (op.type == 0) {  // DROP_OFF
                if (inventory <= 0) {
                    std::cerr << "Inventory underflow at customer " << (customer + 1) << std::endl;
                    return false;
                }
                if (dropped[customer]) {
                    std::cerr << "Customer " << (customer + 1) << " dropped off twice" << std::endl;
                    return false;
                }
                inventory--;
                dropped[customer] = true;
                dropoff_times[customer] = time;
            } else {
                inventory++;  // Track inventory for validation
            }

            location = customer + 1;
        }
    }

    // PASS 2: Validate all PICKs (now all dropoff_times are known)
    for (const auto& route : routes) {
        int inventory = problem.resources_per_agent;
        int location = 0;
        float time = 0.0f;

        for (const auto& op : route.operations) {
            int customer = op.customer;
            float travel = problem.getTravel(location, customer + 1);
            time += travel;

            if (op.type == 0) {  // DROP_OFF
                inventory--;
            } else {  // PICK_UP
                if (inventory >= problem.resources_per_agent) {
                    std::cerr << "Inventory overflow at customer " << (customer + 1) << std::endl;
                    return false;
                }
                if (picked[customer]) {
                    std::cerr << "Customer " << (customer + 1) << " picked up twice" << std::endl;
                    return false;
                }
                if (!dropped[customer]) {
                    std::cerr << "Customer " << (customer + 1) << " picked up before drop-off" << std::endl;
                    return false;
                }

                // Check precedence
                float ready_time = dropoff_times[customer] + problem.processing_times[customer];
                if (time < ready_time) {
                    time = ready_time;  // Wait for processing
                }

                inventory++;
                picked[customer] = true;
            }

            location = customer + 1;
        }
    }

    // Check all customers are served
    for (int c = 0; c < problem.num_customers; c++) {
        if (!dropped[c]) {
            std::cerr << "Customer " << (c + 1) << " not dropped off" << std::endl;
            return false;
        }
        if (!picked[c]) {
            std::cerr << "Customer " << (c + 1) << " not picked up" << std::endl;
            return false;
        }
    }

    return true;
}

}  // namespace vrp_rpd
