#include "vrp_rpd.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdlib>
#include <getopt.h>
#include <ctime>
#include <iomanip>
#include <sys/stat.h>

void printUsage(const char* program) {
    std::cout << "Usage: " << program << " [options] <distance_matrix.csv> <processing_times.csv>\n\n"
              << "Options:\n"
              << "  -a, --agents <n>        Number of agents (default: 5)\n"
              << "  -k, --resources <n>     Resources per agent (default: 2)\n"
              << "  -i, --iterations <n>    Max iterations (default: 25000)\n"
              << "  -t, --time <seconds>    Max time in seconds (default: 300)\n"
              << "  -g, --gpus <n>          Number of GPUs to use (-1 = auto, default: -1)\n"
              << "  -s, --solutions <n>     Solutions per GPU (default: 32)\n"
              << "  -o, --output <file>     Save solution to file (default: solutions/<timestamp>.txt)\n"
              << "  -q, --quiet             Disable verbose output\n"
              << "  -h, --help              Show this help message\n"
              << "\nExample:\n"
              << "  " << program << " -a 5 -k 2 -i 50000 -o solution.txt berlin52_matrix.csv job_times.csv\n";
}

// Recompute accurate timing for a solution
// Handles cross-agent pickups where pickup may be on different agent than drop
// Uses iterative approach since pickup times depend on drop times which depend on earlier pickup waits
vrp_rpd::SolutionCPU recomputeTiming(const vrp_rpd::SolutionCPU& solution,
                                      const vrp_rpd::Problem& problem) {
    vrp_rpd::SolutionCPU result = solution;

    // Track pickup ready times (when each customer's processing completes)
    std::vector<float> pickup_ready(problem.num_customers, 0.0f);

    // Iterate until convergence (handles cross-agent dependencies)
    for (int iter = 0; iter < 10; iter++) {
        bool changed = false;

        for (auto& route : result.routes) {
            float time = 0.0f;
            int location = 0;  // Start at depot (location 0)

            for (auto& op : route.operations) {
                // Travel to customer location
                float travel = problem.getTravel(location, op.customer + 1);
                time += travel;

                if (op.type == 0) {  // DROP
                    op.scheduled_time = time;
                    // Update when pickup becomes ready
                    float new_ready = time + problem.processing_times[op.customer];
                    if (new_ready != pickup_ready[op.customer]) {
                        pickup_ready[op.customer] = new_ready;
                        changed = true;
                    }
                } else {  // PICK
                    // Must wait for processing to complete
                    float ready = pickup_ready[op.customer];
                    if (ready > 0 && time < ready) {
                        time = ready;  // Wait for processing
                    }
                    op.scheduled_time = time;
                }

                location = op.customer + 1;
            }

            // Return to depot
            if (location != 0) {
                float return_travel = problem.getTravel(location, 0);
                time += return_travel;
            }
            route.completion_time = time;
        }

        if (!changed) break;  // Converged
    }

    // Update makespan (max completion time across all agents)
    result.makespan = 0.0f;
    for (const auto& route : result.routes) {
        result.makespan = std::max(result.makespan, route.completion_time);
    }

    return result;
}

void saveSolutionJSON(const std::string& filepath,
                      const vrp_rpd::SolutionCPU& solution,
                      const vrp_rpd::Problem& problem,
                      const vrp_rpd::ALNSSolver::Statistics& stats,
                      const std::string& instance_name,
                      int num_agents, int resources_per_agent) {

    // Use the solution directly - GPU has already computed correct timing
    // The completion_times and makespan from GPU are authoritative
    const vrp_rpd::SolutionCPU& timed_solution = solution;

    std::ofstream out(filepath);
    if (!out.is_open()) {
        std::cerr << "Warning: Could not save solution to " << filepath << std::endl;
        return;
    }

    out << std::fixed << std::setprecision(1);

    out << "{\n";
    out << "  \"instance\": \"" << instance_name << "\",\n";
    out << "  \"objective\": \"makespan\",\n";
    out << "  \"makespan\": " << timed_solution.makespan << ",\n";
    out << "  \"total_travel_cost\": " << timed_solution.total_travel_time << ",\n";
    out << "  \"fitness\": " << timed_solution.makespan << ",\n";
    out << "  \"solve_time_seconds\": " << std::setprecision(2) << stats.elapsed_seconds << ",\n";
    out << "  \"problem\": {\n";
    out << "    \"n_customers\": " << problem.num_customers << ",\n";
    out << "    \"n_agents\": " << num_agents << ",\n";
    out << "    \"resources_per_agent\": " << resources_per_agent << "\n";
    out << "  },\n";

    out << std::setprecision(1);
    out << "  \"routes\": [\n";

    for (size_t r = 0; r < timed_solution.routes.size(); r++) {
        const auto& route = timed_solution.routes[r];

        // Compute travel time for this route
        float travel_time = 0.0f;
        int prev_loc = 0;
        for (const auto& op : route.operations) {
            travel_time += problem.getTravel(prev_loc, op.customer + 1);
            prev_loc = op.customer + 1;
        }
        travel_time += problem.getTravel(prev_loc, 0);  // Return to depot

        out << "    {\n";
        out << "      \"agent\": " << route.agent_id << ",\n";
        out << "      \"travel_time\": " << travel_time << ",\n";
        out << "      \"finish_time\": " << route.completion_time << ",\n";
        out << "      \"stops\": [\n";

        // First stop: leaving depot
        out << "        {\n";
        out << "          \"time\": 0,\n";
        out << "          \"op\": \"D\",\n";
        out << "          \"node\": 0\n";
        out << "        }";

        // Customer operations
        for (const auto& op : route.operations) {
            out << ",\n        {\n";
            out << "          \"time\": " << op.scheduled_time << ",\n";
            out << "          \"op\": \"" << (op.type == 0 ? "D" : "P") << "\",\n";
            out << "          \"node\": " << (op.customer + 1) << "\n";  // 1-indexed
            out << "        }";
        }

        // Last stop: returning to depot
        out << ",\n        {\n";
        out << "          \"time\": " << route.completion_time << ",\n";
        out << "          \"op\": \"P\",\n";
        out << "          \"node\": 0\n";
        out << "        }\n";

        out << "      ]\n";
        out << "    }";
        if (r < timed_solution.routes.size() - 1) out << ",";
        out << "\n";
    }
    out << "  ],\n";

    // Convergence history
    out << "  \"convergence\": [\n";
    for (size_t i = 0; i < stats.convergence_history.size(); i++) {
        out << "    [" << (i * 1000) << ", " << stats.convergence_history[i] << "]";
        if (i < stats.convergence_history.size() - 1) out << ",";
        out << "\n";
    }
    out << "  ],\n";

    out << "  \"unserviced_dropoffs\": 0,\n";
    out << "  \"unserviced_pickups\": 0\n";
    out << "}\n";

    out.close();
    std::cout << "\nSolution saved to: " << filepath << std::endl;
}

int main(int argc, char* argv[]) {
    // Default configuration
    vrp_rpd::ALNSConfig config;
    int num_agents = 5;
    int resources_per_agent = 2;

    std::string output_file;

    // Command line options
    static struct option long_options[] = {
        {"agents",     required_argument, 0, 'a'},
        {"resources",  required_argument, 0, 'k'},
        {"iterations", required_argument, 0, 'i'},
        {"time",       required_argument, 0, 't'},
        {"gpus",       required_argument, 0, 'g'},
        {"solutions",  required_argument, 0, 's'},
        {"output",     required_argument, 0, 'o'},
        {"quiet",      no_argument,       0, 'q'},
        {"help",       no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    int option_index = 0;

    while ((opt = getopt_long(argc, argv, "a:k:i:t:g:s:o:qh", long_options, &option_index)) != -1) {
        switch (opt) {
            case 'a':
                num_agents = std::atoi(optarg);
                break;
            case 'k':
                resources_per_agent = std::atoi(optarg);
                break;
            case 'i':
                config.max_iterations = std::atoll(optarg);
                break;
            case 't':
                config.max_time_seconds = std::atof(optarg);
                break;
            case 'g':
                config.num_gpus = std::atoi(optarg);
                break;
            case 's':
                config.solutions_per_gpu = std::atoi(optarg);
                break;
            case 'o':
                output_file = optarg;
                break;
            case 'q':
                config.verbose = false;
                break;
            case 'h':
                printUsage(argv[0]);
                return 0;
            default:
                printUsage(argv[0]);
                return 1;
        }
    }

    // Check for required arguments
    if (optind + 2 > argc) {
        std::cerr << "Error: Missing required arguments\n";
        printUsage(argv[0]);
        return 1;
    }

    std::string distance_matrix_path = argv[optind];
    std::string processing_times_path = argv[optind + 1];

    // Generate default output filename if not specified
    if (output_file.empty()) {
        auto t = std::time(nullptr);
        auto tm = *std::localtime(&t);
        std::ostringstream oss;
        oss << "solutions/solution_" << std::put_time(&tm, "%Y%m%d_%H%M%S") << ".json";
        output_file = oss.str();
    }

    try {
        // Load problem
        std::cout << "Loading problem..." << std::endl;
        vrp_rpd::Problem problem = vrp_rpd::loadProblem(
            distance_matrix_path,
            processing_times_path,
            num_agents,
            resources_per_agent
        );

        // Create solver and run
        std::cout << "\nStarting ALNS optimization..." << std::endl;
        vrp_rpd::ALNSSolver solver(config);
        vrp_rpd::SolutionCPU solution = solver.solve(problem);

        // Print final solution
        std::cout << "\n=== FINAL SOLUTION ===" << std::endl;
        solution.print();

        // Validate
        if (solution.validate(problem)) {
            std::cout << "\nSolution validated successfully!" << std::endl;
        } else {
            std::cout << "\nWARNING: Solution validation failed!" << std::endl;
        }

        // Print statistics
        auto stats = solver.getStatistics();
        std::cout << "\n=== STATISTICS ===" << std::endl;
        std::cout << "Total iterations: " << stats.total_iterations << std::endl;
        std::cout << "Elapsed time: " << stats.elapsed_seconds << " seconds" << std::endl;
        std::cout << "Iterations/second: "
                  << stats.total_iterations / stats.elapsed_seconds << std::endl;
        std::cout << "Initial makespan: " << stats.initial_makespan << std::endl;
        std::cout << "Final makespan: " << stats.final_makespan << std::endl;
        std::cout << "Improvement: "
                  << (1.0 - stats.final_makespan / stats.initial_makespan) * 100
                  << "%" << std::endl;

        // Create solutions directory if needed (for default path)
        if (output_file.find("solutions/") == 0) {
            mkdir("solutions", 0755);
        }

        // Extract instance name from distance matrix path
        std::string instance_name = distance_matrix_path;
        size_t last_slash = instance_name.find_last_of("/\\");
        if (last_slash != std::string::npos) {
            instance_name = instance_name.substr(last_slash + 1);
        }
        // Remove _matrix.csv suffix if present
        size_t matrix_pos = instance_name.find("_matrix");
        if (matrix_pos != std::string::npos) {
            instance_name = instance_name.substr(0, matrix_pos);
        }

        // Recompute accurate timing from route structure
        // GPU only tracks makespan/completion_times, not per-operation scheduled times
        vrp_rpd::SolutionCPU timed_solution = recomputeTiming(solution, problem);

        // Verify GPU and CPU timing match
        if (std::abs(solution.makespan - timed_solution.makespan) > 1.0f) {
            std::cout << "\nWARNING: GPU/CPU timing mismatch! GPU="
                      << solution.makespan << " CPU=" << timed_solution.makespan << std::endl;
        }

        // Save solution to file in JSON format
        saveSolutionJSON(output_file, timed_solution, problem, stats,
                         instance_name, num_agents, resources_per_agent);

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
