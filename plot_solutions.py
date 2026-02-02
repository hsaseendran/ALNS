#!/usr/bin/env python3
"""
Visualize VRP-RPD solutions for berlin52 instance.
Plots routes for each agent with different colors.
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import sys

# Berlin52 coordinates from TSPLIB (node 0 = depot, nodes 1-51 = customers)
BERLIN52_COORDS = [
    (565, 575),   # 0 - depot
    (25, 185),    # 1
    (345, 750),   # 2
    (945, 685),   # 3
    (845, 655),   # 4
    (880, 660),   # 5
    (25, 230),    # 6
    (525, 1000),  # 7
    (580, 1175),  # 8
    (650, 1130),  # 9
    (1605, 620),  # 10
    (1220, 580),  # 11
    (1465, 200),  # 12
    (1530, 5),    # 13
    (845, 680),   # 14
    (725, 370),   # 15
    (145, 665),   # 16
    (415, 635),   # 17
    (510, 875),   # 18
    (560, 365),   # 19
    (300, 465),   # 20
    (520, 585),   # 21
    (480, 415),   # 22
    (835, 625),   # 23
    (975, 580),   # 24
    (1215, 245),  # 25
    (1320, 315),  # 26
    (1250, 400),  # 27
    (660, 180),   # 28
    (410, 250),   # 29
    (420, 555),   # 30
    (575, 665),   # 31
    (1150, 1160), # 32
    (700, 580),   # 33
    (685, 595),   # 34
    (685, 610),   # 35
    (770, 610),   # 36
    (795, 645),   # 37
    (720, 635),   # 38
    (760, 650),   # 39
    (475, 960),   # 40
    (95, 260),    # 41
    (875, 920),   # 42
    (700, 500),   # 43
    (555, 815),   # 44
    (830, 485),   # 45
    (1170, 65),   # 46
    (830, 610),   # 47
    (605, 625),   # 48
    (595, 360),   # 49
    (1340, 725),  # 50
    (1740, 245),  # 51
]

# Colors for different agents
AGENT_COLORS = [
    '#e41a1c',  # red
    '#377eb8',  # blue
    '#4daf4a',  # green
    '#984ea3',  # purple
    '#ff7f00',  # orange
    '#ffff33',  # yellow
    '#a65628',  # brown
    '#f781bf',  # pink
]

def load_solution(filepath):
    """Load a solution from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def extract_routes(solution):
    """Extract route sequences from solution."""
    routes = []
    for route in solution['routes']:
        agent_id = route['agent']
        stops = route['stops']
        # Extract node sequence (skip depot at start/end)
        nodes = [stop['node'] for stop in stops]
        routes.append({
            'agent': agent_id,
            'nodes': nodes,
            'finish_time': route['finish_time'],
            'travel_time': route['travel_time']
        })
    return routes

def plot_solution(ax, solution, title, coords=BERLIN52_COORDS):
    """Plot a single solution on the given axes."""
    routes = extract_routes(solution)

    # Plot all customer locations
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]

    # Plot depot (larger, black)
    ax.scatter([coords[0][0]], [coords[0][1]], c='black', s=200, marker='s',
               zorder=5, label='Depot')

    # Plot customers (smaller, gray)
    ax.scatter(xs[1:], ys[1:], c='lightgray', s=50, marker='o', zorder=3)

    # Add node labels
    for i, (x, y) in enumerate(coords):
        ax.annotate(str(i), (x, y), fontsize=6, ha='center', va='center', zorder=6)

    # Plot routes for each agent
    legend_handles = []
    for route in routes:
        agent = route['agent']
        nodes = route['nodes']
        color = AGENT_COLORS[agent % len(AGENT_COLORS)]

        # Draw route lines
        for i in range(len(nodes) - 1):
            n1, n2 = nodes[i], nodes[i+1]
            x1, y1 = coords[n1]
            x2, y2 = coords[n2]
            ax.plot([x1, x2], [y1, y2], c=color, linewidth=1.5, alpha=0.7, zorder=2)

            # Draw arrow at midpoint
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = x2 - x1, y2 - y1
            length = np.sqrt(dx*dx + dy*dy)
            if length > 0:
                ax.annotate('', xy=(mid_x + dx*0.1, mid_y + dy*0.1),
                           xytext=(mid_x - dx*0.1, mid_y - dy*0.1),
                           arrowprops=dict(arrowstyle='->', color=color, lw=1),
                           zorder=4)

        # Create legend entry
        patch = mpatches.Patch(color=color,
                              label=f'Agent {agent} (finish: {route["finish_time"]:.0f})')
        legend_handles.append(patch)

    ax.set_title(f"{title}\nMakespan: {solution['makespan']:.1f}", fontsize=10)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.legend(handles=legend_handles, loc='upper left', fontsize=7)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

def main():
    if len(sys.argv) < 2:
        print("Usage: python plot_solutions.py <solution1.json> [solution2.json] [output.png]")
        print("\nExample:")
        print("  python plot_solutions.py improved_test.json berlin52_base_soln.json comparison.png")
        sys.exit(1)

    solution_files = []
    output_file = "solution_comparison.png"

    for arg in sys.argv[1:]:
        if arg.endswith('.json'):
            solution_files.append(arg)
        elif arg.endswith('.png'):
            output_file = arg

    if len(solution_files) == 0:
        print("Error: No solution files provided")
        sys.exit(1)

    # Load solutions
    solutions = []
    titles = []
    for f in solution_files:
        try:
            sol = load_solution(f)
            solutions.append(sol)
            # Extract title from filename
            name = f.split('/')[-1].replace('.json', '')
            titles.append(name)
            print(f"Loaded {f}: makespan={sol['makespan']}, "
                  f"agents={sol['problem']['n_agents']}, "
                  f"resources={sol['problem']['resources_per_agent']}")
        except Exception as e:
            print(f"Error loading {f}: {e}")
            sys.exit(1)

    # Create figure
    n_solutions = len(solutions)
    fig, axes = plt.subplots(1, n_solutions, figsize=(8*n_solutions, 8))

    if n_solutions == 1:
        axes = [axes]

    # Plot each solution
    for i, (sol, title) in enumerate(zip(solutions, titles)):
        plot_solution(axes[i], sol, title)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nSaved plot to: {output_file}")

    # Also show summary
    print("\n=== Solution Comparison ===")
    for sol, title in zip(solutions, titles):
        print(f"\n{title}:")
        print(f"  Makespan: {sol['makespan']:.1f}")
        print(f"  Total travel: {sol.get('total_travel_cost', 'N/A')}")
        print(f"  Agents: {sol['problem']['n_agents']}")
        print(f"  Resources/agent: {sol['problem']['resources_per_agent']}")

if __name__ == '__main__':
    main()
