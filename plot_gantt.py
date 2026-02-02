#!/usr/bin/env python3
"""
Generate Gantt charts for VRP-RPD solutions.
Shows timeline of operations for each agent.
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import sys

# Colors for different operation types
COLORS = {
    'travel': '#4a90d9',      # blue - traveling
    'drop': '#e74c3c',        # red - drop-off
    'pick': '#2ecc71',        # green - pick-up
    'wait': '#f39c12',        # orange - waiting for processing
    'depot': '#95a5a6',       # gray - at depot
}

def load_solution(filepath):
    """Load a solution from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)

def extract_timeline(solution):
    """Extract detailed timeline for each agent from solution."""
    timelines = []

    for route in solution['routes']:
        agent_id = route['agent']
        stops = route['stops']
        events = []

        prev_time = 0
        prev_node = 0

        for i, stop in enumerate(stops):
            time = stop['time']
            node = stop['node']
            op = stop['op']

            # Travel segment (if time gap and not first stop)
            if i > 0 and time > prev_time:
                # Check if there's waiting involved
                travel_end = time  # Simplified - actual travel time would need distance data
                events.append({
                    'type': 'travel',
                    'start': prev_time,
                    'end': time,
                    'from': prev_node,
                    'to': node,
                    'label': f'{prev_node}→{node}'
                })

            # Operation at stop
            if node == 0:
                # Depot
                events.append({
                    'type': 'depot',
                    'start': time,
                    'end': time + 0.1,  # Small marker
                    'node': node,
                    'op': op,
                    'label': 'Depot'
                })
            else:
                events.append({
                    'type': 'drop' if op == 'D' else 'pick',
                    'start': time,
                    'end': time + 0.1,  # Small marker for instant operation
                    'node': node,
                    'op': op,
                    'label': f'{op}{node}'
                })

            prev_time = time
            prev_node = node

        timelines.append({
            'agent': agent_id,
            'events': events,
            'finish_time': route['finish_time'],
            'travel_time': route['travel_time']
        })

    return timelines

def plot_gantt(ax, solution, title):
    """Plot Gantt chart for a solution."""
    timelines = extract_timeline(solution)
    makespan = solution['makespan']
    n_agents = len(timelines)

    bar_height = 0.6

    for timeline in timelines:
        agent = timeline['agent']
        y_pos = n_agents - agent - 1  # Reverse so agent 0 is at top

        events = timeline['events']
        prev_end = 0

        for event in events:
            start = event['start']
            end = event['end']
            etype = event['type']

            # Draw travel as filled bar
            if etype == 'travel':
                duration = end - start
                ax.barh(y_pos, duration, left=start, height=bar_height,
                       color=COLORS['travel'], alpha=0.7, edgecolor='none')

            # Draw operations as markers
            elif etype in ['drop', 'pick']:
                marker = 'v' if etype == 'drop' else '^'
                color = COLORS[etype]
                ax.scatter([start], [y_pos], marker=marker, s=80, c=color,
                          zorder=5, edgecolors='black', linewidths=0.5)

                # Add node label
                if event['node'] != 0:
                    ax.annotate(str(event['node']), (start, y_pos + 0.35),
                               fontsize=5, ha='center', va='bottom')

            elif etype == 'depot':
                ax.scatter([start], [y_pos], marker='s', s=60, c=COLORS['depot'],
                          zorder=5, edgecolors='black', linewidths=0.5)

        # Draw finish line for this agent
        finish = timeline['finish_time']
        ax.plot([finish, finish], [y_pos - bar_height/2, y_pos + bar_height/2],
               'k-', linewidth=2)

    # Draw makespan line
    ax.axvline(x=makespan, color='red', linestyle='--', linewidth=2, label=f'Makespan: {makespan:.0f}')

    # Formatting
    ax.set_yticks(range(n_agents))
    ax.set_yticklabels([f'Agent {n_agents - i - 1}' for i in range(n_agents)])
    ax.set_xlabel('Time')
    ax.set_title(f'{title}\nMakespan: {makespan:.0f}', fontsize=11)
    ax.set_xlim(0, makespan * 1.05)
    ax.grid(True, axis='x', alpha=0.3)

    # Legend
    legend_elements = [
        mpatches.Patch(color=COLORS['travel'], label='Travel', alpha=0.7),
        plt.Line2D([0], [0], marker='v', color='w', markerfacecolor=COLORS['drop'],
                   markersize=10, label='Drop-off', markeredgecolor='black'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor=COLORS['pick'],
                   markersize=10, label='Pick-up', markeredgecolor='black'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=COLORS['depot'],
                   markersize=10, label='Depot', markeredgecolor='black'),
        plt.Line2D([0], [0], color='red', linestyle='--', label=f'Makespan'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

def plot_detailed_gantt(ax, solution, title):
    """Plot more detailed Gantt chart showing individual segments."""
    routes = solution['routes']
    makespan = solution['makespan']
    n_agents = len(routes)

    bar_height = 0.7

    for route in routes:
        agent = route['agent']
        y_pos = n_agents - agent - 1
        stops = route['stops']

        # Process stops to create segments
        segments = []
        for i in range(len(stops) - 1):
            s1, s2 = stops[i], stops[i+1]
            t1, t2 = s1['time'], s2['time']

            if t2 > t1:
                segments.append({
                    'start': t1,
                    'end': t2,
                    'from_node': s1['node'],
                    'to_node': s2['node'],
                    'from_op': s1['op'],
                    'to_op': s2['op']
                })

        # Draw segments
        for seg in segments:
            duration = seg['end'] - seg['start']
            color = COLORS['travel']

            ax.barh(y_pos, duration, left=seg['start'], height=bar_height,
                   color=color, alpha=0.6, edgecolor='darkblue', linewidth=0.5)

            # Add node labels at segment boundaries
            if seg['from_node'] != 0:
                marker = 'v' if seg['from_op'] == 'D' else '^'
                mcolor = COLORS['drop'] if seg['from_op'] == 'D' else COLORS['pick']
                ax.scatter([seg['start']], [y_pos], marker=marker, s=50, c=mcolor,
                          zorder=5, edgecolors='black', linewidths=0.5)

        # Mark final stop
        if stops:
            last = stops[-1]
            if last['node'] == 0:
                ax.scatter([last['time']], [y_pos], marker='s', s=50, c=COLORS['depot'],
                          zorder=5, edgecolors='black', linewidths=0.5)

        # Agent completion time label
        finish = route['finish_time']
        ax.annotate(f'{finish:.0f}', (finish + makespan*0.01, y_pos),
                   fontsize=8, va='center')

    # Makespan line
    ax.axvline(x=makespan, color='red', linestyle='--', linewidth=2)

    # Formatting
    ax.set_yticks(range(n_agents))
    ax.set_yticklabels([f'Agent {n_agents - i - 1}\n({routes[n_agents-i-1]["finish_time"]:.0f})'
                        for i in range(n_agents)], fontsize=9)
    ax.set_xlabel('Time')
    ax.set_title(f'{title}\nMakespan: {makespan:.0f}', fontsize=11)
    ax.set_xlim(0, makespan * 1.1)
    ax.grid(True, axis='x', alpha=0.3)

    # Legend
    legend_elements = [
        mpatches.Patch(color=COLORS['travel'], label='Travel/Activity', alpha=0.6),
        plt.Line2D([0], [0], marker='v', color='w', markerfacecolor=COLORS['drop'],
                   markersize=8, label='Drop-off', markeredgecolor='black'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor=COLORS['pick'],
                   markersize=8, label='Pick-up', markeredgecolor='black'),
        plt.Line2D([0], [0], color='red', linestyle='--', label='Makespan'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

def main():
    if len(sys.argv) < 2:
        print("Usage: python plot_gantt.py <solution1.json> [solution2.json] [output.png]")
        sys.exit(1)

    solution_files = []
    output_file = "gantt_comparison.png"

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
            name = f.split('/')[-1].replace('.json', '')
            titles.append(name)
            print(f"Loaded {f}: makespan={sol['makespan']}")
        except Exception as e:
            print(f"Error loading {f}: {e}")
            sys.exit(1)

    # Create figure
    n_solutions = len(solutions)
    fig, axes = plt.subplots(n_solutions, 1, figsize=(14, 4*n_solutions))

    if n_solutions == 1:
        axes = [axes]

    # Plot each solution
    for i, (sol, title) in enumerate(zip(solutions, titles)):
        plot_detailed_gantt(axes[i], sol, title)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nSaved Gantt chart to: {output_file}")

    # Summary
    print("\n=== Timeline Summary ===")
    for sol, title in zip(solutions, titles):
        print(f"\n{title}:")
        print(f"  Makespan: {sol['makespan']:.0f}")
        for route in sol['routes']:
            print(f"  Agent {route['agent']}: finish={route['finish_time']:.0f}, "
                  f"travel={route['travel_time']:.0f}, "
                  f"ops={len(route['stops'])-2}")  # -2 for depot start/end

if __name__ == '__main__':
    main()
