"""
Improved Graph Visualization for Smart Deadlock Resolver
- Clearer layout
- Color-coded edges and nodes
- Legend and better spacing
- Shows finished processes
"""
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from algorithms.detection import detect_deadlocks_wait_for

plt.ion()  # interactive mode

class Visualizer:
    def __init__(self, simulator):
        self.sim = simulator
        self.G = nx.DiGraph()
        self.figure, self.ax = plt.subplots(figsize=(9, 7))

    def update_simulator(self, simulator):
        self.sim = simulator

    def build_graph(self):
        self.G.clear()
        n = self.sim.n_proc
        m = self.sim.n_res

        # Add nodes
        for i in range(n):
            # NEW: Include finished status in node data
            self.G.add_node(f"P{i}", type="proc", finished=getattr(self.sim, 'finished', [False]*n)[i])
        for j in range(m):
            self.G.add_node(f"R{j}", type="res")

        # Allocation edges (Resource -> Process)
        for i in range(n):
            # NEW: Skip finished processes
            if getattr(self.sim, 'finished', [False]*n)[i]:
                continue
            for j in range(m):
                units = int(self.sim.allocation[i][j])
                if units > 0:
                    self.G.add_edge(f"R{j}", f"P{i}", label=str(units), type="alloc")

        # Waiting edges (Process -> Resource)
        queued = list(self.sim.request_queue)
        for item in queued:
            pid = item["pid"]
            # NEW: Skip finished processes
            if getattr(self.sim, 'finished', [False]*n)[pid]:
                continue
            req = np.array(item["request"], dtype=int)
            for j in range(self.sim.n_res):
                if req[j] > 0:
                    self.G.add_edge(f"P{pid}", f"R{j}", label=str(req[j]), type="wait")

        # Also mark processes that still need resources not available
        for i in range(n):
            # NEW: Skip finished processes
            if getattr(self.sim, 'finished', [False]*n)[i]:
                continue
            for j in range(m):
                if self.sim.need[i][j] > 0 and self.sim.need[i][j] > self.sim.available[j]:
                    self.G.add_edge(f"P{i}", f"R{j}", label=str(int(self.sim.need[i][j])), type="wait")

    def draw(self):
        self.build_graph()
        self.ax.clear()
        G = self.G
        n = self.sim.n_proc
        m = self.sim.n_res

        # Layout: processes on left, resources on right
        pos = {}
        spacing_y = 1.5
        for i in range(n):
            pos[f"P{i}"] = (-1.5, spacing_y * (n/2 - i))
        for j in range(m):
            pos[f"R{j}"] = (1.5, spacing_y * (m/2 - j))

        # Separate nodes
        proc_nodes = [n for n, d in G.nodes(data=True) if d["type"] == "proc"]
        res_nodes = [n for n, d in G.nodes(data=True) if d["type"] == "res"]
        
        # NEW: Separate finished and active processes
        active_proc_nodes = [n for n in proc_nodes if not G.nodes[n].get("finished", False)]
        finished_proc_nodes = [n for n in proc_nodes if G.nodes[n].get("finished", False)]

        # Node colors and shapes
        # Active processes
        nx.draw_networkx_nodes(G, pos, nodelist=active_proc_nodes, node_color="#4C8BF5",
                               node_shape='o', node_size=1000, edgecolors='black', ax=self.ax)
        # Finished processes (light gray)
        nx.draw_networkx_nodes(G, pos, nodelist=finished_proc_nodes, node_color="#CCCCCC",
                               node_shape='o', node_size=1000, edgecolors='black', ax=self.ax)
        # Resources
        nx.draw_networkx_nodes(G, pos, nodelist=res_nodes, node_color="#F5A742",
                               node_shape='s', node_size=1000, edgecolors='black', ax=self.ax)

        # Node labels
        labels = {}
        for nname in G.nodes():
            if nname.startswith("P"):
                pid = int(nname[1:])
                status = " (Finished)" if getattr(self.sim, 'finished', [False]*n)[pid] else ""
                labels[nname] = f"{nname}{status}\nAlloc:{list(self.sim.allocation[pid])}\nNeed:{list(self.sim.need[pid])}"
            else:
                j = int(nname[1:])
                labels[nname] = f"{nname}\nAvail:{int(self.sim.available[j])}"
        nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=self.ax)

        # Edges
        alloc_edges = [(u, v) for u, v, d in G.edges(data=True) if d["type"] == "alloc"]
        wait_edges = [(u, v) for u, v, d in G.edges(data=True) if d["type"] == "wait"]

        nx.draw_networkx_edges(G, pos, edgelist=alloc_edges, edge_color="green",
                               width=2.5, arrowsize=20, ax=self.ax)
        nx.draw_networkx_edges(G, pos, edgelist=wait_edges, edge_color="red",
                               style="dashed", width=2.0, arrowsize=20, ax=self.ax)

        # Edge labels (resource count)
        edge_labels = {(u, v): d.get("label", "") for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                     font_color="black", font_size=8, ax=self.ax)

        # Highlight deadlocked processes
        cycles = detect_deadlocks_wait_for(self.sim)
        if cycles:
            deadlocked_nodes = {f"P{p}" for cycle in cycles for p in cycle}
            nx.draw_networkx_nodes(G, pos, nodelist=list(deadlocked_nodes),
                                   node_color="red", node_size=1100,
                                   edgecolors="black", ax=self.ax)
            self.ax.set_title("⚠️ Deadlock Detected!", color="red", fontsize=14, fontweight="bold")
        else:
            # NEW: Show if all processes are finished
            if hasattr(self.sim, 'all_finished') and self.sim.all_finished():
                self.ax.set_title("✅ All Processes Completed!", color="green", fontsize=14, fontweight="bold")
            else:
                self.ax.set_title("System State (Safe)", color="green", fontsize=14, fontweight="bold")

        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', label='Active Process',
                       markerfacecolor='#4C8BF5', markersize=10, markeredgecolor='black'),
            plt.Line2D([0], [0], marker='o', color='w', label='Finished Process',
                       markerfacecolor='#CCCCCC', markersize=10, markeredgecolor='black'),
            plt.Line2D([0], [0], marker='s', color='w', label='Resource',
                       markerfacecolor='#F5A742', markersize=10, markeredgecolor='black'),
            plt.Line2D([0], [0], color='green', lw=2, label='Allocation'),
            plt.Line2D([0], [0], color='red', lw=2, linestyle='dashed', label='Waiting')
        ]
        self.ax.legend(handles=legend_elements, loc="upper right", fontsize=8, frameon=True)

        self.ax.set_axis_off()
        self.figure.tight_layout()
        self.figure.canvas.draw()
        self.figure.canvas.flush_events()