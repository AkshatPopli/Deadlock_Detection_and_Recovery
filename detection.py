"""
Wait-for graph construction and cycle detection (deadlock detection)
We create a directed edge Pi -> Pj if Pi is waiting for a resource held by Pj.
Uses simple reasoning: if Pi has a pending request (request > available),
and some resource in that request is currently allocated to Pj (>0), we add edge Pi->Pj.
"""
import networkx as nx
import numpy as np

def detect_deadlocks_wait_for(simulator):
    """
    Returns list of cycles (each cycle is a list of process ids) or [] if none
    """
    G = nx.DiGraph()
    n = simulator.n_proc
    G.add_nodes_from(range(n))

    # To detect wait edges we need to examine queued requests.
    queued = list(simulator.request_queue)
    # Also we consider hypothetical current "requests" if some process cannot proceed due to need > available
    # We'll treat a process as waiting if it still has Need > 0 and cannot be satisfied with current available
    # For queued requests we expect dicts {"pid":..., "request": [...]}
    for item in queued:
        pid = item["pid"]
        req = np.array(item["request"], dtype=int)
        if np.any(req > simulator.available):
            # for each resource r, find processes holding that resource
            for r in range(simulator.n_res):
                if req[r] > simulator.available[r]:
                    for p in range(n):
                        if simulator.allocation[p][r] > 0:
                            G.add_edge(pid, p)

    # Also consider processes that are simply blocked (need > available) as waiting
    for pid in range(n):
        if np.any(simulator.need[pid] > simulator.available):
            for r in range(simulator.n_res):
                if simulator.need[pid][r] > simulator.available[r]:
                    for p in range(n):
                        if simulator.allocation[p][r] > 0:
                            G.add_edge(pid, p)

    cycles = list(nx.simple_cycles(G))
    return cycles
