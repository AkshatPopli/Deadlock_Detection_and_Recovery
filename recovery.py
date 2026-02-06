"""
Recovery strategies:
 - kill lowest priority process in cycle
 - preempt resources from lowest priority process (release some/all)
 - rollback process (reset its allocation to zero and release)
"""
import numpy as np

def recover_kill_lowest_priority(sim, cycle):
    # choose victim: lowest priority == highest numeric priority value by default
    victim = max(cycle, key=lambda pid: sim.priorities[pid] if pid < len(sim.priorities) else pid)
    # release all resources and mark as finished
    sim.release_resources(victim)
    sim.finished[victim] = True  # NEW: Mark process as finished
    return victim

def recover_preempt_lowest_priority(sim, cycle):
    victim = max(cycle, key=lambda pid: sim.priorities[pid] if pid < len(sim.priorities) else pid)
    # preempt half of its allocation (ceil)
    alloc = sim.allocation[victim].copy()
    to_release = np.ceil(alloc / 2).astype(int)
    released = sim.release_resources(victim, to_release)
    return victim, released

def recover_rollback(sim, cycle):
    victim = max(cycle, key=lambda pid: sim.priorities[pid] if pid < len(sim.priorities) else pid)
    # NEW: Use enhanced rollback method
    if hasattr(sim, 'reset_process_state'):
        sim.reset_process_state(victim)
    else:
        # Fallback to simple release
        sim.release_resources(victim)
    return victim