"""
Core simulation engine: tracks Allocation, Max, Need, Available
Supports:
 - scripted requests queue
 - random requests generation
 - handling requests with/without Banker check
 - process completion tracking
"""
import numpy as np
import random
from copy import deepcopy
from collections import deque

class Simulator:
    def __init__(self, n_proc, n_res, allocation, max_claim, available, priorities=None, scripted_requests=None):
        self.n_proc = n_proc
        self.n_res = n_res
        self.allocation = np.array(allocation, dtype=int)
        self.max_claim = np.array(max_claim, dtype=int)
        self.need = np.maximum(self.max_claim - self.allocation, 0)
        self.available = np.array(available, dtype=int)
        self.priorities = priorities or list(range(n_proc))  # lower number => higher priority
        self.request_queue = deque(scripted_requests or [])
        self.use_banker = True
        
        # Track finished processes
        self.finished = [False] * n_proc
        # Store initial state for rollback
        self._initial_allocation = self.allocation.copy()
        self._initial_max_claim = self.max_claim.copy()
        self._initial_available = self.available.copy()
        self._initial_scripted_requests = deepcopy(scripted_requests or [])

    @classmethod
    def from_config(cls, cfg):
        return cls(
            n_proc=cfg["n_proc"],
            n_res=cfg["n_res"],
            allocation=cfg["allocation"],
            max_claim=cfg["max_claim"],
            available=cfg["available"],
            priorities=cfg.get("priorities"),
            scripted_requests=cfg.get("scripted_requests", [])
        )

    def enqueue_request(self, req):
        self.request_queue.append(req)

    def next_request(self):
        # Skip requests from finished processes and invalid requests
        while self.request_queue:
            req = self.request_queue.popleft()
            pid = req["pid"]
            request_vec = np.array(req["request"], dtype=int)
            
            # Skip if process is finished
            if self.finished[pid]:
                continue
                
            # Skip if request is all zeros (no resources requested)
            if np.all(request_vec == 0):
                continue
                
            # Skip if request exceeds current need
            if np.any(request_vec > self.need[pid]):
                # Re-enqueue for later (need might change)
                self.enqueue_request(req)
                continue
                
            return req
        return None

    def random_request(self):
        # Only consider unfinished processes that still have some need
        candidates = []
        for pid in range(self.n_proc):
            if not self.finished[pid] and np.any(self.need[pid] > 0):
                candidates.append(pid)
        
        if not candidates:
            return None
            
        pid = random.choice(candidates)
        
        # Generate a meaningful request (not all zeros)
        req = [0] * self.n_res
        possible_resources = []
        
        # Find resources that this process still needs
        for r in range(self.n_res):
            if self.need[pid][r] > 0:
                possible_resources.append(r)
        
        if not possible_resources:
            return None
            
        # Request at least one resource type
        chosen_res = random.choice(possible_resources)
        
        # Request between 1 and min(need, available) units
        max_possible = min(self.need[pid][chosen_res], self.available[chosen_res])
        if max_possible > 0:
            amount = random.randint(1, max_possible)
            req[chosen_res] = amount
        
        # Only return if it's a meaningful request (not all zeros)
        if np.any(np.array(req) > 0):
            return {"pid": pid, "request": req}
        else:
            return None

    def can_fulfill_immediately(self, pid, req):
        req_arr = np.array(req, dtype=int)
        return np.all(req_arr <= self.available)

    def grant_request(self, pid, req):
        req_arr = np.array(req, dtype=int)
        self.available -= req_arr
        self.allocation[pid] += req_arr
        self.need[pid] = np.maximum(self.max_claim[pid] - self.allocation[pid], 0)

    def release_resources(self, pid, to_release=None):
        if to_release is None:
            to_release = self.allocation[pid].copy()
        else:
            to_release = np.array(to_release, dtype=int)
        self.allocation[pid] = np.maximum(self.allocation[pid] - to_release, 0)
        self.available += to_release
        self.need[pid] = np.maximum(self.max_claim[pid] - self.allocation[pid], 0)
        return to_release.tolist()

    def handle_request(self, req_obj, use_banker=False):
        if req_obj is None:
            return False
            
        pid = req_obj["pid"]
        req = np.array(req_obj["request"], dtype=int)
        
        # Check if process is finished
        if self.finished[pid]:
            return False
            
        # Check if request is all zeros (no resources)
        if np.all(req == 0):
            # This is a completion signal - check if process can finish
            if np.all(self.need[pid] == 0):
                self.complete_process(pid)
                return True
            else:
                return False
            
        # Check if request exceeds current need
        if np.any(req > self.need[pid]):
            # Re-enqueue for later
            self.enqueue_request(req_obj)
            return False
            
        # Check if request exceeds available resources
        if np.any(req > self.available):
            # Cannot fulfill now - re-enqueue
            self.enqueue_request(req_obj)
            return False

        # Banker's safety check if enabled
        if use_banker:
            from algorithms.banker import banker_request_is_safe
            safe = banker_request_is_safe(self.available.copy(), self.allocation.copy(), self.need.copy(), self.n_proc, self.n_res, req_obj)
            if not safe:
                self.enqueue_request(req_obj)
                return False

        # Grant the request
        self.grant_request(pid, req)
        
        # Check if process can complete after this grant
        if np.all(self.need[pid] == 0):
            self.complete_process(pid)
            
        return True

    # Method to check if all processes are finished
    def all_finished(self):
        return all(self.finished)

    # Method to complete a specific process
    def complete_process(self, pid):
        if not self.finished[pid] and np.all(self.need[pid] == 0):
            # Release all allocated resources
            if np.any(self.allocation[pid] > 0):
                self.release_resources(pid)
            self.finished[pid] = True
            return True
        return False

    # Method to complete all processes that can be completed
    def complete_processes(self):
        completed = []
        for pid in range(self.n_proc):
            if self.complete_process(pid):
                completed.append(pid)
        return completed

    # Enhanced rollback method
    def reset_process_state(self, pid):
        """Reset process to initial state for rollback recovery"""
        # Release current resources
        self.release_resources(pid)
        
        # Reset to initial state
        self.allocation[pid] = self._initial_allocation[pid].copy()
        self.max_claim[pid] = self._initial_max_claim[pid].copy()
        self.need[pid] = np.maximum(self.max_claim[pid] - self.allocation[pid], 0)
        self.finished[pid] = False
        
        # Re-enqueue initial requests for this process
        for req in self._initial_scripted_requests:
            if req["pid"] == pid:
                self.enqueue_request(req)