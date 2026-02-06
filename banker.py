"""
Banker's algorithm implementation: safety check for a single request
available, allocation, need are numpy arrays
req_obj: {"pid": pid, "request": [ ... ]}
"""
import numpy as np

def banker_request_is_safe(available, allocation, need, n_proc, n_res, req_obj):
    pid = req_obj["pid"]
    req = np.array(req_obj["request"], dtype=int)

    # Step 0: Basic check
    if np.any(req > need[pid]):
        return False
    if np.any(req > available):
        return False

    # pretend to allocate
    avail = available.copy()
    alloc = allocation.copy()
    nd = need.copy()

    avail = avail - req
    alloc[pid] = alloc[pid] + req
    nd[pid] = nd[pid] - req

    finish = [False] * n_proc
    work = avail.copy()

    # Safety algorithm
    changed = True
    while changed:
        changed = False
        for i in range(n_proc):
            if not finish[i]:
                if np.all(nd[i] <= work):
                    work = work + alloc[i]
                    finish[i] = True
                    changed = True

    return all(finish)
