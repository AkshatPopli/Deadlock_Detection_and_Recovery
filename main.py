"""
Entry point for Smart Deadlock Resolver
CLI + Graph visualization using networkx + matplotlib
"""
import json
import time
import os
from typing import Any, Optional
import numpy as np
import matplotlib.pyplot as plt
from simulator import Simulator
from visualization import Visualizer
from algorithms.banker import banker_request_is_safe
from algorithms.detection import detect_deadlocks_wait_for
from algorithms.recovery import recover_kill_lowest_priority, recover_preempt_lowest_priority, recover_rollback

# Initialize ML-related variables
_ML_IMPORT_ERROR = None
DeadlockMLPredictor = None
MLPredictorUnavailable = Exception
get_global_predictor = None

try:
    from ml_predictor import (
        DeadlockMLPredictor,
        MLPredictorUnavailable,
        get_global_predictor,
    )
except Exception as _ml_exc:  # pragma: no cover - optional dependency
    DeadlockMLPredictor = None  # type: ignore
    MLPredictorUnavailable = Exception  # type: ignore
    get_global_predictor = None  # type: ignore
    _ML_IMPORT_ERROR = _ml_exc

DATA_PATH = os.path.join("data", "sample_input.json")


def load_sample(path=DATA_PATH):
    with open(path, "r") as f:
        return json.load(f)


def print_matrices(sim: Simulator):
    print("\n=== System State ===")
    print("Available:", sim.available.tolist())
    print("Processes (Allocation / Max / Need / Finished):")
    for pid in range(sim.n_proc):
        status = "FINISHED" if sim.finished[pid] else "ACTIVE"
        print(f"P{pid} [{status}] Alloc:{sim.allocation[pid].tolist()}  Max:{sim.max_claim[pid].tolist()}  Need:{sim.need[pid].tolist()}")
    print("====================\n")


def autorun_simulation(sim: Simulator, viz: Visualizer, ml_detector: Optional[Any] = None):
    """
    Autorun functionality that:
    1. Checks for deadlocks before starting
    2. If deadlock detected, prompts user for recovery method
    3. After recovery, runs all processes to completion
    4. Releases all resources when processes complete
    """
    print("\n" + "="*50)
    print("AUTO-RUN MODE STARTED")
    print("="*50)
    
    # Step 1: Initial deadlock check
    print("\n1. Performing initial deadlock check...")
    cycles = detect_deadlocks_wait_for(sim)

    if ml_detector:
        try:
            ml_prediction = ml_detector.predict(sim)
            status = "DEADLOCK" if ml_prediction.is_deadlock else "SAFE"
            confidence = (
                f" (probability {ml_prediction.probability:.2%})"
                if ml_prediction.probability is not None
                else ""
            )
            print(f"[ML] Prediction: {status}{confidence}")
        except Exception as exc:
            print(f"[WARNING] ML prediction unavailable: {exc}")
            ml_detector = None
    
    # Step 2: Handle deadlock if detected
    while cycles:
        print("\n[ERROR] DEADLOCK DETECTED!")
        print("Deadlock cycles:")
        for i, cycle in enumerate(cycles):
            print(f"  Cycle {i+1}: {' -> '.join([f'P{p}' for p in cycle])}")
        
        print("\nChoose recovery method:")
        print("  kill     - Kill lowest priority process in cycle")
        print("  preempt  - Preempt resources from lowest priority process") 
        print("  rollback - Rollback lowest priority process to initial state")
        
        method = input("Recovery method (kill/preempt/rollback): ").strip().lower()
        
        if method in ["kill", "preempt", "rollback"]:
            # Apply recovery to first cycle
            first_cycle = cycles[0]
            if method == "kill":
                victim = recover_kill_lowest_priority(sim, first_cycle)
                print(f"[OK] Killed process P{victim}")
            elif method == "preempt":
                victim, released = recover_preempt_lowest_priority(sim, first_cycle)
                print(f"[OK] Preempted resources {released} from P{victim}")
            elif method == "rollback":
                victim = recover_rollback(sim, first_cycle)
                print(f"[OK] Rolled back P{victim} to initial state")
            
            # Update visualization
            viz.draw()
            plt.pause(1.0)
            
            # Re-check for deadlocks
            cycles = detect_deadlocks_wait_for(sim)
        else:
            print("[ERROR] Invalid recovery method. Please try again.")
    
    print("[OK] No deadlock detected. Proceeding with process execution...")
    
    # Step 3: Run processes to completion
    print("\n2. Running processes to completion...")
    step_count = 0
    max_steps = 100  # Safety limit to prevent infinite loops
    
    while not sim.all_finished() and step_count < max_steps:
        step_count += 1
        print(f"\n--- Step {step_count} ---")
        
        # Get next request
        req = sim.next_request()
        if req is None:
            req = sim.random_request()
        
        if req is None:
            print("No meaningful requests available. Checking for process completions...")
            completed = sim.complete_processes()
            if completed:
                for pid in completed:
                    print(f"[SUCCESS] Process P{pid} completed and released all resources!")
            else:
                print("No processes can complete at this time.")
            viz.draw()
            plt.pause(0.5)
            continue
        
        print(f"Processing: P{req['pid']} requests {req['request']}")
        
        # Try to handle request
        granted = sim.handle_request(req, use_banker=sim.use_banker)
        
        if granted:
            print(f"[OK] Request granted for P{req['pid']}")
            # Check if process completed after this grant
            if sim.finished[req['pid']]:
                print(f"[SUCCESS] Process P{req['pid']} completed after this grant!")
        else:
            print(f"[ERROR] Request denied for P{req['pid']}")
        
        # Update visualization
        viz.draw()
        plt.pause(0.8)

        # Check for runtime deadlocks
        cycles = detect_deadlocks_wait_for(sim)
        if ml_detector:
            try:
                ml_prediction = ml_detector.predict(sim)
                status = "DEADLOCK" if ml_prediction.is_deadlock else "SAFE"
                confidence = (
                    f" (probability {ml_prediction.probability:.2%})"
                    if ml_prediction.probability is not None
                    else ""
                )
                print(f"[ML] Prediction: {status}{confidence}")
            except Exception as exc:
                print(f"[WARNING] ML prediction unavailable: {exc}")
                ml_detector = None
        if cycles:
            print("\n[WARNING] Deadlock detected during runtime! Stopping execution.")
            break
    
    # Step 4: Final status
    print("\n" + "="*50)
    print("AUTO-RUN COMPLETED")
    print("="*50)
    
    if sim.all_finished():
        print("[SUCCESS] ALL PROCESSES COMPLETED SUCCESSFULLY!")
        print("All resources have been released.")
    else:
        print("[ERROR] Some processes did not complete.")
        unfinished = [f"P{pid}" for pid in range(sim.n_proc) if not sim.finished[pid]]
        print(f"Unfinished processes: {', '.join(unfinished)}")
        print(f"Remaining steps before safety limit: {max_steps - step_count}")
    
    print_matrices(sim)
    viz.draw()
    plt.pause(3.0)


def run_cli():
    cfg = load_sample()
    sim = Simulator.from_config(cfg)
    viz = Visualizer(sim)

    ml_detector = None
    if _ML_IMPORT_ERROR is not None:
        print("[WARNING] ML deadlock detector could not be imported.")
        print(f"    Details: {_ML_IMPORT_ERROR}")
    elif get_global_predictor is not None:
        try:
            ml_detector = get_global_predictor()
            # Check if model is available (this may trigger lazy loading)
            if not ml_detector.available:
                print("[WARNING] ML deadlock detector not available (model file missing or load failed).")
                ml_detector = None
        except Exception as exc:
            ml_detector = None
            print(f"[WARNING] ML deadlock detector initialisation failed: {exc}")

    plt.ion()  # enable interactive mode

    print("Smart Deadlock Resolver")
    print("=======================")
    viz.draw()

    print("Smart Deadlock Resolver")
    print("=======================")
    menu = """
Commands:
  step                -> simulate one request (random/scripted)
  run                 -> run continuously
  autorun             -> Auto-detect deadlocks, recover, and run to completion
  pause               -> stop continuous run
  show                -> print matrices
  detect              -> detect deadlocks (wait-for graph)
  mldetect            -> predict deadlock using ML model (if available)
  banker              -> attempt to grant next request using Banker's check (avoidance)
  recover [method]    -> recover from detected deadlock. method: kill | preempt | rollback
  addreq p r0 r1 ...  -> manually add a request by process p (list of ints)
  reset               -> reset to sample scenario
  quit                -> exit
"""
    print(menu)

    while True:
        cmd = input(">>> ").strip()
        if cmd == "quit":
            print("Exiting...")
            break
        elif cmd == "show":
            print_matrices(sim)
        elif cmd == "step":
            req = sim.next_request()
            if req is None:
                print("No more scripted requests; generating random request.")
                req = sim.random_request()
            if req is None:
                print("No meaningful random request could be generated.")
                sim.complete_processes()
                print_matrices(sim)
                continue
            print("Request:", req)
            granted = sim.handle_request(req, use_banker=False)
            print("Granted?" , granted)
            print_matrices(sim)
        elif cmd == "autorun":
            autorun_simulation(sim, viz, ml_detector)
        elif cmd == "run":
            print("Running continuously (press Ctrl+C to stop)...")
            try:
                step_count = 0
                max_steps = 50
                while step_count < max_steps:
                    req = sim.next_request()
                    if req is None:
                        req = sim.random_request()
                    if req is None:
                        print("No meaningful requests. Checking completions...")
                        sim.complete_processes()
                        step_count += 1
                        time.sleep(1.0)
                        continue
                        
                    print("Request:", req)
                    if sim.use_banker:
                        granted = sim.handle_request(req, use_banker=True)
                    else:
                        granted = sim.handle_request(req, use_banker=False)
                    print("Granted?", granted)
                    print_matrices(sim)
                    time.sleep(1.0)
                    step_count += 1
            except KeyboardInterrupt:
                print("\nStopped continuous run.")
        elif cmd == "pause":
            print("Use Ctrl+C during 'run' to pause.")
        elif cmd == "detect":
            cycles = detect_deadlocks_wait_for(sim)
            if not cycles:
                print("No deadlock detected.")
            else:
                print("Deadlock cycles detected:")
                for cyc in cycles:
                    print(" -> ".join([f"P{p}" for p in cyc]))
        elif cmd == "mldetect":
            if ml_detector is None:
                print("ML detector unavailable. Ensure the model file and dependencies exist.")
            elif not ml_detector.available:
                print("ML detector unavailable. Model file missing or load failed.")
            else:
                try:
                    prediction = ml_detector.predict(sim)
                    status = "DEADLOCK" if prediction.is_deadlock else "SAFE"
                    confidence = (
                        f" (probability {prediction.probability:.2%})"
                        if prediction.probability is not None
                        else ""
                    )
                    print(f"[ML] Prediction: {status}{confidence}")
                except Exception as exc:
                    print(f"ML prediction failed: {exc}")
        elif cmd.startswith("recover"):
            parts = cmd.split()
            method = (parts[1] if len(parts) > 1 else "kill")
            cycles = detect_deadlocks_wait_for(sim)
            if not cycles:
                print("No deadlock to recover from.")
            else:
                if method == "kill":
                    victim = recover_kill_lowest_priority(sim, cycles[0])
                    print(f"Killed process P{victim} to break deadlock.")
                elif method == "preempt":
                    victim, res_released = recover_preempt_lowest_priority(sim, cycles[0])
                    print(f"Preempted resources {res_released} from P{victim}.")
                elif method == "rollback":
                    victim = recover_rollback(sim, cycles[0])
                    print(f"Rolled back P{victim}.")
                else:
                    print("Unknown recovery method. Use kill | preempt | rollback")
            print_matrices(sim)
        elif cmd == "banker":
            req = sim.next_request() or sim.random_request()
            if req is None:
                print("No meaningful request available.")
                continue
            print("Testing request with Banker:", req)
            safe = banker_request_is_safe(sim.available.copy(), sim.allocation.copy(), sim.need.copy(), sim.n_proc, sim.n_res, req)
            print("Safe to grant?" , safe)
            if safe:
                sim.handle_request(req, use_banker=True)
                print("Granted by Banker.")
            else:
                print("Denied by Banker (unsafe).")
            print_matrices(sim)
        elif cmd.startswith("addreq"):
            parts = cmd.split()
            if len(parts) < 3:
                print("Usage: addreq p r0 r1 ...")
            else:
                p = int(parts[1])
                vec = [int(x) for x in parts[2:]]
                if len(vec) != sim.n_res:
                    print(f"Request length should be {sim.n_res}")
                else:
                    # Don't allow zero requests
                    if np.all(np.array(vec) == 0):
                        print("Cannot add zero request. Process will complete when need is zero.")
                    else:
                        sim.enqueue_request({"pid": p, "request": vec})
                        print("Request enqueued.")
        elif cmd == "reset":
            cfg = load_sample()
            sim = Simulator.from_config(cfg)
            viz.update_simulator(sim)
            print("Reset to sample.")
        else:
            print("Unknown command.")
            print(menu)


if __name__ == "__main__":
    run_cli()