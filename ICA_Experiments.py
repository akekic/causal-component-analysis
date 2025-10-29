#!/usr/bin/env python3
"""
Run 3 ICA experiments with 3 training seeds
ICA uses graph-4-8 DGP with 3 nonlinearities in the true mixing function

Corresponds to Figures 4(b) and 4(f)
"""

import subprocess
import sys
import json
from datetime import datetime, timedelta
from pathlib import Path
import time
import wandb

# WandB configuration
WANDB_PROJECT = "cca-experiments-1"
WANDB_ENTITY = "emilydogbatse2020"

# Custom output directory
OUTPUT_DIR = Path("experiments/cauca/results/ICA_output_3_runs")

def format_duration(seconds):
    """Format duration in readable format."""
    return str(timedelta(seconds=int(seconds)))

def run_single_experiment(seed, training_seed, run_number, total_runs):
    """Run a single ICA experiment"""
    
    experiment_tag = f"ica_3nonlin"
    
    print(f"\n{'='*80}")
    print(f"RUN {run_number}/{total_runs}: ICA with 3 Nonlinearities")
    print(f"Data Seed: {seed} | Training Seed: {training_seed}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")
    
    cmd = [
        "python", "-m", "experiments.cauca.main",
        "--seed", str(seed),
        "--training-seed", str(training_seed),
        "--model", "nonlinear",
        "--batch-size", "4096",
        "--lr", "5e-4",
        "--max-epochs", "100",
        "--k-flows", "12",
        "--dgp", "graph-4-8",
        "--n-nonlinearities", "3",
        "--lr-scheduler", "cosine",
        "--lr-min", "1e-7",
        "--accelerator", "gpu",
        "--wandb"
    ]
    
    if WANDB_PROJECT:
        cmd.extend(["--wandb-project", WANDB_PROJECT])
    
    run_name = f"{experiment_tag}_seed{seed}_tseed{training_seed}"
    print(f"WandB Run: {run_name}")
    print(f"Command: {' '.join(cmd)}\n")
    
    # Start timer
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False, text=True)
        
        # Calculate duration
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"\n{'='*80}")
        print(f"✓ RUN {run_number}/{total_runs} COMPLETED")
        print(f"Duration: {format_duration(duration)}")
        print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*80}\n")
        
        return {
            "run_number": run_number,
            "seed": seed,
            "training_seed": training_seed,
            "dgp": "graph-4-8",
            "n_nonlinearities": 3,
            "status": "success",
            "start_time": datetime.fromtimestamp(start_time).isoformat(),
            "end_time": datetime.fromtimestamp(end_time).isoformat(),
            "duration_seconds": duration,
            "duration_formatted": format_duration(duration),
            "wandb_run_name": run_name
        }
        
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"\n{'='*80}")
        print(f"✗ RUN {run_number}/{total_runs} FAILED")
        print(f"Duration before failure: {format_duration(duration)}")
        print(f"Error: {e}")
        print(f"{'='*80}\n")
        
        return {
            "run_number": run_number,
            "seed": seed,
            "training_seed": training_seed,
            "dgp": "graph-4-8",
            "n_nonlinearities": 3,
            "status": "failed",
            "error": str(e),
            "start_time": datetime.fromtimestamp(start_time).isoformat(),
            "end_time": datetime.fromtimestamp(end_time).isoformat(),
            "duration_seconds": duration,
            "duration_formatted": format_duration(duration)
        }


def print_time_estimate(total_runs, avg_duration=None):
    """Print estimated time to completion."""
    if avg_duration is None:
        # Default estimates
        print("\n" + "="*80)
        print("ESTIMATED TIME TO COMPLETION")
        print("="*80)
        print(f"Total runs: {total_runs}")
        print("\nEstimated time per run:")
        print("  Fast (with good GPU):    15-20 minutes")
        print("  Average (with GPU):      20-30 minutes")
        print("  Slow (CPU or old GPU):   30-60 minutes")
        print("\nTotal estimated time:")
        print(f"  Best case:    {format_duration(total_runs * 15 * 60)} - {format_duration(total_runs * 20 * 60)}")
        print(f"  Average case: {format_duration(total_runs * 20 * 60)} - {format_duration(total_runs * 30 * 60)}")
        print(f"  Worst case:   {format_duration(total_runs * 30 * 60)} - {format_duration(total_runs * 60 * 60)}")
        print("="*80 + "\n")
    else:
        # Use actual average from completed runs
        remaining_time = avg_duration * total_runs
        eta = datetime.now() + timedelta(seconds=remaining_time)
        print(f"   Average time per run: {format_duration(avg_duration)}")
        print(f"   Estimated time remaining: {format_duration(remaining_time)}")
        print(f"   Estimated completion: {eta.strftime('%Y-%m-%d %H:%M:%S')}\n")


def main():
    """Run 3 ICA experiments with different training seeds"""
    
    print("\n" + "="*80)
    print("ICA Experiments: 3 Nonlinearities in Mixing Function")
    print("Corresponds to Figures 4(b) and 4(f)")
    print("="*80)
    print("Configuration:")
    print("  - Model: nonlinear ICA")
    print("  - DGP: graph-4-8 (ICA setting)")
    print("  - Nonlinearities: 3")
    print("  - Max epochs: 100")
    print("  - Data seed: 0")
    print("  - Training seeds: 0, 1, 2")
    print("\nExperiments to run:")
    print("  - 1 data seed × 3 training seeds = 3 runs")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("="*80)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check WandB authentication
    try:
        wandb_api = wandb.Api()
        print(f"\n✓ WandB authenticated")
        print(f"  Project: {WANDB_PROJECT}\n")
    except Exception as e:
        print(f"\n⚠ WandB authentication issue: {e}")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    # Configuration
    data_seed = 0
    training_seeds = [0, 1, 2]
    
    total_runs = len(training_seeds)
    
    # Print time estimates
    print_time_estimate(total_runs)
    
    print(f"About to run {total_runs} ICA experiments.")
    confirm = input("Continue? (y/n): ")
    if confirm.lower() != 'y':
        print("Aborted.")
        sys.exit(0)
    
    # Run all experiments
    results = []
    overall_start_time = time.time()
    
    for run_number, training_seed in enumerate(training_seeds, start=1):
        # Calculate and show progress
        if run_number > 1:
            completed_results = [r for r in results if r['status'] == 'success']
            if completed_results:
                avg_duration = sum(r['duration_seconds'] for r in completed_results) / len(completed_results)
                remaining_runs = total_runs - run_number + 1
                print_time_estimate(remaining_runs, avg_duration)
        
        result = run_single_experiment(
            seed=data_seed,
            training_seed=training_seed,
            run_number=run_number,
            total_runs=total_runs
        )
        results.append(result)
        
        # Save intermediate progress with timing
        progress_file = OUTPUT_DIR / "progress.json"
        elapsed_time = time.time() - overall_start_time
        completed_runs = [r for r in results if r['status'] == 'success']
        
        progress_data = {
            "completed_runs": run_number,
            "total_runs": total_runs,
            "successful_runs": len(completed_runs),
            "failed_runs": sum(1 for r in results if r['status'] == 'failed'),
            "elapsed_time_seconds": elapsed_time,
            "elapsed_time_formatted": format_duration(elapsed_time),
            "last_update": datetime.now().isoformat(),
            "results": results
        }
        
        if completed_runs:
            avg_duration = sum(r['duration_seconds'] for r in completed_runs) / len(completed_runs)
            remaining_runs = total_runs - run_number
            estimated_remaining = avg_duration * remaining_runs
            progress_data["average_time_per_run"] = format_duration(avg_duration)
            progress_data["estimated_time_remaining"] = format_duration(estimated_remaining)
            progress_data["estimated_completion"] = (datetime.now() + timedelta(seconds=estimated_remaining)).isoformat()
        
        with open(progress_file, 'w') as f:
            json.dump(progress_data, f, indent=2)
    
    overall_end_time = time.time()
    total_duration = overall_end_time - overall_start_time
    
    # Print summary with detailed timing
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    print(f"Total runs: {len(results)}")
    print(f"Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"Failed: {sum(1 for r in results if r['status'] == 'failed')}")
    print(f"\nTiming:")
    print(f"  Total duration: {format_duration(total_duration)}")
    print(f"  Started:  {datetime.fromtimestamp(overall_start_time).strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Finished: {datetime.fromtimestamp(overall_end_time).strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Calculate average time per experiment
    successful_results = [r for r in results if r['status'] == 'success']
    if successful_results:
        avg_time = sum(r['duration_seconds'] for r in successful_results) / len(successful_results)
        min_time = min(r['duration_seconds'] for r in successful_results)
        max_time = max(r['duration_seconds'] for r in successful_results)
        print(f"\nPer-run timing:")
        print(f"  Average: {format_duration(avg_time)}")
        print(f"  Fastest: {format_duration(min_time)}")
        print(f"  Slowest: {format_duration(max_time)}")
    
    print("\nDetailed results:")
    for result in results:
        status_symbol = "✓" if result['status'] == 'success' else "✗"
        duration_str = result.get('duration_formatted', 'N/A')
        print(f"  {status_symbol} Run {result['run_number']}: "
              f"training_seed={result['training_seed']}, "
              f"time={duration_str}")
    print("="*80 + "\n")
    
    # Save final summary
    summary_file = OUTPUT_DIR / "ica_experiments_summary.json"
    with open(summary_file, 'w') as f:
        json.dump({
            "experiment": "ica_3_nonlinearities",
            "figure": "Figures 4(b) and 4(f)",
            "dgp": "graph-4-8",
            "n_nonlinearities": 3,
            "max_epochs": 100,
            "data_seed": data_seed,
            "training_seeds": training_seeds,
            "total_runs": len(results),
            "successful_runs": sum(1 for r in results if r['status'] == 'success'),
            "failed_runs": sum(1 for r in results if r['status'] == 'failed'),
            "start_time": datetime.fromtimestamp(overall_start_time).isoformat(),
            "end_time": datetime.fromtimestamp(overall_end_time).isoformat(),
            "duration_seconds": total_duration,
            "duration_formatted": format_duration(total_duration),
            "average_time_per_run": format_duration(avg_time) if successful_results else "N/A",
            "results": results
        }, f, indent=2)
    
    print(f"Summary saved to: {summary_file}")
    
    # Exit with appropriate code if code finishes with no errors
    if all(r['status'] == 'success' for r in results):
        print("\nAll experiments completed successfully.")
        print(f"\nTotal time: {format_duration(total_duration)}")
        sys.exit(0)
    else:
        print("\nSome experiments failed. Check logs above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
