#!/usr/bin/env python3
"""
Run 1 ICA experiment with training seed 0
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
OUTPUT_DIR = Path("experiments/cauca/results/ICA_output_1_run")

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


def print_time_estimate(total_runs):
    """Print estimated time to completion."""
    print("\n" + "="*80)
    print("ESTIMATED TIME TO COMPLETION")
    print("="*80)
    print(f"Total runs: {total_runs}")
    print("\nEstimated time per run:")
    print("  With GPU: ~4-6 hours per run (based on your current run)")
    print("\nTotal estimated time:")
    print(f"  Expected: {format_duration(total_runs * 5 * 60 * 60)}")
    print("="*80 + "\n")


def main():
    """Run 1 ICA experiment with training seed 0"""
    
    print("\n" + "="*80)
    print("ICA Experiment: 3 Nonlinearities in Mixing Function")
    print("Corresponds to Figures 4(b) and 4(f)")
    print("="*80)
    print("Configuration:")
    print("  - Model: nonlinear ICA")
    print("  - DGP: graph-4-8 (ICA setting)")
    print("  - Nonlinearities: 3")
    print("  - Max epochs: 100")
    print("  - Data seed: 0")
    print("  - Training seed: 0")
    print("\nExperiments to run:")
    print("  - 1 data seed × 1 training seed = 1 run")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("="*80)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check WandB authentication (non-interactive)
    try:
        wandb_api = wandb.Api()
        print(f"\n✓ WandB authenticated")
        print(f"  Project: {WANDB_PROJECT}\n")
    except Exception as e:
        print(f"\n⚠ WandB authentication issue: {e}")
        print("Continuing anyway...\n")
    
    # Configuration - only 1 training seed
    data_seed = 0
    training_seeds = [0]  # Only training seed 0
    
    total_runs = len(training_seeds)
    
    # Print time estimates
    print_time_estimate(total_runs)
    
    # Start experiment without confirmation
    print(f"Starting {total_runs} ICA experiment...\n")
    
    # Run the experiment
    results = []
    overall_start_time = time.time()
    
    for run_number, training_seed in enumerate(training_seeds, start=1):
        result = run_single_experiment(
            seed=data_seed,
            training_seed=training_seed,
            run_number=run_number,
            total_runs=total_runs
        )
        results.append(result)
        
        # Save progress
        progress_file = OUTPUT_DIR / "progress.json"
        elapsed_time = time.time() - overall_start_time
        
        progress_data = {
            "completed_runs": run_number,
            "total_runs": total_runs,
            "successful_runs": sum(1 for r in results if r['status'] == 'success'),
            "failed_runs": sum(1 for r in results if r['status'] == 'failed'),
            "elapsed_time_seconds": elapsed_time,
            "elapsed_time_formatted": format_duration(elapsed_time),
            "last_update": datetime.now().isoformat(),
            "results": results
        }
        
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
    
    # Calculate timing stats
    successful_results = [r for r in results if r['status'] == 'success']
    if successful_results:
        avg_time = sum(r['duration_seconds'] for r in successful_results) / len(successful_results)
        print(f"\nRun duration: {format_duration(avg_time)}")
    
    print("\nDetailed results:")
    for result in results:
        status_symbol = "✓" if result['status'] == 'success' else "✗"
        duration_str = result.get('duration_formatted', 'N/A')
        print(f"  {status_symbol} Run {result['run_number']}: "
              f"training_seed={result['training_seed']}, "
              f"time={duration_str}")
    print("="*80 + "\n")
    
    # Save final summary
    summary_file = OUTPUT_DIR / "ica_experiment_summary.json"
    summary_data = {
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
        "results": results
    }
    
    if successful_results:
        summary_data["average_time_per_run"] = format_duration(avg_time)
    
    with open(summary_file, 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    print(f"Summary saved to: {summary_file}")
    
    # Exit with appropriate code
    if all(r['status'] == 'success' for r in results):
        print("\nExperiment completed successfully.")
        print(f"\nTotal time: {format_duration(total_duration)}")
        sys.exit(0)
    else:
        print("\nExperiment failed. Check logs above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
