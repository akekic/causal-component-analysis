#!/usr/bin/env python3
"""
Script to run a CCA experiment with 3 replicants. This is for the main CCA with 3 nonlinearities and two latent variables and using 3 different training seeds. 
"""

import subprocess
import sys
import json
from datetime import datetime
from pathlib import Path
import wandb

# wand 
WANDB_PROJECT = "cca-experiments-1"  # Change to your project nam
WANDB_ENTITY = None  # Change to your WandB username, or leave as None for default
EXPERIMENT_TAG = "cauca-3nonlin-2vars"  # Tag to identify these runs


def run_single_experiment(seed, training_seed, run_number):
    """
    Run a single CauCA experiment with specified seeds.
    
    Args:
        seed: Data generation seed
        training_seed: Training initialization seed
        run_number: Which run this is (1, 2, or 3)
    """
    print(f"\n{'='*80}")
    print(f"RUN {run_number}/3: Starting CauCA Experiment")
    print(f"Data Seed: {seed} | Training Seed: {training_seed}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")
    
    # Create a descriptive run name for WandB
    run_name = f"{EXPERIMENT_TAG}_seed{seed}_tseed{training_seed}_run{run_number}"
    
    # Build the command matching the paper's 2 latent variables experiment
    cmd = [
        "python", "-m", "experiments.cauca.main",
        "--seed", str(seed),
        "--training-seed", str(training_seed),
        "--model", "nonlinear",
        "--batch-size", "4096",
        "--lr", "5e-4",
        "--max-epochs", "150",  # 150 epochs for 2 vars experiment
        "--k-flows", "12",
        "--dgp", "graph-2-1",  # 2 latent variables
        "--n-nonlinearities", "3",
        "--lr-scheduler", "cosine",
        "--lr-min", "1e-7",
        "--wandb"
    ]
    
    # Add WandB project if specified
    if WANDB_PROJECT:
        cmd.extend(["--wandb-project", WANDB_PROJECT])
    
    print(f"WandB Run Name: {run_name}")
    print(f"WandB Project: {WANDB_PROJECT or 'default'}")
    
    print(f"Command: {' '.join(cmd)}\n")
    
    try:
        # Run the experiment
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=False,  # Show output in real-time
            text=True
        )
        
        print(f"\n{'='*80}")
        print(f"✓ RUN {run_number}/3 COMPLETED SUCCESSFULLY")
        print(f"Data Seed: {seed} | Training Seed: {training_seed}")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*80}\n")
        
        return {
            "run_number": run_number,
            "seed": seed,
            "training_seed": training_seed,
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "wandb_run_name": run_name,
            "wandb_project": WANDB_PROJECT
        }
        
    except subprocess.CalledProcessError as e:
        print(f"\n{'='*80}")
        print(f"✗ RUN {run_number}/3 FAILED")
        print(f"Data Seed: {seed} | Training Seed: {training_seed}")
        print(f"Error: {e}")
        print(f"{'='*80}\n")
        
        return {
            "run_number": run_number,
            "seed": seed,
            "training_seed": training_seed,
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }


def main():
    """Run all 3 CauCA experiment replicates."""
    
    print("\n" + "="*80)
    print("CAUCA EXPERIMENT - TESTING WITH 1 RUN")
    print("Experiment: Parametric CauCA with 3 nonlinearities, 2 latent variables")
    print("Settings: 2 latent variables, 3 nonlinearities, nonlinear mixing")
    print("NOTE: Currently running only training-seed 0 for testing")
    print("      To run all 3, change: training_seeds = [0, 1, 2]")
    print("="*80 + "\n")
    
    # Check WandB login status
    try:
        wandb_api = wandb.Api()
        print(f"✓ WandB authenticated")
        if WANDB_ENTITY:
            print(f"  Entity: {WANDB_ENTITY}")
        print(f"  Project: {WANDB_PROJECT}")
        print(f"  Tag: {EXPERIMENT_TAG}\n")
    except Exception as e:
        print(f"⚠️  WandB authentication issue: {e}")
        print(f"   Run 'wandb login' before starting experiments\n")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    # Configuration
    data_seed = 0
    training_seeds = [0, 1, 2]
    
    # FOR TESTING: Only run the first experiment
    # Comment out this line to run all 3:
    training_seeds = [0]  # Only run training-seed 0 for now
    
    # Track results
    results = []
    start_time = datetime.now()
    
    # Run all 3 experiments sequentially
    for i, training_seed in enumerate(training_seeds, start=1):
        result = run_single_experiment(
            seed=data_seed,
            training_seed=training_seed,
            run_number=i
        )
        results.append(result)
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    # Print summary
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {sum(1 for r in results if r['status'] == 'success')}")
    print(f"Failed: {sum(1 for r in results if r['status'] == 'failed')}")
    print(f"Total duration: {duration}")
    print("\nDetails:")
    for result in results:
        status_symbol = "✓" if result['status'] == 'success' else "✗"
        print(f"  {status_symbol} Run {result['run_number']}: "
              f"seed={result['seed']}, training_seed={result['training_seed']} "
              f"- {result['status'].upper()}")
    print("="*80 + "\n")
    
    # Save results summary
    output_dir = Path("experiments/cauca/results/data")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    summary_file = output_dir / "my_experiment_summary.json"
    with open(summary_file, 'w') as f:
        json.dump({
            "experiment": "cauca_3_nonlinearities_2_latent_vars",
            "dgp": "graph-2-1",
            "n_nonlinearities": 3,
            "n_latent_vars": 2,
            "max_epochs": 150,
            "total_runs": len(results),
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": duration.total_seconds(),
            "results": results
        }, f, indent=2)
    
    print(f"Summary saved to: {summary_file}")
    
    # Exit with appropriate code
    if all(r['status'] == 'success' for r in results):
        print("\n🎉 All experiments completed successfully!")
        print("\nNext steps:")
        print("1. Check WandB dashboard for training curves and metrics")
        print("2. Run visualization script: python visualize_cauca_results.py")
        sys.exit(0)
    else:
        print("\n⚠️  Some experiments failed. Check logs above for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()