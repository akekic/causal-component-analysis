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


# wandb configuration constants 
WANDB_PROJECT = "cca-experiments-1"  # wandb project name
WANDB_ENTITY = "emilydogbatse2020"  
EXPERIMENT_TAG = "cca_3nonlinear_exp"  # a tag to identify the experiment on wandb

def run_single_experiment(seed, training_seed, run_number):
    """
    Runs the experiment
    
    Args:
        seed: Data generation seed
        training_seed: training init seed
        run_number: tells me which run this is
    """
    print(f"\n{'='*80}")
    print(f"RUN {run_number}/3: Starting CauCA Experiment")
    print(f"Data Seed: {seed} | Training Seed: {training_seed}")
    print(f"{'='*80}\n")
    
    # run name for wanb to verify
    run_name = f"{EXPERIMENT_TAG}_seed{seed}_tseed{training_seed}_run{run_number}"
    
    # building the command to match the experiments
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
    
    
=
# wand 
WANDB_PROJECT = "cca-experiments-1"  # project name
WANDB_ENTITY = "emilydogbatse2020"
EXPERIMENT_TAG = "cca_3nonlinear_exp"  #


