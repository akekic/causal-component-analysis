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
WANDB_PROJECT = "cca-experiments-1"  # project name
WANDB_ENTITY = "emilydogbatse2020"
EXPERIMENT_TAG = "cca_3nonlinear_exp"  #

