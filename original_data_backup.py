"""
Backup original paper data before running your experiments
"""

import shutil
from pathlib import Path
from datetime import datetime

DATA_DIR = Path("experiments/cauca/results/data")
BACKUP_DIR = Path("experiments/cauca/results/data_backup")

def backup_data():
    """Backup the original CSV files"""
    
    print("\n" + "="*80)
    print("Backing Up Original Paper Data")
    print("="*80 + "\n")
    
    # Create backup directory
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    
    # Files to backup
    files_to_backup = [
        "2_nonlin_cauca.csv",
        "3_nonlin_cauca.csv",
        "5_nonlin_cauca.csv"
    ]
    
    backed_up = []
    skipped = []
    
    for filename in files_to_backup:
        source = DATA_DIR / filename
        destination = BACKUP_DIR / filename
        
        if source.exists():
            # Check if backup already exists
            if destination.exists():
                print(f"Backup already exists: {destination}")
                response = input(f"  Overwrite? (y/n): ")
                if response.lower() != 'y':
                    print(f"  Skipped: {filename}\n")
                    skipped.append(filename)
                    continue
            
            # Copy file
            shutil.copy2(source, destination)
            print(f"Backed up: {filename}")
            print(f"  From: {source}")
            print(f"  To:   {destination}\n")
            backed_up.append(filename)
        else:
            print(f"File not found: {source}")
            print(f"  Skipping...\n")
            skipped.append(filename)
    
    # Summary
    print("="*80)
    print("Backup Summary")
    print("="*80)
    print(f"Backed up: {len(backed_up)} files")
    print(f"Skipped:   {len(skipped)} files")
    print(f"\nBackup location: {BACKUP_DIR}")
    
    if backed_up:
        print("original data backed up.")
    
    print("="*80 + "\n")


if __name__ == "__main__":
    backup_data()