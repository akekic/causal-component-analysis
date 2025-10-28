#!/usr/bin/env python3
"""
Extract your results (seed=0) and save to files with 'my_' prefix
Run this AFTER your experiments complete
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path("experiments/cauca/results/data")
OUTPUT_DIR = Path("experiments/cauca/results/CCA_output_3_nonlin")

def extract_your_results():
    """Extract only your data (seed=0) to separate CSV files"""
    
    print("\n" + "="*80)
    print("Extracting Your Results to Separate Files")
    print("="*80 + "\n")
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    configs = [
        ("2_nonlin_cauca.csv", 2),
        ("3_nonlin_cauca.csv", 3),
        ("5_nonlin_cauca.csv", 5)
    ]
    
    extracted = []
    failed = []
    
    for filename, n_nonlin in configs:
        input_path = DATA_DIR / filename
        output_path = OUTPUT_DIR / f"my_{filename}"
        
        print(f"Processing {n_nonlin} nonlinearities...")
        
        try:
            # Read the full CSV
            df = pd.read_csv(input_path)
            print(f"  Total rows in file: {len(df)}")
            print(f"  Unique seeds: {sorted(df['seed'].unique())}")
            
            # Filter to only your runs (seed=0)
            df_yours = df[df['seed'] == 0]
            
            if len(df_yours) > 0:
                # Save to new file with 'my_' prefix
                df_yours.to_csv(output_path, index=False)
                
                print(f"  ✓ Created: my_{filename}")
                print(f"    Rows extracted: {len(df_yours)}")
                print(f"    Training seeds: {sorted(df_yours['training_seed'].unique())}")
                
                # Show sample of test_mcc values
                if 'test_mcc' in df_yours.columns:
                    df_best = df_yours.loc[df_yours.groupby("training_seed")["val_loss"].idxmin()]
                    mcc_values = df_best["test_mcc"].values
                    print(f"    Test MCC values: {[f'{v:.4f}' for v in mcc_values]}")
                    print(f"    Mean MCC: {mcc_values.mean():.4f}")
                
                print()
                extracted.append(filename)
            else:
                print(f"  ⚠ No data found with seed=0")
                print(f"    Your experiments may not have completed yet")
                print(f"    Or they saved with a different seed value\n")
                failed.append(filename)
                
        except FileNotFoundError:
            print(f"  ❌ File not found: {input_path}")
            print(f"    Run experiments first\n")
            failed.append(filename)
        except Exception as e:
            print(f"  ❌ Error: {e}\n")
            failed.append(filename)
    
    # Summary
    print("="*80)
    print("Extraction Summary")
    print("="*80)
    print(f"Successfully extracted: {len(extracted)} files")
    print(f"Failed:                 {len(failed)} files")
    print(f"\nOutput location: {OUTPUT_DIR}")
    
    if extracted:
        print("\nExtracted files:")
        for f in extracted:
            print(f"  - my_{f}")
    
    if failed:
        print("\nFailed files:")
        for f in failed:
            print(f"  - {f}")
    
    print("="*80 + "\n")
    
    if len(extracted) == 3:
        print("✓ All data extracted successfully!")
        print("You can now run the comparison script.\n")
    else:
        print("⚠ Some data could not be extracted.")
        print("Check that experiments completed successfully.\n")


if __name__ == "__main__":
    extract_your_results()