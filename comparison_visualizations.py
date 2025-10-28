#!/usr/bin/env python3
"""
Create comparison bar chart: Your results vs Paper's results (Figure 4c)
Compares CauCA with 2, 3, and 5 nonlinearities
UPDATED: Uses 'my_' prefixed files from CCA_output_3_nonlin folder
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

DATA_DIR = Path("experiments/cauca/results/data")
OUTPUT_DIR = Path("experiments/cauca/results/CCA_output_3_nonlin")

def load_paper_data():
    """Load paper's results for 2, 3, 5 nonlinearities"""
    paper_data = {}
    
    configs = [
        (2, "2_nonlin_cauca.csv", "2 nonlin"),
        (3, "3_nonlin_cauca.csv", "3 nonlin"),
        (5, "5_nonlin_cauca.csv", "5 nonlin")
    ]
    
    print("Loading paper's data from original CSVs...\n")
    
    for n_nonlin, filename, label in configs:
        try:
            df = pd.read_csv(DATA_DIR / filename)
            df_best = df.loc[df.groupby("seed")["val_loss"].idxmin()]
            
            paper_data[n_nonlin] = {
                'mean': df_best["test_mcc"].mean(),
                'std': df_best["test_mcc"].std(),
                'min': df_best["test_mcc"].min(),
                'max': df_best["test_mcc"].max(),
                'n': len(df_best),
                'values': df_best["test_mcc"].values,
                'label': label
            }
            print(f"Loaded paper's {label}: n={len(df_best)}, mean={df_best['test_mcc'].mean():.4f}")
        except Exception as e:
            print(f"Could not load paper's {label}: {e}")
            paper_data[n_nonlin] = None
    
    return paper_data


def load_your_data():
    """Load YOUR results from 'my_' prefixed files in CCA_output_3_nonlin folder"""
    your_data = {}
    
    configs = [
        (2, "my_2_nonlin_cauca.csv", "2 nonlin"),
        (3, "my_3_nonlin_cauca.csv", "3 nonlin"),
        (5, "my_5_nonlin_cauca.csv", "5 nonlin")
    ]
    
    print("\nLoading YOUR data from 'my_' files...\n")
    
    for n_nonlin, filename, label in configs:
        try:
            # Read from your custom folder with 'my_' prefix
            df = pd.read_csv(OUTPUT_DIR / filename)
            
            # Select best checkpoint per training seed
            df_best = df.loc[df.groupby("training_seed")["val_loss"].idxmin()]
            
            your_data[n_nonlin] = {
                'mean': df_best["test_mcc"].mean(),
                'std': df_best["test_mcc"].std(),
                'min': df_best["test_mcc"].min(),
                'max': df_best["test_mcc"].max(),
                'n': len(df_best),
                'values': df_best["test_mcc"].values,
                'label': label
            }
            print(f"✓ Loaded your {label}: n={len(df_best)}, mean={df_best['test_mcc'].mean():.4f}")
        except FileNotFoundError:
            print(f"⚠ File not found: {OUTPUT_DIR / filename}")
            print(f"  Run 'python extract_my_results.py' first!")
            your_data[n_nonlin] = None
        except Exception as e:
            print(f"⚠ Could not load your {label}: {e}")
            your_data[n_nonlin] = None
    
    return your_data


def create_comparison_bar_chart(paper_data, your_data):
    """Create grouped bar chart comparing paper vs your results"""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    
    # Configuration
    nonlinearities = [2, 3, 5]
    x = np.arange(len(nonlinearities))
    width = 0.35
    
    # Colors
    color_paper = '#1f77b4'  # Blue
    color_yours = '#ff7f0e'  # Orange
    
    # Prepare data
    paper_means = []
    paper_stds = []
    your_means = []
    your_stds = []
    
    for n_nonlin in nonlinearities:
        # Paper data
        if paper_data.get(n_nonlin) is not None:
            paper_means.append(paper_data[n_nonlin]['mean'])
            paper_stds.append(paper_data[n_nonlin]['std'])
        else:
            paper_means.append(0)
            paper_stds.append(0)
        
        # Your data
        if your_data.get(n_nonlin) is not None:
            your_means.append(your_data[n_nonlin]['mean'])
            your_stds.append(your_data[n_nonlin]['std'])
        else:
            your_means.append(0)
            your_stds.append(0)
    
    # Create grouped bars
    bars1 = ax.bar(x - width/2, paper_means, width, yerr=paper_stds, 
                   label='Paper Results', color=color_paper, alpha=0.85,
                   edgecolor='black', linewidth=1.5, capsize=8)
    
    bars2 = ax.bar(x + width/2, your_means, width, yerr=your_stds,
                   label='Your Results', color=color_yours, alpha=0.85,
                   edgecolor='black', linewidth=1.5, capsize=8)
    
    # Add value labels on bars
    def add_labels(bars, means, stds):
        for bar, mean, std in zip(bars, means, stds):
            if mean > 0:  # Only label if data exists
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                       f'{mean:.3f}\n±{std:.3f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                edgecolor='gray', alpha=0.7))
    
    add_labels(bars1, paper_means, paper_stds)
    add_labels(bars2, your_means, your_stds)
    
    # Formatting
    ax.set_ylabel('Test MCC Score', fontsize=14, fontweight='bold')
    ax.set_xlabel('Number of Nonlinearities', fontsize=14, fontweight='bold')
    ax.set_title('CauCA Performance: Your Results vs Paper (Figure 4c)\nVarying Number of Nonlinearities', 
                fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(['2', '3', '5'], fontsize=12)
    ax.set_ylim([0.5, 1.05])
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
    ax.axhline(y=0.9, color='green', linestyle=':', linewidth=2, alpha=0.5)
    
    # Legend
    ax.legend(loc='lower left', fontsize=12, framealpha=0.9)
    
    # Add subtle background
    ax.set_facecolor('#f8f9fa')
    
    plt.tight_layout()
    
    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_DIR / "nonlinearities_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / "nonlinearities_comparison.pdf", bbox_inches='tight')
    
    print(f"\n✓ Comparison chart saved to:")
    print(f"  - {OUTPUT_DIR}/nonlinearities_comparison.png")
    print(f"  - {OUTPUT_DIR}/nonlinearities_comparison.pdf")
    
    plt.show()


def print_detailed_comparison(paper_data, your_data):
    """Print detailed comparison table"""
    
    print("\n" + "="*80)
    print("DETAILED COMPARISON: VARYING NONLINEARITIES (Figure 4c)")
    print("="*80)
    
    nonlinearities = [2, 3, 5]
    
    for n_nonlin in nonlinearities:
        print(f"\n{n_nonlin} Nonlinearities:")
        print("-" * 80)
        
        paper = paper_data.get(n_nonlin)
        yours = your_data.get(n_nonlin)
        
        if paper is not None:
            print(f"  Paper (n={paper['n']}):")
            print(f"      Mean: {paper['mean']:.4f} ± {paper['std']:.4f}")
            print(f"      Range: [{paper['min']:.4f}, {paper['max']:.4f}]")
        else:
            print(f"  Paper: No data available")
        
        if yours is not None:
            print(f"  Your Results (n={yours['n']}):")
            print(f"      Mean: {yours['mean']:.4f} ± {yours['std']:.4f}")
            print(f"      Range: [{yours['min']:.4f}, {yours['max']:.4f}]")
            print(f"      Individual: {[f'{v:.4f}' for v in yours['values']]}")
            
            if paper is not None:
                diff = yours['mean'] - paper['mean']
                pct_diff = (diff / paper['mean']) * 100
                print(f"  📈 Difference: {diff:+.4f} ({pct_diff:+.2f}%)")
                
                within_1std = (paper['mean'] - paper['std'] <= yours['mean'] <= 
                              paper['mean'] + paper['std'])
                if within_1std:
                    print(f"      Within 1 std of paper's mean")
                else:
                    print(f"      Outside 1 std of paper's mean")
        else:
            print(f"  🔬 Your Results: No data available")
            print(f"      Run 'python extract_my_results.py' first!")
    
    print("="*80 + "\n")


def main():
    print("\n" + "="*80)
    print("Creating Comparison: Varying Nonlinearities (Figure 4c)")
    print("="*80 + "\n")
    
    # Load data
    paper_data = load_paper_data()
    your_data = load_your_data()
    
    # Check if your data is available
    if all(v is None for v in your_data.values()):
        print("\n" + "="*80)
        print("ERROR: No data found in 'my_' files!")
        print("="*80)
        print("\nPlease run these steps first:")
        print("  1. python run_all_cauca_nonlin_experiments.py  (run experiments)")
        print("  2. python extract_my_results.py                (extract your data)")
        print("  3. python compare_nonlinearities_to_paper.py   (this script)")
        print("="*80 + "\n")
        return
    
    # Print comparison
    print_detailed_comparison(paper_data, your_data)
    
    # Create visualization
    print("\nCreating bar chart...")
    create_comparison_bar_chart(paper_data, your_data)
    
    print("\n" + "="*80)
    print("Comparison Complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()