#!/usr/bin/env python3
"""
Simple comparison: YOUR results vs PAPER's results for 2 nonlinearities
Side-by-side bar charts only
"""

import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# YOUR RESULTS (4 epochs on CPU)
# ============================================================================
your_runs_data = {
    'Run 1\n(tseed=0)': 0.81289,
    'Run 2\n(tseed=1)': 0.5961,
    'Run 3\n(tseed=2)': 0.87357,
}

# ============================================================================
# PAPER'S RESULTS (100 epochs, full training)
# ============================================================================
paper_runs_data = {
    'Paper Run 1': 0.8933,
    'Paper Run 2': 0.7769,
    'Paper Run 3': 0.9681,
}

# Calculate means
your_mean = np.mean(list(your_runs_data.values()))
paper_mean = np.mean(list(paper_runs_data.values()))

print("="*80)
print("COMPARISON: Your Results vs Paper (2 Nonlinearities)")
print("="*80)
print(f"YOUR mean (4 epochs):    {your_mean:.4f}")
print(f"PAPER mean (100 epochs): {paper_mean:.4f}")
print(f"Difference:              {your_mean - paper_mean:+.4f}")
print("="*80)
print()

# ============================================================================
# CREATE SIDE-BY-SIDE BAR CHART
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

# ============================================================================
# Left: YOUR RESULTS
# ============================================================================
your_runs = list(your_runs_data.keys())
your_scores = list(your_runs_data.values())
x1 = np.arange(len(your_runs))

bars1 = ax1.bar(x1, your_scores, 0.6,
                color='#2E86AB', alpha=0.9,
                edgecolor='black', linewidth=1.5)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{height:.3f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

# Mean line
ax1.axhline(y=your_mean, color='green', linestyle='--', linewidth=2.5,
           label=f'Mean: {your_mean:.3f}', alpha=0.7)

ax1.set_ylabel('Test MCC Score', fontsize=14, fontweight='bold')
ax1.set_title('Simple Run Results\n(4 Epochs on CPU)',
             fontsize=16, fontweight='bold', pad=20, color='#2E86AB')
ax1.set_xticks(x1)
ax1.set_xticklabels(your_runs, fontsize=11)
ax1.set_ylim([0.5, 1.0])
ax1.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
ax1.legend(loc='lower right', fontsize=11, framealpha=0.9)
ax1.set_facecolor('#f0f8ff')

# ============================================================================
# Right: PAPER'S RESULTS
# ============================================================================
paper_runs = list(paper_runs_data.keys())
paper_scores = list(paper_runs_data.values())
x2 = np.arange(len(paper_runs))

bars2 = ax2.bar(x2, paper_scores, 0.6,
                color='#E63946', alpha=0.9,
                edgecolor='black', linewidth=1.5)

# Add value labels
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{height:.3f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

# Mean line
ax2.axhline(y=paper_mean, color='orange', linestyle='--', linewidth=2.5,
           label=f'Mean: {paper_mean:.3f}', alpha=0.7)

ax2.set_ylabel('Test MCC Score', fontsize=14, fontweight='bold')
ax2.set_title('CCA Paper Results\n(100 Epochs, Full Training)',
             fontsize=16, fontweight='bold', pad=20, color='#E63946')
ax2.set_xticks(x2)
ax2.set_xticklabels(paper_runs, fontsize=11)
ax2.set_ylim([0.5, 1.0])
ax2.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
ax2.legend(loc='lower right', fontsize=11, framealpha=0.9)
ax2.set_facecolor('#fff5f5')

# Overall title
fig.suptitle('Comparison: Simple Run Results vs Paper Results (2 Nonlinearities)',
            fontsize=18, fontweight='bold', y=0.98)

plt.tight_layout()

# Save
output_file = 'simple_comparison_your_vs_paper.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"✓ Chart saved to: {output_file}")

output_pdf = 'simple_comparison_your_vs_paper.pdf'
plt.savefig(output_pdf, bbox_inches='tight')
print(f"✓ Chart saved to: {output_pdf}")

plt.show()

print("\nSummary:")
print(f"  Your best:  {max(your_scores):.3f}")
print(f"  Paper best: {max(paper_scores):.3f}")
print(f"  Your runs achieved {(your_mean/paper_mean)*100:.1f}% of paper's mean")