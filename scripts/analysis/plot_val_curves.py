"""
Plot per-epoch validation AUC curves across SSL methods.
Reads val_curve.csv from each method/seed directory and produces
a Mean ± Std comparison plot.

Usage:
    python scripts/analysis/plot_val_curves.py --dir ./eval_valcurve
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

# Nice color palette
METHOD_COLORS = {
    'vicreg_twosteps': '#e74c3c',  # Red
    'vicreg':          '#3498db',  # Blue
    'moco':            '#2ecc71',  # Green
    'simsiam':         '#9b59b6',  # Purple
    'voco':            '#f39c12',  # Orange
}

METHOD_LABELS = {
    'vicreg_twosteps': 'L2G (Two-Steps)',
    'vicreg':          'VICReg',
    'moco':            'MoCo',
    'simsiam':         'SimSiam',
    'voco':            'VoCo',
}

def main():
    parser = argparse.ArgumentParser(description="Plot validation AUC curves")
    parser.add_argument('--dir', type=str, required=True, help='Base eval directory')
    parser.add_argument('--output', type=str, default=None, help='Output plot path')
    parser.add_argument('--metric', type=str, default='val_AUC_ROC', help='Metric column to plot')
    args = parser.parse_args()

    base_dir = Path(args.dir)
    if args.output is None:
        args.output = str(base_dir / 'val_curve_comparison.png')

    # Collect all val_curve.csv files
    all_data = {}  # method -> list of DataFrames
    for csv_file in sorted(base_dir.rglob('val_curve.csv')):
        rel = csv_file.relative_to(base_dir)
        method = rel.parts[0]

        try:
            df = pd.read_csv(csv_file)
            if args.metric not in df.columns:
                print(f"⚠ {csv_file}: column '{args.metric}' not found, skipping")
                continue
            if method not in all_data:
                all_data[method] = []
            all_data[method].append(df)
        except Exception as e:
            print(f"⚠ Failed to read {csv_file}: {e}")

    if not all_data:
        print(f"No val_curve.csv files found in {args.dir}")
        return

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    for method, dfs in sorted(all_data.items()):
        color = METHOD_COLORS.get(method, '#95a5a6')
        label = METHOD_LABELS.get(method, method)

        # Align by epoch
        max_epochs = min(len(df) for df in dfs)
        matrix = np.array([df[args.metric].values[:max_epochs] for df in dfs])

        epochs = np.arange(max_epochs)
        mean = np.nanmean(matrix, axis=0)
        std = np.nanstd(matrix, axis=0)

        ax.plot(epochs, mean, color=color, linewidth=2.5, label=f'{label} (n={len(dfs)})')
        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)

    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel(args.metric.replace('_', ' '), fontsize=13)
    ax.set_title('Validation AUC-ROC Curves (1% Label Fraction)', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, None)

    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"✅ Plot saved to {args.output}")

if __name__ == '__main__':
    main()
