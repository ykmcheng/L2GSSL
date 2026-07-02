import os
from pathlib import Path
import pandas as pd
import argparse
import re

def parse_metrics_from_log(log_path):
    metrics = {
        'AUC-ROC': None,
        'PR-AUC (AP)': None,
        'ACC (optimal)': None,
        'ACC (threshold=0.5)': None,
        'ECE': None,
        'Brier Score': None
    }
    
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    for key in metrics.keys():
        match = re.search(rf"{re.escape(key)}:\s+([0-9\.]+)", content)
        if match:
            metrics[key] = float(match.group(1))

    # HybridViT eval logs use a slightly different stdout format. Prefer
    # micro metrics because they are the direct binary/probability summary.
    hybrid_patterns = {
        'AUC-ROC': r"AUC-ROC\s+micro=([0-9\.]+)",
        'PR-AUC (AP)': r"AP\s+micro=([0-9\.]+)",
        'ACC (threshold=0.5)': r"split=.*?\sacc=([0-9\.]+)%",
        'ECE': r"Expected Calibration Error \(ECE\)\s*=\s*([0-9\.]+)",
        'Brier Score': r"Brier Score\s*=\s*([0-9\.]+)",
    }
    for key, pattern in hybrid_patterns.items():
        if metrics.get(key) is not None:
            continue
        match = re.search(pattern, content)
        if match:
            value = float(match.group(1))
            if key == 'ACC (threshold=0.5)' and value > 1.0:
                value /= 100.0
            metrics[key] = value

    if metrics['ACC (optimal)'] is None and metrics['ACC (threshold=0.5)'] is not None:
        metrics['ACC (optimal)'] = metrics['ACC (threshold=0.5)']

    return metrics

def to_markdown_manual(df):
    """
    Manually conversion of DataFrame to Markdown table without tabulate dependency.
    """
    if df.empty:
        return ""
    headers = df.columns.tolist()
    header_str = "| " + " | ".join(headers) + " |\n"
    separator_str = "| " + " | ".join(["---"] * len(headers)) + " |\n"
    body_str = ""
    for _, row in df.iterrows():
        body_str += "| " + " | ".join(str(val) for val in row.values) + " |\n"
    return header_str + separator_str + body_str

def main():
    parser = argparse.ArgumentParser(description="Aggregate all prediction metrics")
    parser.add_argument('--dir', type=str, default='./eval_finetune', help='Base directory for evaluation results')
    parser.add_argument('--output', type=str, default='eval_summary', help='Output base filename')
    args = parser.parse_args()

    base_dir = Path(args.dir).resolve()
    if not base_dir.exists():
        print(f"Error: Directory {base_dir} does not exist.")
        return

    data = []

    # Search for all report files
    report_files = list(base_dir.rglob("main_predict.py.txt")) + list(base_dir.rglob("main_predict_voco.py.txt"))
    for log_file in report_files:
        # Ignore empty reports
        if log_file.stat().st_size == 0:
            continue
            
        try:
            # Parse path to get labels
            rel_path = log_file.relative_to(base_dir)
            parts = rel_path.parts
            
            # Method is always the first directory under the base_dir
            method = parts[0]
            
            # Extract Seed and Fraction if they exist in directory names
            seed = next((p.replace('seed_', '') for p in parts if p.startswith('seed_')), '0')
            frac = next((p.replace('frac_', '') for p in parts if p.startswith('frac_')), '1.0')
            
            metrics = parse_metrics_from_log(log_file)
            
            if any(v is not None for v in metrics.values()):
                row = {
                    'Method': method,
                    'Fraction': float(frac),
                    'Seed': int(seed),
                    **metrics
                }
                data.append(row)
        except Exception as e:
            print(f"Failed to process {log_file}: {e}")

    if not data:
        print(f"No valid metrics found in {args.dir}. If logs are empty, please re-run inference.")
        return

    df = pd.DataFrame(data)
    # Ensure correct sorting: Fraction -> Method -> Seed
    df = df.sort_values(by=['Fraction', 'Method', 'Seed'])
    
    csv_path = f"{args.output}.csv"
    df.to_csv(csv_path, index=False)
    
    # ---------------- Calculate Stats and Generate Markdown ----------------
    numeric_cols = [c for c in df.columns if c not in ['Method', 'Fraction', 'Seed']]
    
    md_path = f"{args.output}.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# Evaluation Summary Report\n\n")
        f.write(f"> Aggregated from: `{args.dir}`  \n")
        f.write(f"> Total Experiments Found: {len(df)}  \n\n")
        
        # 1. Summary Table (Mean ± Std)
        f.write("## 📌 Summary (Mean ± Std)\n\n")
        means = df.groupby(['Fraction', 'Method'])[numeric_cols].mean()
        stds = df.groupby(['Fraction', 'Method'])[numeric_cols].std().fillna(0)
        
        summary_rows = []
        for idx in means.index:
            row = {'Fraction': idx[0], 'Method': idx[1]}
            for col in numeric_cols:
                m, s = means.loc[idx, col], stds.loc[idx, col]
                row[col] = f"{m:.4f} ± {s:.4f}"
            summary_rows.append(row)
        
        # 使用手寫的 Markdown 轉換函式，避開對 tabulate 的依賴
        f.write(to_markdown_manual(pd.DataFrame(summary_rows)))
        f.write("\n\n")
        
        # 2. Detailed Table (All Seeds)
        f.write("## 📝 Detailed Per-Run Metrics\n\n")
        df_display = df.copy()
        # Format floats for cleaner display
        for col in df_display.columns:
            if col not in ['Method', 'Fraction', 'Seed'] and pd.api.types.is_numeric_dtype(df_display[col]):
                df_display[col] = df_display[col].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "")
        
        f.write(to_markdown_manual(df_display))
        
    print(f"\n✅ Aggregated {len(df)} runs successfully.")
    print(f"Saved: {csv_path} and {md_path}")

if __name__ == "__main__":
    main()
