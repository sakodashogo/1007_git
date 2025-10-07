#!/usr/bin/env python3
"""
scripts/analyze_rdf.py

訓練データとテストデータの動径分布関数 (RDF) を原子種のペアごとに計算し、
分布を比較・可視化することで、データセット間の統計的な構造の違いを分析する。
"""
import sys
import json
from pathlib import Path
import numpy as np
import argparse
import matplotlib.pyplot as plt
from itertools import combinations_with_replacement
from tqdm import tqdm

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"

def log(message, level="INFO"):
    colors = {"INFO": GREEN, "DEBUG": CYAN, "WARN": YELLOW, "ERROR": RED}
    print(f"{colors.get(level, RESET)}[{level}]{RESET} {message}")

def get_distances_from_files(file_list, processed_dir, z2element):
    """指定されたファイルリストから、原子ペアごとの距離リストを計算する"""
    distances_by_pair = {}
    
    for file_stem in tqdm(file_list, desc="Calculating distances"):
        npz_path = processed_dir / f"{file_stem}.npz"
        if not npz_path.exists():
            continue
        
        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        N_atoms = R.shape[0]
        
        # 最小イメージ規則を考慮した距離計算
        dist_matrix = np.zeros((N_atoms, N_atoms))
        for i in range(N_atoms):
            for j in range(i + 1, N_atoms):
                diff = R[j] - R[i]
                diff = diff - cell @ np.round(np.linalg.inv(cell) @ diff)
                dist_matrix[i, j] = np.linalg.norm(diff)

        # 原子ペアごとに距離を格納
        for i in range(N_atoms):
            for j in range(i + 1, N_atoms):
                species1 = z2element.get(int(Z[i]))
                species2 = z2element.get(int(Z[j]))
                
                # ペア名の順序を統一 (e.g., Al-Pt と Pt-Al は同じ)
                pair_name = "-".join(sorted([species1, species2]))
                
                if pair_name not in distances_by_pair:
                    distances_by_pair[pair_name] = []
                
                distances_by_pair[pair_name].append(dist_matrix[i, j])

    return distances_by_pair

def calculate_rdf(distances, r_max, n_bins, volume, n_atoms_pair_product):
    """距離リストからRDFを計算する"""
    if not distances or n_atoms_pair_product == 0:
        return np.zeros(n_bins), np.zeros(n_bins)
        
    hist, bin_edges = np.histogram(distances, bins=n_bins, range=(0, r_max))
    r = (bin_edges[:-1] + bin_edges[1:]) / 2
    dr = r[1] - r[0]
    
    # 球殻の体積
    shell_volume = 4.0 * np.pi * r**2 * dr
    
    # 理想的な原子数密度
    ideal_density = n_atoms_pair_product / volume
    
    # RDFの計算
    rdf = hist / (shell_volume * ideal_density)
    
    return r, rdf


def main():
    parser = argparse.ArgumentParser(description="Analyze and compare Radial Distribution Functions (RDFs).")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the experiment's checkpoint directory.")
    parser.add_argument('--r-max', type=float, default=8.0,
                        help="Maximum distance for RDF calculation.")
    parser.add_argument('--n-bins', type=int, default=200,
                        help="Number of bins for the RDF histogram.")
    args = parser.parse_args()

    output_dir = args.checkpoint_dir / "rdf_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- configから設定を読み込む ---
    config_path = args.checkpoint_dir / "config_used.json"
    if config_path.exists():
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
        Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}
        SPECIES = config_data.get('SPECIES', [])
    else:
        log("Error: config_used.json not found.", level="ERROR")
        sys.exit(1)

    splits_json_path = PROCESSED_DATA_DIR / "splits.json"
    if not splits_json_path.exists():
        log(f"Error: splits.json not found at '{splits_json_path}'.", level="ERROR")
        sys.exit(1)
    with open(splits_json_path, 'r') as f:
        splits_data = json.load(f)

    train_files = splits_data.get('train', [])
    test_files = splits_data.get('test', [])

    log("Calculating distances for the training set...")
    train_distances = get_distances_from_files(train_files, PROCESSED_DATA_DIR, Z2ELEMENT)
    
    log("Calculating distances for the test set...")
    test_distances = get_distances_from_files(test_files, PROCESSED_DATA_DIR, Z2ELEMENT)

    # --- RDFの計算とプロット ---
    all_pairs = sorted(list(set(train_distances.keys()) | set(test_distances.keys())))

    for pair in all_pairs:
        log(f"Plotting RDF for pair: {pair}")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        # 訓練データのRDF
        r_train, rdf_train = [], []
        if pair in train_distances:
            # 簡単のため、ここでは体積と原子数の積を1として規格化
            hist_train, bin_edges = np.histogram(train_distances[pair], bins=args.n_bins, range=(0, args.r_max), density=True)
            r_train = (bin_edges[:-1] + bin_edges[1:]) / 2
            rdf_train = hist_train 
            ax.plot(r_train, rdf_train, label=f'Train ({len(train_distances[pair])} pairs)', color='blue', alpha=0.8)

        # テストデータのRDF
        r_test, rdf_test = [], []
        if pair in test_distances:
            hist_test, bin_edges = np.histogram(test_distances[pair], bins=args.n_bins, range=(0, args.r_max), density=True)
            r_test = (bin_edges[:-1] + bin_edges[1:]) / 2
            rdf_test = hist_test
            ax.plot(r_test, rdf_test, label=f'Test ({len(test_distances[pair])} pairs)', color='red', linestyle='--', alpha=0.8)

        ax.set_title(f'Radial Distribution Function (RDF) for {pair}', fontsize=16)
        ax.set_xlabel('Distance (Å)', fontsize=12)
        ax.set_ylabel('g(r) (normalized counts)', fontsize=12)
        ax.legend()
        ax.grid(True, which='both', linestyle='-', linewidth=0.5)
        
        plot_path = output_dir / f"rdf_{pair}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        log(f"Saved RDF plot to: {plot_path}")

if __name__ == '__main__':
    main()