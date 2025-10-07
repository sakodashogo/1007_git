#!/usr/bin/env python3
"""
scripts/analyze_angle_distributions.py

訓練データとテストデータ全体の結合角分布（ADF）を、
中心原子と隣接原子の3体の組み合わせ（トリプレット）ごとに計算し、
分布を比較・可視化することで、データセット間の統計的な3体相関の違いを分析する。
"""
import sys
import json
from pathlib import Path
import numpy as np
import argparse
import pandas as pd
import random
from itertools import combinations
import matplotlib.pyplot as plt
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

def get_all_angles_from_files(file_list, processed_dir, r_cut, z2element):
    """指定されたファイルリストから、原子トリプレットごとの角度リストを計算する"""
    angles_by_triplet = {}
    
    for file_stem in tqdm(file_list, desc="Calculating all bond angles"):
        npz_path = processed_dir / f"{file_stem}.npz"
        if not npz_path.exists():
            continue
        
        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        N_atoms = R.shape[0]

        for i in range(N_atoms):
            center_pos = R[i]
            center_species = z2element.get(int(Z[i]))
            
            # 中心原子iの隣接原子ベクトルを取得
            neighbor_vectors = {} # key: neighbor_index, value: vector
            for j in range(N_atoms):
                if i == j: continue
                diff = R[j] - center_pos
                diff_mic = diff - cell @ np.round(np.linalg.inv(cell) @ diff)
                dist = np.linalg.norm(diff_mic)
                if dist < r_cut:
                    neighbor_vectors[j] = diff_mic
            
            if len(neighbor_vectors) < 2:
                continue

            # 隣接原子のペアから角度を計算し、トリプレットごとに格納
            for j_idx, k_idx in combinations(neighbor_vectors.keys(), 2):
                vec1 = neighbor_vectors[j_idx]
                vec2 = neighbor_vectors[k_idx]
                
                # 角度を計算
                cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle) * 180.0 / np.pi

                # トリプレット名を決定
                neighbor1_species = z2element.get(int(Z[j_idx]))
                neighbor2_species = z2element.get(int(Z[k_idx]))
                triplet_name = f"{'-'.join(sorted([neighbor1_species, neighbor2_species]))}-({center_species})"
                
                # 角度を格納
                if triplet_name not in angles_by_triplet:
                    angles_by_triplet[triplet_name] = []
                angles_by_triplet[triplet_name].append(angle)

    return angles_by_triplet

def main():
    parser = argparse.ArgumentParser(description="Analyze and compare overall Angular Distribution Functions (ADFs).")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the experiment's checkpoint directory.")
    parser.add_argument('--n-bins', type=int, default=90,
                        help="Number of bins for the angle histogram (0-180 degrees).")
    args = parser.parse_args()

    output_dir = args.checkpoint_dir / "angle_distribution_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- configから設定を読み込む ---
    config_path = args.checkpoint_dir / "config_used.json"
    if not config_path.exists():
        log("Error: config_used.json not found.", level="ERROR")
        sys.exit(1)
        
    with open(config_path, 'r') as f:
        config_data = json.load(f)
    R_CUT = config_data.get('R_CUT', 7.0)
    PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
    Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}

    splits_json_path = PROCESSED_DATA_DIR / "splits.json"
    if not splits_json_path.exists():
        log(f"Error: splits.json not found at '{splits_json_path}'.", level="ERROR")
        sys.exit(1)
    with open(splits_json_path, 'r') as f:
        splits_data = json.load(f)

    train_files = splits_data.get('train', [])
    test_files = splits_data.get('test', [])

    log("Calculating angles for the entire training set...")
    train_angles = get_all_angles_from_files(train_files, PROCESSED_DATA_DIR, R_CUT, Z2ELEMENT)
    
    log("Calculating angles for the entire test set...")
    test_angles = get_all_angles_from_files(test_files, PROCESSED_DATA_DIR, R_CUT, Z2ELEMENT)

    # --- ADFの計算とプロット ---
    all_triplets = sorted(list(set(train_angles.keys()) | set(test_angles.keys())))

    for triplet in all_triplets:
        log(f"Plotting ADF for triplet: {triplet}")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        # 訓練データのADF
        train_angle_list = train_angles.get(triplet, [])
        if train_angle_list:
            ax.hist(train_angle_list, bins=args.n_bins, range=(0, 180), density=True, 
                    alpha=0.7, label=f'Train ({len(train_angle_list)} angles)', color='blue')

        # テストデータのADF
        test_angle_list = test_angles.get(triplet, [])
        if test_angle_list:
            ax.hist(test_angle_list, bins=args.n_bins, range=(0, 180), density=True,
                    alpha=0.7, label=f'Test ({len(test_angle_list)} angles)', color='red')

        ax.set_title(f'Angular Distribution Function (ADF) for {triplet} triplet', fontsize=16)
        ax.set_xlabel('Angle (degrees)', fontsize=12)
        ax.set_ylabel('Probability Density', fontsize=12)
        ax.legend()
        ax.grid(True, which='both', linestyle='-', linewidth=0.5)
        
        # グラフが空でない場合のみ軸の範囲を設定
        if train_angle_list or test_angle_list:
            ax.set_xlim(0, 180)
        
        plot_path = output_dir / f"adf_{triplet}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        log(f"Saved ADF plot to: {plot_path}")

if __name__ == '__main__':
    main()