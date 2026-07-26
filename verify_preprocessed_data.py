import os
import glob
import torch
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from tqdm import tqdm

def check_tensor_sanity(data, file_name):
    """Runs a battery of mathematical checks on the HiVT TemporalData graph."""
    issues = []
    
    # 1. NaN Checks
    if torch.isnan(data.positions).any(): issues.append("NaNs found in positions")
    if torch.isnan(data.velocities).any(): issues.append("NaNs found in velocities")
    if torch.isnan(data.accelerations).any(): issues.append("NaNs found in accelerations")
    if torch.isnan(data.lane_vectors).any(): issues.append("NaNs found in lane vectors")
    if hasattr(data, "ego_candidate_paths"):
        if torch.isnan(data.ego_candidate_paths).any(): issues.append("NaNs found in ego_candidate_paths")
        if not data.ego_candidate_mask.any(): issues.append("ego_candidate_mask has no valid candidate")

    # 2. Coordinate Frame Check (Ego at t=9 must be strictly [0, 0])
    ego_pos_t9 = data.positions[0, 9]
    if torch.norm(ego_pos_t9) > 1e-4:
        issues.append(f"Ego not centered at t=9! Position: {ego_pos_t9.tolist()}")
        
    # 3. Shape Checks
    N = data.num_nodes
    if data.positions.shape != (N, 30, 2): issues.append(f"Bad position shape: {data.positions.shape}")
    if data.velocities.shape != (N, 30, 2): issues.append(f"Bad velocity shape: {data.velocities.shape}")
    if data.maneuver_labels.shape != (N,): issues.append(f"Bad maneuver labels shape: {data.maneuver_labels.shape}")
    
    return issues

def plot_graph_scene(data, save_path):
    """Reconstructs and plots the scene strictly from the preprocessed tensors."""
    plt.switch_backend('agg')
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # 1. Reconstruct Lane Segments from Graph Vectors
    # data.lane_actor_vectors is (lane_pos - actor_pos)
    # Since Ego (Actor 0) is at [0,0] at t=9, lane_actor_vectors for Ego ARE the global lane positions!
    ego_edges_mask = data.lane_actor_index[1] == 0
    lane_indices = data.lane_actor_index[0][ego_edges_mask]
    lane_start_pts = data.lane_actor_vectors[ego_edges_mask]
    
    for i, lane_idx in enumerate(lane_indices):
        start = lane_start_pts[i]
        vector = data.lane_vectors[lane_idx]
        end = start + vector
        
        # Plot lane boundary segments
        ax.plot([start[0], end[0]], [start[1], end[1]], color='gray', alpha=0.5, linewidth=2)

    # 1b. Plot ego candidate lane paths (frame A -- relative to ego's own t9 position,
    # which is ~[0,0] in local frame, so these plot directly alongside `positions`).
    # There's no precomputed "matched" candidate -- selection happens dynamically at
    # train time from the actually-generated trajectories, not at preprocessing time.
    if hasattr(data, "ego_candidate_paths") and hasattr(data, "ego_candidate_mask"):
        cand_paths = data.ego_candidate_paths[0]   # [C, P, 2]
        cand_mask = data.ego_candidate_mask[0]     # [C]
        cmap = plt.get_cmap("tab10")
        for c in range(cand_paths.shape[0]):
            if not cand_mask[c]:
                continue
            pts = cand_paths[c]
            ax.plot(pts[:, 0], pts[:, 1], color=cmap(c % 10), linestyle=':',
                     linewidth=1.5, alpha=0.7, marker='x', markersize=4,
                     label=f"candidate {c}")
        if cand_mask.any():
            ax.legend(loc='upper left', fontsize=6)

    # 2. Plot Agent Trajectories
    N = data.num_nodes
    padding = data.padding_mask
    positions = data.positions

    for i in range(N):
        is_ego = (i == 0)
        color = 'red' if is_ego else 'blue'
        alpha = 1.0 if is_ego else 0.4
        linewidth = 3 if is_ego else 1.5
        
        # Filter out padded (invalid) timesteps for plotting
        valid_mask = ~padding[i]
        if not valid_mask.any():
            continue
            
        valid_times = torch.where(valid_mask)[0]
        traj = positions[i, valid_mask]
        
        # Split into history (t <= 9) and future (t > 9)
        hist_mask = valid_times <= 9
        fut_mask = valid_times >= 9
        
        # Plot History (Dashed)
        if hist_mask.any():
            ax.plot(traj[hist_mask, 0], traj[hist_mask, 1], 
                    color=color, linestyle='--', linewidth=linewidth, alpha=alpha)
            
        # Plot Future (Solid)
        if fut_mask.any():
            ax.plot(traj[fut_mask, 0], traj[fut_mask, 1], 
                    color=color, linestyle='-', linewidth=linewidth, alpha=alpha)
            
        # Mark current position at t=9
        if not padding[i, 9]:
            x9, y9 = positions[i, 9]
            ax.plot(x9, y9, marker='o', color=color, markersize=8 if is_ego else 5, zorder=5)

    # Label Mapping
    label_map = {
        0: "Maintain", 1: "Turn Left", 2: "Turn Right", 
        3: "Lane Change Left", 4: "Lane Change Right", 5: "Unknown"
    }
    ego_maneuver = label_map.get(data.maneuver_labels[0].item(), "Unknown")

    ax.set_aspect('equal')
    ax.set_xlim(-35, 35)
    ax.set_ylim(-35, 35)
    ax.set_facecolor('#f4f4f4')
    ax.set_title(f"Graph Tensor Reconstruction | Ego Action: {ego_maneuver}\nSeq ID: {data.seq_id}")
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def main():
    processed_dir = "/mount/studenten/projects/rasoulta/nuplan/dataset/processed/mini_processed"
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tensor_verifications")
    os.makedirs(out_dir, exist_ok=True)
    
    pt_files = glob.glob(os.path.join(processed_dir, "*.pt"))
    print(f"Found {len(pt_files)} preprocessed files.")
    
    if len(pt_files) == 0:
        print("No files to verify. Run the preprocessing script first!")
        return
        
    # Limit to 300 files
    pt_files = pt_files[:300]
    
    stats = Counter()
    issues_found = 0
    saved_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    TARGET_PER_CLASS = 3  # Save 3 images per maneuver class

    label_map = {
        0: "Maintain", 1: "Turn Left", 2: "Turn Right", 
        3: "Lane Change Left", 4: "Lane Change Right", 5: "Unknown"
    }

    print("\nStarting Verification...")
    for file_path in tqdm(pt_files):
        data = torch.load(file_path)
        
        # 1. Math & Sanity Checks
        file_name = os.path.basename(file_path)
        issues = check_tensor_sanity(data, file_name)
        if issues:
            issues_found += 1
            print(f"\n[WARNING] {file_name} has issues:")
            for issue in issues:
                print(f"  - {issue}")
                
        # 2. Record Ego Maneuver Stats
        ego_label = data.maneuver_labels[0].item()
        stats[ego_label] += 1
        
        # 3. Generate Visualizations for Stratified Sample
        if saved_counts[ego_label] < TARGET_PER_CLASS:
            maneuver_name = label_map.get(ego_label, "unknown").lower().replace(" ", "_")
            save_name = f"{maneuver_name}_{saved_counts[ego_label]}.png"
            plot_graph_scene(data, os.path.join(out_dir, save_name))
            saved_counts[ego_label] += 1

    print("\n" + "="*40)
    print("Verification Summary")
    print("="*40)
    print(f"Total Files Checked : {len(pt_files)}")
    print(f"Files with Issues   : {issues_found}")
    print("\nEgo Maneuver Distribution:")
    for lbl, count in stats.most_common():
        print(f"  {label_map.get(lbl, 'Unknown'):<18}: {count}")
    print(f"\nVisualizations saved to: {out_dir}")
    print("="*40)

if __name__ == "__main__":
    main()