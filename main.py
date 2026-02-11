import torch
import numpy as np
import argparse
import os
from PIL import Image

from rendered import Renderer
from metrics.d_clip import DClip
from metrics.d_t2i import DT2I
from metrics.d_mesh import DMesh
from metrics.d_var import DVar


# --------------------------------------------------
# Final Score Calculation (Standalone Function)
# --------------------------------------------------

def calculate_final_score(metrics):

    s = {
        "d_clip": 0.6,
        "d_t2i": 0.6,
        "d_mesh": 0.2,
        "d_var": 0.5
    }

    w = {
        "d_clip": 0.35 / 0.85,
        "d_t2i": 0.20 / 0.85,
        "d_mesh": 0.20 / 0.85,
        "d_var": 0.10 / 0.85
    }

    composite_distance = 0.0

    print("\n--- T3Q Component Breakdown ---")

    for k, val in metrics.items():
        if k in s:
            norm_val = val / (s[k] + 1e-12)
            weight = w.get(k, 0)

            weighted_val = norm_val * weight
            composite_distance += weighted_val

            print(f"[{k}] Raw: {val:.4f} | Norm: {norm_val:.4f} | "
                  f"Weight: {weight:.2f} | Contrib: {weighted_val:.4f}")

    t3q_score = np.exp(-1.0 * composite_distance)
    return t3q_score


# --------------------------------------------------
# Main Pipeline
# --------------------------------------------------

def main(args):

    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ----------------------------
    # Rendering
    # ----------------------------

    print("\n--- Step 1: Loading & Rendering ---")

    renderer = Renderer()
    mesh = renderer.load_mesh(args.mesh_path)

    if mesh is None:
        print("Failed to load mesh.")
        return

    renderer.setup_renderer(mesh)
    poses = renderer.get_camera_poses(num_views=24)
    images = renderer.render_views(poses)

    # Save debug renders
    debug_dir = os.path.join(args.output_dir, "debug_renders")
    os.makedirs(debug_dir, exist_ok=True)

    for i, img in enumerate(images):
        img.save(os.path.join(debug_dir, f"view_{i:03d}.png"))

    metrics = {}

    # ----------------------------
    # d_clip
    # ----------------------------

    print("\n--- Step 2: Computing d_clip ---")
    d_clip_metric = DClip(device)
    d_clip = d_clip_metric.compute(images, args.prompt)
    metrics["d_clip"] = d_clip
    print(f"d_clip: {d_clip:.4f}")

    # ----------------------------
    # d_t2i
    # ----------------------------

    print("\n--- Step 3: Computing d_t2i ---")

    if args.ref_image_path and os.path.exists(args.ref_image_path):
        ref_img = Image.open(args.ref_image_path).convert("RGB")
        d_t2i_metric = DT2I(device)
        d_t2i = d_t2i_metric.compute(images, [ref_img])
    else:
        print("No valid reference image provided. Setting d_t2i = 0.")
        d_t2i = 0.0

    metrics["d_t2i"] = d_t2i
    print(f"d_t2i: {d_t2i:.4f}")

    # ----------------------------
    # d_mesh
    # ----------------------------

    print("\n--- Step 4: Computing d_mesh ---")

    d_mesh_metric = DMesh()
    d_mesh = d_mesh_metric.compute(mesh)
    metrics["d_mesh"] = d_mesh
    print(f"d_mesh: {d_mesh:.4f}")

    # ----------------------------
    # d_var
    # ----------------------------

    print("\n--- Step 5: Computing d_var ---")

    d_var_metric = DVar(device)
    d_var = d_var_metric.compute(images)
    metrics["d_var"] = d_var
    print(f"d_var: {d_var:.4f}")

    # ----------------------------
    # Final Score
    # ----------------------------

    print("\n=== FINAL EVALUATION ===")
    t3q_score = calculate_final_score(metrics)

    print(f"\nFINAL T3Q SCORE: {t3q_score:.4f} "
          "(Range 0.0 - 1.0, Higher is Better)")

    # Save report
    report_path = os.path.join(args.output_dir, "t3q_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Prompt: {args.prompt}\n")
        f.write(f"Mesh: {args.mesh_path}\n")
        f.write(f"T3Q Score: {t3q_score:.4f}\n\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")


# --------------------------------------------------
# Entry Point
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh_path", type=str, required=True, help="Path to 3D model (obj/glb/ply)")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt used for generation")
    parser.add_argument("--ref_image_path", type=str, default=None, help="Optional: Path to the 2D source image for d_t2i comparison")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", help="Output directory for reports")
    
    args = parser.parse_args()

    main(args)
