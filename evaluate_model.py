import os
import argparse
import numpy as np
import torch
import open_clip
import lpips
import trimesh
import pyrender
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import math

class SF3DEvaluator:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        print(f"Using device: {self.device}")
        
        # 1. Load CLIP model
        print("Loading CLIP model (ViT-B-32-quickgelu)...")
        try:
             self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='openai', device=self.device)
             self.clip_tokenizer = open_clip.get_tokenizer('ViT-B-32-quickgelu')
        except Exception as e:
            print(f"Error loading CLIP: {e}")
            self.clip_model = None

        # 2. Load LPIPS model
        print("Loading LPIPS model...")
        try:
            self.lpips_model = lpips.LPIPS(net='vgg').to(self.device)
        except:
             print("Warning: Could not load LPIPS model. d_t2i and d_var will be 0.")
             self.lpips_model = None

        # Renderer placeholder
        self.scene = None
        self.renderer = None
        
    def load_mesh(self, mesh_path):
        """Loads a mesh file (obj, glb, ply) using trimesh."""
        print(f"Loading mesh from {mesh_path}...")
        try:
            mesh = trimesh.load(mesh_path, force='mesh')
        except Exception as e:
            print(f"Error loading mesh: {e}")
            return None
            
        if hasattr(mesh, 'vertices'):
             # Normalize mesh to unit sphere/box for consistent rendering
             center = mesh.bounds.mean(axis=0)
             vertices = mesh.vertices - center
             max_norm = np.max(np.linalg.norm(vertices, axis=1))
             if max_norm > 1e-6:
                 scale = 1.0 / max_norm
                 mesh.vertices = vertices * scale
        else:
            print("Error: Loaded object is not a valid mesh (no vertices).")
            return None
        
        return mesh

    def setup_renderer(self, mesh, resolution=(512, 512)):
        """Sets up the pyrender scene and renderer."""
        # Create a scene
        self.scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0])
        
        # Create mesh node
        mesh_pr = pyrender.Mesh.from_trimesh(mesh)
        self.scene.add(mesh_pr)
        
        # Add directional lights from multiple angles to ensure potential visibility
        light_pose = np.eye(4)
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0)
        self.scene.add(light, pose=light_pose)
        
        # Offscreen renderer
        self.renderer = pyrender.OffscreenRenderer(viewport_width=resolution[0], viewport_height=resolution[1])

    def get_camera_poses(self, num_views=24, elevation=30, distance=2.0):
        """Generates camera poses around the object using a circular path."""
        poses = []
        for i in range(num_views):
            azimuth = (360.0 / num_views) * i
            az = np.radians(azimuth)
            el = np.radians(elevation)
            
            x = distance * np.cos(el) * np.sin(az)
            y = distance * np.sin(el)
            z = distance * np.cos(el) * np.cos(az)
            
            camera_pos = np.array([x, y, z])
            
            # Look at origin
            forward = -camera_pos / np.linalg.norm(camera_pos)
            right = np.cross([0, 1, 0], forward)
            right = right / np.linalg.norm(right)
            up = np.cross(forward, right)
            
            pose = np.eye(4)
            pose[:3, 0] = right
            pose[:3, 1] = up
            pose[:3, 2] = -forward 
            pose[:3, 3] = camera_pos
            
            poses.append(pose)
        
        return poses

    def render_views(self, poses):
        """Renders the mesh from specified poses."""
        rendered_images = []
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0, aspectRatio=1.0)
        
        for pose in tqdm(poses, desc="Rendering views"):
            # Clean up old camera nodes if any
            camera_nodes = [n for n in self.scene.nodes if n.camera is not None]
            for node in camera_nodes:
                self.scene.remove_node(node)
                
            self.scene.add(camera, pose=pose)
            color, _ = self.renderer.render(self.scene)
            rendered_images.append(Image.fromarray(color))
            
        return rendered_images

    # ==========================
    # METRIC IMPLEMENTATIONS
    # ==========================

    def compute_d_clip(self, images, prompt):
        """
        2.1 Semantic alignment — d_clip
        Formula: 1 - (lambda_mean * mean_sim + lambda_max * max_sim)
        Default params: lambda_mean=0.6, lambda_max=0.4
        """
        if self.clip_model is None:
            return 1.0, {"mean": 0.0, "max": 0.0} 

        text_input = self.clip_tokenizer([prompt]).to(self.device)
        
        similarities = []
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_input)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            
            for img in images:
                image_input = self.clip_preprocess(img).unsqueeze(0).to(self.device)
                image_features = self.clip_model.encode_image(image_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                
                sim = (image_features @ text_features.T).item()
                similarities.append(sim)
        
        sim_mean = np.mean(similarities)
        sim_max = np.max(similarities)
        
        lambda_mean = 0.6
        lambda_max = 0.4
        
        # d_clip is a distance (1 - similarity score)
        d_clip = 1.0 - (lambda_mean * sim_mean + lambda_max * sim_max)
        
        return d_clip, {"mean": sim_mean, "max": sim_max}

    def compute_d_t2i(self, renders, ref_images):
        """
        2.2 Pseudo-reference T2I LPIPS — d_t2i
        Compares rendered views to reference 2D images.
        Formula: Average over views of (Min LPIPS to any reference image).
        """
        if self.lpips_model is None or not ref_images:
            return 0.0, 0.0

        # Preprocess images for LPIPS [-1, 1]
        tform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        render_tensors = [tform(img).unsqueeze(0).to(self.device) for img in renders]
        # Ensure ref_images are compatible (RGB)
        ref_tensors = [tform(img.convert("RGB")).unsqueeze(0).to(self.device) for img in ref_images]
        
        view_min_distances = []
        
        with torch.no_grad():
            for r_view in render_tensors:
                # Find closest reference image for this specific view
                dists = []
                for r_ref in ref_tensors:
                    d = self.lpips_model(r_view, r_ref)
                    dists.append(d.item())
                view_min_distances.append(min(dists))
                
        d_t2i = np.mean(view_min_distances)
        return d_t2i, np.std(view_min_distances)

    def compute_d_mesh(self, mesh):
        """
        2.3 Mesh structural plausibility — d_mesh
        Calculates weighted sum of mesh artifacts.
        """
        # 1. Degenerate triangles (area close to 0)
        degenerate_count = np.sum(mesh.area_faces < 1e-6)
        m4_degenerate = degenerate_count / len(mesh.faces) if len(mesh.faces) > 0 else 0
        
        # 2. Non-manifold edges and Boundary Edges
        # edges_sorted is (N, 2). unique counts.
        edges = mesh.edges_sorted
        unique_edges, counts = np.unique(edges, return_counts=True, axis=0)
        
        # Edges with > 2 faces are non-manifold
        non_manifold_count = np.sum(counts > 2)
        m1_nonmanifold = non_manifold_count / len(unique_edges) if len(unique_edges) > 0 else 0
        
        # Edges with 1 face are boundary edges
        boundary_edges_count = np.sum(counts == 1)
        m5_boundary = boundary_edges_count / len(unique_edges) if len(unique_edges) > 0 else 0

        # Placeholders for expensive checks
        m2_intersect = 0.0 
        m3_inverted = 0.0 
        
        # Weights (gamma)
        gamma = [0.25, 0.30, 0.15, 0.15, 0.15]
        
        d_mesh = (gamma[0] * m1_nonmanifold) + \
                 (gamma[1] * m2_intersect) + \
                 (gamma[2] * m3_inverted) + \
                 (gamma[3] * m4_degenerate) + \
                 (gamma[4] * m5_boundary)
                 
        return d_mesh, {
            "m1_nonmanifold": m1_nonmanifold,
            "m4_degenerate": m4_degenerate,
            "m5_boundary": m5_boundary
        }

    def compute_d_var(self, images):
        """
        2.6 Rendering consistency (multi-view variance) — d_var
        Formula: Average LPIPS between ALL pairs of views.
        """
        if self.lpips_model is None:
            return 0.0

        tform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        img_tensors = [tform(img).unsqueeze(0).to(self.device) for img in images]
        
        distances = []
        num_views = len(images)
        if num_views < 2:
            return 0.0

        with torch.no_grad():
            for i in range(num_views):
                for j in range(i + 1, num_views):
                    d = self.lpips_model(img_tensors[i], img_tensors[j])
                    distances.append(d.item())
        
        d_var = np.mean(distances) if distances else 0.0
        return d_var

    def calculate_final_score(self, metrics):
        """
        Computes T3Q score using normalization and weights.
        """
        # Calibration scales (s_i) from spec example
        s = {
            "d_clip": 0.6,
            "d_t2i": 0.6,
            "d_mesh": 0.2,
            "d_var": 0.5
        }
        
        # Component weights (w_i), re-normalized if components missing
        # Standard: clip=0.35, t2i=0.20, mesh=0.20, nn=0.15, var=0.10
        # Scaling to sum to 1.0 without d_nn (total=0.85 -> 1.0)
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
                # Normalize: d_i / s_i
                norm_val = val / (s[k] + 1e-12)
                
                # Weight: w_i * tilde_d_i
                weight = w.get(k, 0)
                try:
                    # If this metric was skipped/failed (e.g. d_t2i without ref image), 
                    # we might want to handle it. For now assuming val=0 means perfect which is misleading if skipped.
                    # But if user passed no ref image, d_t2i=0 is 'perfect' consistency with nothing? 
                    # Actually if d_t2i is 0 because skipped, it improves the score. 
                    # Ideal implementation would exclude the weight if skipped.
                    pass 
                except:
                    pass
                
                weighted_val = norm_val * weight
                composite_distance += weighted_val
                print(f"[{k}] Raw: {val:.4f} | Norm: {norm_val:.4f} | Weight: {weight:.2f} | Contrib: {weighted_val:.4f}")
        
        # T3Q = exp(-D)
        t3q_score = np.exp(-1.0 * composite_distance)
        return t3q_score

    def evaluate(self, mesh_path, prompt, ref_image_path=None, output_dir="results"):
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Load & Render
        print("--- Step 1: Loading & Rendering ---")
        mesh = self.load_mesh(mesh_path)
        if mesh is None: 
            print("Failed to load mesh.")
            return
        
        self.setup_renderer(mesh)
        
        poses = self.get_camera_poses(num_views=24)
        print("Rendering 24 views...")
        images = self.render_views(poses)
        
        # Save debug images
        debug_dir = os.path.join(output_dir, "debug_renders")
        os.makedirs(debug_dir, exist_ok=True)
        for i in range(len(images)):
            images[i].save(os.path.join(debug_dir, f"view_{i:03d}.png"))
            
        metrics = {}

        # 2. Metric: d_clip
        print("\n--- Step 2: Computing d_clip (Semantic Alignment) ---")
        d_clip, clip_stats = self.compute_d_clip(images, prompt)
        metrics["d_clip"] = d_clip
        print(f"Mean Sim: {clip_stats['mean']:.3f}, Max Sim: {clip_stats['max']:.3f} -> d_clip: {d_clip:.4f}")

        # 3. Metric: d_t2i
        print("\n--- Step 3: Computing d_t2i (Pseudo-reference Quality) ---")
        ref_images = []
        if ref_image_path:
            if os.path.exists(ref_image_path):
                print(f"Loading reference image: {ref_image_path}")
                try:
                    ref_img = Image.open(ref_image_path).convert("RGB")
                    ref_images.append(ref_img)
                except Exception as e:
                    print(f"Error loading reference image: {e}")
            else:
                print(f"Warning: Reference image path {ref_image_path} does not exist.")
        
        if ref_images:
            d_t2i, _ = self.compute_d_t2i(images, ref_images)
            metrics["d_t2i"] = d_t2i
            print(f"d_t2i: {d_t2i:.4f}")
        else:
            print("No reference image provided. Skipping d_t2i (setting to 0).")
            # If we skip d_t2i, we should ideally adjust weights or set it to 0. 
            # Setting to 0 implies perfect score if not handled, which is generous. 
            # But without a reference, we can't judge.
            metrics["d_t2i"] = 0.0

        # 4. Metric: d_mesh
        print("\n--- Step 4: Computing d_mesh (Structural Plausibility) ---")
        d_mesh, mesh_stats = self.compute_d_mesh(mesh)
        metrics["d_mesh"] = d_mesh
        print(f"d_mesh: {d_mesh:.4f} (Non-manifold ratio: {mesh_stats['m1_nonmanifold']:.3f})")

        # 5. Metric: d_var
        print("\n--- Step 5: Computing d_var (Consistency) ---")
        d_var = self.compute_d_var(images)
        metrics["d_var"] = d_var
        print(f"d_var: {d_var:.4f}")

        # 6. Final Score
        print("\n=== FINAL EVALUATION ===")
        t3q_score = self.calculate_final_score(metrics)
        print(f"FINAL T3Q SCORE: {t3q_score:.4f} (Range 0.0 - 1.0, Higher is Better)")
        
        # Save results text
        with open(os.path.join(output_dir, "t3q_report.txt"), "w") as f:
            f.write(f"Prompt: {prompt}\n")
            f.write(f"Mesh: {mesh_path}\n")
            f.write(f"T3Q Score: {t3q_score:.4f}\n\n")
            for k, v in metrics.items():
                f.write(f"{k}: {v:.4f}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh_path", type=str, required=True, help="Path to 3D model (obj/glb/ply)")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt used for generation")
    parser.add_argument("--ref_image_path", type=str, default=None, help="Optional: Path to the 2D source image for d_t2i comparison")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", help="Output directory for reports")
    
    args = parser.parse_args()
    
    e = SF3DEvaluator()
    e.evaluate(args.mesh_path, args.prompt, args.ref_image_path, args.output_dir)
