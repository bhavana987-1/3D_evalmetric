import trimesh
import numpy as np
import pyrender
from tqdm import tqdm
from PIL import Image

class Renderer:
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