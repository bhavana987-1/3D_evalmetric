import torch
import numpy as np
import lpips
from torchvision import transforms

class DT2I:
    def __init__(self, device):
        self.device = device
        self.model = lpips.LPIPS(net='vgg').to(device)

        self.tform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
        ])

    def compute(self, renders, ref_images):
        render_tensors = [self.tform(img).unsqueeze(0).to(self.device) for img in renders]
        ref_tensors = [self.tform(img).unsqueeze(0).to(self.device) for img in ref_images]

        distances = []
        with torch.no_grad():
            for r in render_tensors:
                dists = [self.model(r, ref).item() for ref in ref_tensors]
                distances.append(min(dists))

        return np.mean(distances)
