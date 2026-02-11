import torch
import numpy as np
import lpips
from torchvision import transforms

class DVar:
    def __init__(self, device):
        self.device = device
        self.model = lpips.LPIPS(net='vgg').to(device)

        self.tform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
        ])

    def compute(self, images):
        if len(images) < 2:
            return 0.0

        img_tensors = [self.tform(img).unsqueeze(0).to(self.device) for img in images]

        distances = []
        with torch.no_grad():
            for i in range(len(img_tensors)):
                for j in range(i+1, len(img_tensors)):
                    d = self.model(img_tensors[i], img_tensors[j])
                    distances.append(d.item())

        return np.mean(distances)
