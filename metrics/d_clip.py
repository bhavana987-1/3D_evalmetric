import torch
import numpy as np
import open_clip

class DClip:
    def __init__(self, device):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32-quickgelu',
            pretrained='openai',
            device=device
        )
        self.tokenizer = open_clip.get_tokenizer('ViT-B-32-quickgelu')

    def compute(self, images, prompt):
        text_input = self.tokenizer([prompt]).to(self.device)

        similarities = []
        with torch.no_grad():
            text_features = self.model.encode_text(text_input)
            text_features /= text_features.norm(dim=-1, keepdim=True)

            for img in images:
                image_input = self.preprocess(img).unsqueeze(0).to(self.device)
                image_features = self.model.encode_image(image_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)

                sim = (image_features @ text_features.T).item()
                similarities.append(sim)

        sim_mean = np.mean(similarities)
        sim_max = np.max(similarities)

        d_clip = 1.0 - (0.6 * sim_mean + 0.4 * sim_max)
        return d_clip
