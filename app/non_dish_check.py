"""
Second-opinion check for images that are not one of the 16 supported dishes
(e.g. juice, pizza, tacos, people, animals).

The dish classifier can only answer with one of its 17 classes, so an unsupported food is
mapped to the most similar supported dish (juice -> chai, pizza -> butter naan).
This module asks CLIP, a general image-text model, whether the photo looks more like one of
the supported dishes or like something else (see clip_prompts.py). If "something else" wins
clearly, the app reports that the photo is not a supported dish.

It does not change the dish classifier or its predictions; it can only reject them.
"""
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from clip_prompts import PROMPTS

CLIP_MODEL = "openai/clip-vit-base-patch16"   # ~600 MB, downloaded once
NEGATIVE_THRESHOLD = 0.6  # reject when non-dish prompts hold at least this share of CLIP's probability
AGREE_TOP_K = 2           # the predicted dish must be among CLIP's top-2 prompts, otherwise it is rejected


class NonDishChecker:
    def __init__(self):
        self.model = CLIPModel.from_pretrained(CLIP_MODEL).eval()
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
        self.keys = [k for k, _ in PROMPTS]
        self.is_negative = np.array([k.startswith("neg:") for k in self.keys])
        with torch.no_grad():
            text = self.processor(text=[p for _, p in PROMPTS], return_tensors="pt", padding=True)
            emb = self.model.text_projection(self.model.text_model(**text).pooler_output)
            self.text_emb = emb / emb.norm(dim=-1, keepdim=True)

    def check(self, image, dish=None):
        """Return what the image looks like instead (e.g. 'orange juice'), or None if it looks like a supported dish.

        When `dish` (the dish model's prediction) is given, CLIP must also rank that dish among its
        top AGREE_TOP_K prompts. This catches unknown dishes that are not in the prompt list:
        the model maps them to a similar dish, but CLIP does not agree that the photo shows it.
        """
        with torch.no_grad():
            pixels = self.processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
            emb = self.model.visual_projection(self.model.vision_model(pixel_values=pixels).pooler_output)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            logits = (100 * emb @ self.text_emb.T)[0].numpy()
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        top = int(probs.argmax())
        if self.is_negative[top] and probs[self.is_negative].sum() >= NEGATIVE_THRESHOLD:
            return self.keys[top][len("neg:"):]
        if dish in self.keys:
            rank = int((probs > probs[self.keys.index(dish)]).sum()) + 1
            if rank > AGREE_TOP_K:
                top_name = self.keys[top]
                return top_name[len("neg:"):] if top_name.startswith("neg:") else top_name.replace("_", " ")
        return None
