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
import hashlib
import os
import tempfile

import numpy as np
import torch
from transformers import (
    CLIPImageProcessor,
    CLIPModel,
    CLIPProcessor,
    CLIPVisionModelWithProjection,
)

from clip_prompts import PROMPTS

CLIP_MODEL = "openai/clip-vit-base-patch16"   # ~600 MB, downloaded once
NEGATIVE_THRESHOLD = 0.6  # reject when non-dish prompts hold at least this share of CLIP's probability
AGREE_TOP_K = 2           # the predicted dish must be among CLIP's top-2 prompts, otherwise it is rejected


def _load_pretrained(cls, model_id, **kwargs):
    """Prefer local Hugging Face cache to avoid slow network checks on every restart."""
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(model_id, **kwargs)


def _prompt_cache_path():
    raw = f"{CLIP_MODEL}|" + "|".join(f"{k}:{v}" for k, v in PROMPTS)
    sig = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return os.path.join(tempfile.gettempdir(), f"indian_food_clip_text_{sig}.npy")


class NonDishChecker:
    def __init__(self):
        self.keys = [k for k, _ in PROMPTS]
        self.is_negative = np.array([k.startswith("neg:") for k in self.keys])
        cache_path = _prompt_cache_path()

        if os.path.exists(cache_path):
            # Fast path: skip loading the CLIP text encoder completely since prompt embeddings are cached.
            self.text_emb = torch.from_numpy(np.load(cache_path))
            self._vision_with_proj = _load_pretrained(CLIPVisionModelWithProjection, CLIP_MODEL).eval()
            self.image_processor = _load_pretrained(CLIPImageProcessor, CLIP_MODEL)
            self._vision_model = None
            self._visual_projection = None
        else:
            full_model = _load_pretrained(CLIPModel, CLIP_MODEL).eval()
            processor = _load_pretrained(CLIPProcessor, CLIP_MODEL)
            with torch.inference_mode():
                text = processor(text=[p for _, p in PROMPTS], return_tensors="pt", padding=True)
                emb = full_model.text_projection(full_model.text_model(**text).pooler_output)
                self.text_emb = emb / emb.norm(dim=-1, keepdim=True)
            try:
                np.save(cache_path, self.text_emb.cpu().numpy())
            except OSError:
                pass
            self._vision_with_proj = None
            self._vision_model = full_model.vision_model
            self._visual_projection = full_model.visual_projection
            self.image_processor = processor.image_processor

    def check(self, image, dish=None):
        """Return what the image looks like instead (e.g. 'orange juice'), or None if it looks like a supported dish.

        When `dish` (the dish model's prediction) is given, CLIP must also rank that dish among its
        top AGREE_TOP_K prompts. This catches unknown dishes that are not in the prompt list:
        the model maps them to a similar dish, but CLIP does not agree that the photo shows it.
        """
        with torch.inference_mode():
            pixels = self.image_processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
            if self._vision_with_proj is not None:
                emb = self._vision_with_proj(pixel_values=pixels).image_embeds
            else:
                emb = self._visual_projection(self._vision_model(pixel_values=pixels).pooler_output)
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
