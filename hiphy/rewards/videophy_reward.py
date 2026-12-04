import os
import re
import sys
import tempfile
import torch
import numpy as np
from PIL import Image
from typing import List, Optional, Union, Dict
from collections import defaultdict

# --- PATH FIX: Run from outside the directory ---
# Assuming this script is outside and 'videophy' is a folder in the same directory
current_dir = os.path.dirname(os.path.abspath(__file__))
videophy_path = os.path.join(current_dir, 'videophy')
if os.path.exists(videophy_path) and videophy_path not in sys.path:
    sys.path.insert(0, videophy_path)

# Now imports will work even if you are outside the folder
from peft import LoraConfig, get_peft_model
from transformers.models.llama.tokenization_llama import LlamaTokenizer
from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration
from mplug_owl_video.processing_mplug_owl import MplugOwlImageProcessor, MplugOwlProcessor
from diffusers.utils import export_to_video

# Import original templates if available, otherwise use these hardcoded ones
try:
    from template import PROMPT_SA, PROMPT_PHYSICS, PROMPT_RULE
except ImportError:
    # Exact strings used in the original VideoPhy inference
    PROMPT_SA = "Does this video match the description: \"{caption}\"? Please rate the video on a scale from 0 to 5, where 5 indicates a perfect match and 0 indicates no relevance."
    PROMPT_PHYSICS = "Does this video adhere to the physical laws? Rate the video on a scale from 0 to 5, where 5 means full compliance and 0 means significant violations."
    PROMPT_RULE = "Does the video follow the physical rule: \"{rule}\"?"

# ── Helper: Exact key modification from your script ──────────────────
def _modify_keys(state_dict):
    new_state_dict = defaultdict()
    pattern = re.compile(r'.*language_model.*\.(q_proj|v_proj|k_proj|o_proj|gate_proj|down_proj|up_proj).weight')
    for key, value in state_dict.items():
        if pattern.match(key):
            parts = key.split('.')
            parts.insert(-1, 'base_layer')
            key = '.'.join(parts)
        new_state_dict[key] = value
    return new_state_dict

# ── Class Definition ────────────────────────────────────────────────
class VideoPhyRewardModel:
    def __init__(
        self,
        checkpoint: str,
        lora_checkpoint: Optional[str] = None,
        device: str = "cuda",
        num_frames: int = 32,
    ):
        self.device = device
        self.num_frames = num_frames
        self.num_map = {
            "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5
        }
        self.generate_kwargs = {
            'do_sample': False,
            'top_k': 1,
            'temperature': 0.001,
            'max_length': 256,
        }

        # 1. Load Processors
        self.tokenizer = LlamaTokenizer.from_pretrained(checkpoint)
        image_processor = MplugOwlImageProcessor.from_pretrained(checkpoint)
        self.processor = MplugOwlProcessor(image_processor, self.tokenizer)

        # 2. Instantiate Model (Exact matching of script loading logic)
        self.model = MplugOwlForConditionalGeneration.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            device_map={'': 'cpu'}
        )
        
        # 3. Apply LoRA (Exact matching of script logic)
        if lora_checkpoint:
            peft_config = LoraConfig(
                target_modules=r'.*language_model.*\.(q_proj|v_proj|k_proj|o_proj|gate_proj|down_proj|up_proj)', 
                inference_mode=True, r=32, lora_alpha=32, lora_dropout=0.05
            )
            self.model = get_peft_model(self.model, peft_config)
            with open(lora_checkpoint, 'rb') as f:
                ckpt = torch.load(f, map_location=torch.device("cpu"))
            try:
                self.model.load_state_dict(ckpt)
            except:
                ckpt = _modify_keys(ckpt)
                self.model.load_state_dict(ckpt)
        
        self.model = self.model.to(self.device).to(torch.bfloat16)
        self.model.eval()

    def _parse_score(self, output: str) -> int:
        output_lower = output.lower().strip()
        for key, val in self.num_map.items():
            if key in output_lower:
                return val
        # Digits fallback
        digits = ''.join([c for c in output_lower if c.isdigit()])
        if digits and int(digits[0]) in self.num_map.values():
            return int(digits[0])
        return 0

    def _prepare_video_path(self, frames) -> str:
        """Handles FrameCache output or path strings."""
        if isinstance(frames, str):
            return frames
        
        # If it's a tensor from FrameCache [B, T, C, H, W]
        if isinstance(frames, torch.Tensor):
            if frames.ndim == 5: frames = frames[0] # Take first in batch
            # Export to temp video as mPLUG-Owl processor expects a path
            tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            tmp.close()
            # Convert [T, C, H, W] to list of PIL
            frames_np = (frames.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            pil_frames = [Image.fromarray(f) for f in frames_np]
            export_to_video(pil_frames, tmp.name, fps=16)
            return tmp.name
        return frames

    @torch.no_grad()
    def _inference(self, video_input: Union[str, torch.Tensor], prompt: str) -> int:
        video_path = self._prepare_video_path(video_input)
        
        inputs = self.processor(text=[prompt], videos=[video_path], num_frames=self.num_frames, return_tensors='pt')
        inputs = {k: v.bfloat16() if v.dtype == torch.float else v for k, v in inputs.items()}
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        res = self.model.generate(**inputs, **self.generate_kwargs)
        output = self.tokenizer.decode(res.tolist()[0], skip_special_tokens=True)
        
        # Cleanup temp video if we created one
        if not isinstance(video_input, str) and os.path.exists(video_path):
            os.remove(video_path)
            
        return self._parse_score(output)

    # --- Separate function calls as requested ---
    def score_sa(self, frames, caption: str) -> int:
        """Call for Semantic Alignment."""
        prompt = PROMPT_SA.format(caption=caption)
        return self._inference(frames, prompt)

    def score_pc(self, frames) -> int:
        """Call for Physical Commonsense."""
        return self._inference(frames, PROMPT_PHYSICS)