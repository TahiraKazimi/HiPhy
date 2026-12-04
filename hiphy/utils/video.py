import torch
from diffusers.utils import export_to_video
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
import unicodedata, re, os
import random
from typing import Any, Dict, Tuple

def _slugify(text: str, max_len: int = 60) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("Wan-AI/Wan2.1-T2V-1.3B-Diffusers_")
    return (text[:max_len] or "caption")

def _freeze_kwargs(d: Dict[str, Any]) -> Tuple:
    items = []
    for k, v in sorted(d.items()):
        if isinstance(v, (list, tuple)):
            v = tuple(v)
        elif isinstance(v, dict):
            v = tuple(sorted(v.items()))
        items.append((k, v))
    return tuple(items)

class FrameCache:
    def __init__(self, video_generator, frame_skip):
        self.video_generator = video_generator
        self.frame_skip = frame_skip
        self._frames = None
        self._key = None
    
    def get_frames(
        self,
        generation_kwargs,
    ):
        key = _freeze_kwargs(generation_kwargs)
        if key != self._key or self._frames is None:
            self._frames = self.video_generator(**generation_kwargs)[:,::self.frame_skip,:,:,:]
            self._key = key
        return self._frames     

class VideoGenerator:
    def __init__(
        self,
        model_id,
        device,
        lora_checkpoint='Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors',
        lora_weight=0.54,
    ):
    
        # Available models: Wan-AI/Wan2.1-T2V-14B-Diffusers, Wan-AI/Wan2.1-T2V-1.3B-Diffusers
        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        # vae.enable_tiling()
        # vae.enable_slicing()
        # flow_shift = 3.0 # 5.0 for 720P, 3.0 for 480P
        # scheduler = UniPCMultistepScheduler(prediction_type='flow_prediction', use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=flow_shift)
        pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
        #pipe.scheduler = scheduler
        pipe.to(device)

        if lora_checkpoint:
            pipe.load_lora_weights(
                "Kijai/WanVideo_comfy",
                weight_name=lora_checkpoint,
                adapter_name="wan_lora"
            )
            pipe.set_adapters("wan_lora", lora_weight)

        self.pipe = pipe
    
    @torch.no_grad()
    def __call__(
        self,
        prompt,
        height,
        width,
        frames,
        guidance_scale,
        inference_steps,
        seed=None,
        output_dir=None,
        fps=16,
    ):
        prompt = [prompt] if isinstance(prompt, str) else prompt
        B = len(prompt)
        if seed is None:
            seed = random.randint(0,100000)
        generators = [torch.Generator(device="cuda").manual_seed(seed) for _ in range(B)] # Ensuring all have same noise init

        frames = self.pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_frames=frames,
            guidance_scale=guidance_scale,
            num_inference_steps=inference_steps,
            generator=generators,
        ).frames

        if output_dir:
            if isinstance(output_dir, str):
                output_dir = [output_dir] * B
            for i, video in enumerate(frames):
                fname = f'{_slugify(prompt[i])}__{seed}__{i}.mp4'
                out_path = os.path.join(output_dir[i], fname)
                export_to_video(video, out_path, fps=16)

        return frames
    def to_device(self, device):
        self.pipe.to(device)
    
    def to_cpu(self):
        self.pipe.to("cpu")
        torch.cuda.empty_cache()

if __name__ == "__main__":
    import os
    import torch

    # -------------------------
    # Core settings (match train script)
    # -------------------------
    model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    lora_ckpt = "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors"
    lora_weight = 0.54

    height = 400
    width = 400
    num_frames = 49
    guidance_scale = 1.0      # --cfg
    inference_steps = 4
    seed = 1234
    fps = 16

    prompt = "A beautiful colorful cartoon spaceship flying through a dreamy galaxy, cinematic lighting"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = "./outputs"
    os.makedirs(output_dir, exist_ok=True)

    print("Loading video model...")
    generator = VideoGenerator(
        model_id=model_id,
        device=device,
        lora_checkpoint=lora_ckpt,
        lora_weight=lora_weight,
    )

    print("Generating video...")
    generator(
        prompt=prompt,
        height=height,
        width=width,
        frames=num_frames,
        guidance_scale=guidance_scale,
        inference_steps=inference_steps,
        seed=seed,
        output_dir=output_dir,
        fps=fps,
    )

    print(f"Video saved to {output_dir}")

# if __name__ == "__main__":
#     import os
#     import torch

#     # Model / device
#     model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # “Known-good” settings (close to the model card)
#     prompt = "A cinematic drone shot of waves crashing against a rocky coastline at sunset"
#     negative_prompt = (
#         "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
#         "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
#         "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
#         "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
#         "in the background, walking backwards"
#     )

#     height = 480
#     width = 832
#     num_frames = 81
#     guidance_scale = 6.0
#     inference_steps = 50
#     seed = 1234
#     fps = 16

#     output_dir = "./outputs_test"
#     os.makedirs(output_dir, exist_ok=True)

#     print("Loading video model...")
#     generator = VideoGenerator(
#         model_id=model_id,
#         device=device,
#         lora_checkpoint=None,  # keep this off for the first test
#     )

#     # IMPORTANT: your VideoGenerator currently doesn't accept negative_prompt.
#     # We'll call the pipeline directly here so the test matches the docs.
#     print("Generating video...")
#     g = torch.Generator(device=generator.pipe.device).manual_seed(seed)

#     result = generator.pipe(
#         prompt=[prompt],
#         negative_prompt=[negative_prompt],
#         height=height,
#         width=width,
#         num_frames=num_frames,
#         guidance_scale=guidance_scale,
#         num_inference_steps=inference_steps,
#         generator=g,
#     )

#     video = result.frames[0]

#     out_path = os.path.join(output_dir, f"{_slugify(prompt)}__{seed}__0.mp4")
#     export_to_video(video, out_path, fps=fps)

#     # Quick sanity print
#     try:
#         import numpy as np
#         arr = np.asarray(video)
#         print("Video array:", arr.shape, arr.dtype, "min/max/mean:", arr.min(), arr.max(), arr.mean())
#     except Exception as e:
#         print("Could not summarize video array:", e)

#     print(f"Saved: {out_path}")


