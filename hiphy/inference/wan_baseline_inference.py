import torch
from diffusers.utils import export_to_video
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
import os
import json
import random
import time



# Available models: Wan-AI/Wan2.1-T2V-14B-Diffusers, Wan-AI/Wan2.1-T2V-1.3B-Diffusers
model_id = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
flow_shift = 5.0 # 5.0 for 720P, 3.0 for 480P
scheduler = UniPCMultistepScheduler(prediction_type='flow_prediction', use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=flow_shift)
# pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
# Load with low_cpu_mem_usage and ensure the encoder is handled

pipe = WanPipeline.from_pretrained(
    model_id, 
    vae=vae, 
    torch_dtype=torch.bfloat16,
    # low_cpu_mem_usage=True 
)

pipe.text_encoder.to(torch.bfloat16)
pipe.scheduler = scheduler

pipe.to(f"cuda:0")

negative_prompt = "blurry, soft focus, out of focus, low quality, worst quality, low resolution, pixelated, jpeg artifacts, grainy, noisy, watermark, text, static, overexposed, underexposed, bad anatomy, deformed, disfigured, amateur, poorly drawn"

pipe.load_lora_weights(
    "Kijai/WanVideo_comfy",
    # weight_name="Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors",
    weight_name="Wan21_CausVid_14B_T2V_lora_rank32_v2.safetensors",
    adapter_name="wan_lora"
)
pipe.set_adapters("wan_lora", 0.53)


# pipe.transformer = pipe.transformer.to(torch.float16)
dest_folder = "/path/to/data/video_physics/wan_comp"


device = pipe._execution_device
prompt_path = "/path/to/home/video_reasoning/datasets/video_phy_res.jsonl"
prompt =  "A hand throws a water balloon, creating a splash when it lands."
# prompt_og = "a person peeling an apple"
seed_list = [random.randint(0, 2**32) for _ in range(2)]
# seed = 0
# name = prompt.replace(" ", "_")
# output = pipe(
#             prompt=prompt,
#             negative_prompt=negative_prompt,
#             # height=480,
#             # width=832,
#             height = 720,
#             width = 1280,
#             num_frames=81,
#             guidance_scale=1.0,
#             num_inference_steps=8,
#             generator = torch.Generator(device).manual_seed((seed)),
#             ).frames[0]
# output_path = os.path.join(f"{dest_folder}/wan14b", f"{name}_og_{seed}.mp4")
# export_to_video(output, output_path, fps=18)
with open(prompt_path, "r") as f:
    for line in f:
        data = json.loads(line)
        original = list(data.keys())[0]
        extended = list(data.values())[0]
        name = original.replace(" ", "_")    
        for k,  seed in enumerate(seed_list):
            output = pipe(
                prompt=extended,
                negative_prompt=negative_prompt,
                # height=480,
                # width=832,
                height = 720,
                width = 1280,
                num_frames=81,
                guidance_scale=1.0,
                num_inference_steps=8,
                generator = torch.Generator(device).manual_seed((seed)),
                ).frames[0]
            output_path = os.path.join(f"{dest_folder}/ours", f"{name}_ours_{seed}.mp4")
            export_to_video(output, output_path, fps=18)


            if k <= 0:
                output = pipe(
                    prompt=original,
                    negative_prompt=negative_prompt,
                    # height=480,
                    # width=832,
                    height = 720,
                    width = 1280,
                    num_frames=81,
                    guidance_scale=1.0,
                    num_inference_steps=8,
                    generator = torch.Generator(device).manual_seed((seed)),
                    ).frames[0]
                
                output_path = os.path.join(f"{dest_folder}/base", f"{name}_base_{seed}.mp4")
                export_to_video(output, output_path, fps=18)
