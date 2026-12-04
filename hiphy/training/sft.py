import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer
from datasets import load_dataset
from transformers import TrainingArguments
import os

model_name = "Qwen/Qwen2-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load your dataset
dataset = load_dataset(
    "json", 
    data_files="datasets/splits/sft_train.jsonl"
)["train"]

training_args = TrainingArguments(
    output_dir="checkpoints/checkpoints_SFT_7B",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    save_strategy="steps",
    save_steps=25,
    logging_steps=25,
    report_to="none",
    max_steps=50,               # 👈 Train for 50 steps only
    num_train_epochs=1,      # optional: ignored when max_steps is set
)

trainer = SFTTrainer(
    model=model_name,
    train_dataset=dataset,
    args=training_args,
    processing_class=tokenizer,
)

trainer.train()

# # # --- Consolidate checkpoint on main process ---
# if torch.distributed.get_rank() == 0 or not torch.distributed.is_initialized():
#     print("Consolidating checkpoint...")
#     output_dir = os.path.join(training_args.output_dir, "final_consolidated")
#     trainer.model.save_pretrained(output_dir)
#     tokenizer.save_pretrained(output_dir)
#     print(f"✅ Consolidated checkpoint saved to {output_dir}")
