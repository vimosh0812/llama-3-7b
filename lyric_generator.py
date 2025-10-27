import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
# We need these new imports
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from torch.optim import AdamW
from tqdm import tqdm
# We need these new imports for QLoRA
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

class LyricDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __getitem__(self, idx):
        return {key: val[idx] for key, val in self.encodings.items()}

    def __len__(self):
        return len(self.encodings['input_ids'])

def load_emotion_data(csv_path, limit=5000):
    # Load CSV and drop rows with missing target or emotion
    df = pd.read_csv(csv_path).dropna(subset=['seed', 'emotion', 'target'])
    
    # Use only the first `limit` rows
    # df = df.head(limit)
    
    seeds = df['seed'].tolist()
    emotions = df['emotion'].tolist()
    targets = df['target'].tolist()
    return seeds, emotions, targets


def preprocess_emotion_data(seeds, emotions, targets, tokenizer, max_length=128):
    # Format: "Seed:<seed> Emotion:<emotion> <sep> <target>"
    # We add the eos_token to tell the model when the generation should end
    texts = [f"Seed:{s} Emotion:{e} <sep> {t}{tokenizer.eos_token}" for s, e, t in zip(seeds, emotions, targets)]
    
    encodings = tokenizer(
        texts,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors='pt'
    )

    # Labels: ignore padding tokens
    # We clone input_ids as labels are typically the same in Causal LM
    labels = encodings["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100
    encodings["labels"] = labels
    return encodings

def train_emotion_model(csv_path, model_name="abhinand/tamil-llama-7b-base-v0.1", epochs=1, batch_size=1, lr=5e-5, max_length=128):
    print("Loading data...")
    seeds, emotions, targets = load_emotion_data(csv_path)

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        # Set pad token to eos token if not present
        tokenizer.pad_token = tokenizer.eos_token
        
    # --- QLoRA CHANGES START HERE ---

    # 1. Define the 4-bit quantization configuration
    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
        # bnb_4bit_quant_type="nf4",               # Use "nf4" (recommended)
        # bnb_4bit_compute_dtype=torch.bfloat16,  # Use bfloat16 for compute
        # bnb_4bit_use_double_quant=True,         # Use nested quantization
    )

    # 2. Load the model with the 4-bit config
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,   # Load model in bfloat16
        device_map="auto",          # Automatically map model to GPU
    )
    
    # Update model's config to use the new pad token ID
    model.config.pad_token_id = tokenizer.pad_token_id
    model.resize_token_embeddings(len(tokenizer)) # Resize for new tokens if any
    
    # 3. Prepare the model for k-bit training (PEFT)
    model = prepare_model_for_kbit_training(model)

    # 4. Define the LoRA (PEFT) configuration
    lora_config = LoraConfig(
        r=8,                          # Rank (lower = fewer params, less memory)
        lora_alpha=16,                # Scaling factor
        target_modules=["q_proj", "v_proj"], # Target modules (common for Llama)
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # 5. Wrap the model with PEFT
    model = get_peft_model(model, lora_config)

    print("Model prepared with QLoRA:")
    model.print_trainable_parameters()
    
    # --- QLoRA CHANGES END HERE ---


    print("Preprocessing dataset...")
    encodings = preprocess_emotion_data(seeds, emotions, targets, tokenizer, max_length)
    dataset = LyricDataset(encodings)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # We no longer need model.to(device) because `device_map="auto"` handled it
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device} (with device_map='auto')")

    optimizer = AdamW(model.parameters(), lr=lr)
    model.train()

    for epoch in range(epochs):
        total_loss = 0
        loop = tqdm(dataloader, leave=True)
        for batch in loop:
            # Move batch to the same device as the model (usually GPU 0)
            batch = {k: v.to(device) for k, v in batch.items()}
            
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loop.set_description(f"epoch {epoch+1} loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed. Avg loss: {avg_loss:.4f}")

    save_path = "/kaggle/working/fine_tuned_emotion_model"
    os.makedirs(save_path, exist_ok=True)
    
    # This will save only the trained LoRA adapters, not the whole 7B model
    model.save_pretrained(save_path) 
    tokenizer.save_pretrained(save_path)
    print(f"Model (LoRA adapters) saved at: {save_path}")

if __name__ == "__main__":
    train_emotion_model(csv_path="reordered.csv")