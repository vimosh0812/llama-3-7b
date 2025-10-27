import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def generate_lyrics(seed, emotion, model_path, max_length=128, temperature=0.7, top_p=0.9):
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype=torch.bfloat16)
    
    # Make sure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    model.eval()

    # Prepare input text
    prompt = f"Seed:{seed} Emotion:{emotion} <sep>"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Generate output
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )

    # Decode generated text (skip prompt part)
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text[len(prompt):].strip()

if __name__ == "__main__":
    model_path = "./output/llama-3-7b"  # Path where you saved your LoRA adapters
    seed = "உள்ளங்கையில் உன்னை வைத்து தாங்கும் வரம் வேண்டும் அது ஒன்றே போதும் தாலாட்ட காதல் வந்தால்"  # Example seed
    emotion = "காதல்"   # Example emotion

    lyrics = generate_lyrics(seed, emotion, model_path)
    print("Generated Lyrics:\n")
    print(lyrics)