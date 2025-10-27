from huggingface_hub import HfApi

token = ""  # your HF token
api = HfApi()
repo_id = "vimosh-v/llama-3-7b"  # new repo for LLaMA 3

# Create repo (if not already created)
api.create_repo(repo_id=repo_id, token=token, private=False, exist_ok=True)

# Upload your fine-tuned LLaMA 3 model folder
api.upload_folder(
    folder_path="output/llama-3-7b",
    repo_id=repo_id,
    token=token
)