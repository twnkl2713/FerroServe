from huggingface_hub import hf_hub_download

files = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
for f in files:
    hf_hub_download(
        repo_id="Qwen/Qwen2-0.5B-Instruct",
        filename=f,
        local_dir="models/Qwen2-0.5B-Instruct"
    )
    print(f"Downloaded: {f}")