from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    repo_type="dataset",
    local_dir="data/raw"
)

print("Dataset downloaded successfully!")