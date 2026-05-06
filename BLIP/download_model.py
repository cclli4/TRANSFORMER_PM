from huggingface_hub import hf_hub_download

file_path = hf_hub_download(
    repo_id="Salesforce/blip-image-captioning-base",
    filename="pytorch_model.bin"
)

print("Downloaded to:", file_path)