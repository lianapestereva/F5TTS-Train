from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Misha24-10/F5-TTS_RUSSIAN",
    local_dir="./F5-TTS_RUSSIAN", 
    local_dir_use_symlinks=False,  
    revision="main"               
)