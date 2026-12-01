from huggingface_hub import snapshot_download

MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
MODEL_DIR = "models/sd3.5-medium"


def main():
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=MODEL_DIR,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "text_encoder_2/*",
            "text_encoder_3/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "tokenizer_3/*",
            "transformer/*",
            "vae/*",
        ],
    )

    print("Model downloaded successfully.")


if __name__ == "__main__":
    main()
