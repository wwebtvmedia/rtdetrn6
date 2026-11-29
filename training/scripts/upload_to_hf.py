
import os
import sys
from huggingface_hub import HfApi, create_repo, get_token


def upload_to_hf(repo_id, local_path, path_in_repo, token, repo_type="model"):
    api = HfApi(token=token)
    print(f"Uploading {local_path} -> {repo_id}/{path_in_repo}...")
    try:
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            token=token,
        )
        return True
    except Exception as e:
        print(f"Upload failed for {local_path}: {e}")
        return False


if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(ROOT)

    TOKEN = os.environ.get("HF_TOKEN") or get_token()
    if not TOKEN:
        TOKEN = input("Enter your Hugging Face 'Write' Token (starts with hf_): ").strip()

    api = HfApi(token=TOKEN)
    try:
        user_info = api.whoami(token=TOKEN)
        USER_NAME = user_info["name"]
        print(f"Authenticated as: {USER_NAME}")
    except Exception as e:
        print(f"Authentication failed: {e}")
        print("Create a Write token (hf_...) at: https://huggingface.co/settings/tokens")
        print("Then run: hf auth login")
        sys.exit(1)

    REPO_ID = os.environ.get("HF_REPO_ID", f"{USER_NAME}/enhanced-schrodinger-bridge")
    print(f"Target repository: {REPO_ID}")
    create_repo(repo_id=REPO_ID, token=TOKEN, repo_type="model", exist_ok=True)

    ckpt_best = (
        "remote_downloads/checkpoints/best_cg_dsot_v4_best.pt"
        if os.path.exists("remote_downloads/checkpoints/best_cg_dsot_v4_best.pt")
        else "enhanced_label_sb/checkpoints/latest.pt"
    )

    files_to_upload = [
        (ckpt_best, "latest.pt"),
        (ckpt_best, "best_cg_dsot_v4_best.pt"),
        ("enhanced_label_sb/onnx/drift.onnx", "onnx/drift.onnx"),
        ("enhanced_label_sb/onnx/generator.onnx", "onnx/generator.onnx"),
        ("enhanced_label_sb/onnx/label_embeddings.json", "onnx/label_embeddings.json"),
        ("enhanced_label_sb/onnx/generator_segA_int8.onnx", "onnx/generator_segA_int8.onnx"),
        ("enhanced_label_sb/onnx/generator_segB_int8.onnx", "onnx/generator_segB_int8.onnx"),
        ("enhanced_label_sb/onnx/generator_segC_int8.onnx", "onnx/generator_segC_int8.onnx"),
        ("label_map.json", "label_map.json"),
        ("src/config.py", "config.py"),
    ]

    success_count = 0
    for local_path, repo_path in files_to_upload:
        if os.path.exists(local_path):
            if upload_to_hf(REPO_ID, local_path, repo_path, TOKEN):
                success_count += 1
        else:
            print(f"Skipping missing file: {local_path}")

    if success_count > 0:
        print(f"\nDone: {success_count}/{len(files_to_upload)} files uploaded.")
        print(f"View at: https://huggingface.co/{REPO_ID}")
    else:
        print("\nNo files were uploaded.")
        sys.exit(1)
