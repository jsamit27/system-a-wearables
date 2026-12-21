import os
import tempfile

import torch
from google.cloud import storage

from models.system_a_cnn import build_system_a_model


def download_gcs_uri(uri: str, dest_path: str) -> None:
    if not uri.startswith("gs://") or "/" not in uri[5:]:
        raise ValueError(f"MODEL_URI must be gs://<bucket>/<blob>, got: {uri!r}")
    bucket_name, blob_name = uri[5:].split("/", 1)
    client = storage.Client()
    client.bucket(bucket_name).blob(blob_name).download_to_filename(dest_path)


def main() -> None:
    gcs_uri = os.environ["MODEL_URI"]

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        download_gcs_uri(gcs_uri, tmp.name)
        ckpt = torch.load(tmp.name, map_location="cpu")

    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
        else:
            state = ckpt
    else:
        raise ValueError(f"Expected state_dict or checkpoint dict, got {type(ckpt).__name__}")

    model = build_system_a_model(in_channels=4)
    model.load_state_dict(state)  # strict=True by default
    model.eval()
    print("GCS load OK | params:", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()