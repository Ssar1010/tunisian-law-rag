import re
import sys

from huggingface_hub import HfApi, snapshot_download

name = sys.argv[1]                 # usage: python src\fetch_model.py BAAI/bge-m3 [--go]
go = "--go" in sys.argv

# Every file of the repo with its size (folders have no size and are skipped).
items = [(i.path, i.size) for i in HfApi().list_repo_tree(name, recursive=True)
         if getattr(i, "size", None)]
paths = {p for p, _ in items}

# Files we never need: documentation, images and non-PyTorch weight formats.
SKIP_SUFFIXES = (".onnx", ".msgpack", ".h5", ".ot", ".md", ".png", ".jpg", ".gitattributes")


def wanted(path):
    top_level = "/" not in path
    st_folder = re.match(r"\d_", path) is not None     # e.g. 1_Pooling/config.json (pooling settings)
    if not (top_level or st_folder):
        return False                                    # onnx/, openvino/ and other copies of the weights
    if path.endswith(SKIP_SUFFIXES):
        return False
    if path == "pytorch_model.bin" and "model.safetensors" in paths:
        return False                                    # same weights twice: keep only safetensors
    return True


plan = sorted((p, s) for p, s in items if wanted(p))
total = sum(s for _, s in plan)
print(f"\n{name}: would download {len(plan)} of {len(items)} files, {total / 1e9:.2f} GB")
for p, s in plan:
    print(f"   {s / 1e6:9.1f} MB  {p}")

if go:
    folder = snapshot_download(name, allow_patterns=[p for p, _ in plan])
    print("\nDownloaded to:", folder)
else:
    print("\nDry run only. Add --go to download.")