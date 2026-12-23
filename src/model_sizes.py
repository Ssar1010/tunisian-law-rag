from huggingface_hub import HfApi

api = HfApi()
for name in ("BAAI/bge-m3", "intfloat/multilingual-e5-large"):
    files = []
    for item in api.list_repo_tree(name, recursive=True):
        size = getattr(item, "size", None)        # folders have no size
        if size:
            files.append((size, item.path))
    files.sort(reverse=True)
    total = sum(s for s, _ in files)
    print(f"\n{name}: {len(files)} files, total {total / 1e9:.2f} GB (all formats together)")
    for size, path in files[:8]:                  # the 8 largest files
        print(f"   {size / 1e6:9.1f} MB  {path}")