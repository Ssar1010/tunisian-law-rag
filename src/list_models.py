import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

# One table for all providers: switching provider later means changing one word.
PROVIDERS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY"},
    "cerebras": {"base_url": "https://api.cerebras.ai/v1", "key_env": "CEREBRAS_API_KEY"},
}

name = sys.argv[1] if len(sys.argv) > 1 else "gemini"      # usage: python src\list_models.py gemini
cfg = PROVIDERS[name]

load_dotenv()                                              # reads the .env file
key = os.getenv(cfg["key_env"], "").strip()
if not key or "paste_your_key" in key:
    sys.exit(f"No key found. Write {cfg['key_env']}=... in the .env file and save it (Ctrl+S).")
print(f"{name}: key found ({len(key)} characters; it is never printed)")

client = OpenAI(api_key=key, base_url=cfg["base_url"])
try:
    ids = sorted(m.id for m in client.models.list())
except Exception as error:                                  # print the kind of error, not the whole object
    sys.exit(f"Could not list the models: {type(error).__name__}: {str(error)[:300]}")

shown = [i for i in ids if "gemini" in i.lower()] if name == "gemini" else ids
print(f"{len(ids)} models in total. Shown ({len(shown)}):")
for model_id in shown:
    print("  ", model_id)