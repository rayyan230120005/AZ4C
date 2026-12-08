"""Keep the regular pytest suite deterministic even when a developer has a .env key."""
import os


os.environ["AZ4C_DISABLE_LLM"] = "1"
