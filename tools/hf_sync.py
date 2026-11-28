"""Mirror the whole project (code + every checkpoint, video, third_party URDF, generated file) to Hugging Face.

    python tools/hf_sync.py [--repo abzhong/nero-catch] [--public] [--exclude PATTERN ...] [--remove_moved moves.txt]
Token: $HF_TOKEN, else `huggingface-access-token=` in ROOT/.env. Secrets (.env), .git and caches are never uploaded.
The Hugging Face README is the project README with a model-card header and a link back to GitHub.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import CommitOperationDelete, HfApi

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/abezh10/nero-catch"
IGNORE = [".env", ".env.*", "**/.env", ".git/*", ".git", "**/.git/*", "**/__pycache__/*", "*.pyc", ".cache/*", "README.md",
          ".gitignore"]
# The Hub applies the repo's .gitignore server-side and silently drops matching files. The GitHub .gitignore excludes
# checkpoints/videos/third_party on purpose, so the mirror gets its own that only keeps secrets out.
HF_GITIGNORE = b"# Hugging Face mirror: complete copy, only secrets are excluded\n.env\n.env.*\n__pycache__/\n*.pyc\n"


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("huggingface-access-token="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("no HF token: set HF_TOKEN or add huggingface-access-token=... to .env")


def card(repo):
    head = f"""---
tags: [robotics, reinforcement-learning, mujoco, mjx, brax, ppo, sim-to-real]
---

> **Hugging Face mirror (complete copy).** Code and history live on GitHub: [{GITHUB.split('github.com/')[1]}]({GITHUB}).
> This repo additionally holds every training checkpoint, the AgileX URDF/meshes (`third_party/`), all videos and generated
> design scenes, so the whole project can be rebuilt elsewhere. See [`REPRODUCE.md`](REPRODUCE.md).
> Download: `hf download {repo} --local-dir nero-catch`

"""
    return (head + (ROOT / "README.md").read_text(encoding="utf-8")).encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="abzhong/nero-catch")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--message", default="Sync full project")
    ap.add_argument("--exclude", nargs="*", default=[], help="extra glob patterns to leave out (e.g. stray local files)")
    ap.add_argument("--remove_moved", default=None,
                    help="text file of old paths (first column) of files moved locally: their stale mirror copies are deleted, "
                         "but only if the path no longer exists locally")
    a = ap.parse_args()
    api = HfApi(token=token())
    url = api.create_repo(a.repo, private=not a.public, exist_ok=True)
    print("repo:", url, flush=True)
    api.upload_file(repo_id=a.repo, path_or_fileobj=HF_GITIGNORE, path_in_repo=".gitignore", commit_message="Mirror .gitignore")
    api.upload_folder(repo_id=a.repo, folder_path=str(ROOT), ignore_patterns=IGNORE + a.exclude, commit_message=a.message)
    api.upload_file(repo_id=a.repo, path_or_fileobj=card(a.repo), path_in_repo="README.md", commit_message="Model card")
    if a.remove_moved:
        old = [l.split()[0] for l in Path(a.remove_moved).read_text().splitlines() if l.strip() and not l.startswith("#")]
        remote = set(api.list_repo_files(a.repo))
        stale = [p for p in old if p in remote and not (ROOT / p).exists()]
        if stale:
            api.create_commit(repo_id=a.repo, operations=[CommitOperationDelete(path_in_repo=p) for p in stale],
                              commit_message=f"Remove {len(stale)} stale copies of moved files")
        print(f"removed {len(stale)} stale copies of moved files", flush=True)
    files = api.list_repo_files(a.repo)
    assert not any(f == ".env" or f.endswith("/.env") for f in files), ".env must never be uploaded"
    for pat in a.exclude:
        assert pat not in files, f"{pat} must not be uploaded"
    print(f"done: {len(files)} files in {a.repo}", flush=True)


if __name__ == "__main__":
    main()
