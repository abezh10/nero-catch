"""Mirror the whole project (code + every checkpoint, video, third_party URDF, generated file) to Hugging Face.

    python scripts/sync/hf_sync.py [--repo abzhong/nero-catch] [--public] [--exclude PATTERN ...]
    python scripts/sync/hf_sync.py --move archive/moved_*.txt [--apply]
Token: $HF_TOKEN, else `huggingface-access-token=` in ROOT/.env, else the saved `hf auth login`. Secrets (.env), .git,
caches and the Python environments (.venv/, .venv-cad/) are never uploaded.
The Hugging Face README is the project README with a model-card header and a link back to GitHub.
upload_folder never deletes, so after a reorganisation `--move` applies the move lists (`old new` per line; a path
ending in / moves a whole folder) on the Hub instead of syncing: each old path is copied to its new one (LFS files
server-side, small files re-sent) unless the new one is already there, then deleted. It only prints the plan unless
--apply is given.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import CommitOperationCopy, CommitOperationDelete, HfApi, RepoFile

ROOT = Path(__file__).resolve().parents[2]
GITHUB = "https://github.com/abezh10/nero-catch"
IGNORE = [".env", ".env.*", "**/.env", ".git/*", ".git", "**/.git/*", "**/__pycache__/*", "*.pyc", ".cache/*", "README.md",
          ".gitignore", ".venv/*", ".venv-cad/*", ".venv-blenderproc/*"]
# The Hub applies the repo's .gitignore server-side and silently drops matching files. The GitHub .gitignore excludes
# checkpoints/videos/third_party on purpose, so the mirror gets its own that only keeps secrets out.
HF_GITIGNORE = b"# Hugging Face mirror: complete copy, only secrets and environments are excluded\n.env\n.env.*\n__pycache__/\n*.pyc\n.venv/\n.venv-cad/\n.venv-blenderproc/\n"


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env = ROOT / ".env"
    for line in (env.read_text().splitlines() if env.exists() else []):
        if line.startswith("huggingface-access-token="):
            return line.split("=", 1)[1].strip().strip("\"'")
    return None  # HfApi falls back to the token saved by `hf auth login`


def card(repo):
    head = f"""---
tags: [robotics, reinforcement-learning, mujoco, mjx, brax, ppo, sim-to-real]
---

> **Hugging Face mirror (complete copy).** Code and history live on GitHub: [{GITHUB.split('github.com/')[1]}]({GITHUB}).
> This repo additionally holds every training checkpoint, the AgileX URDF/meshes (`models/third_party/`), all videos and generated
> design scenes, so the whole project can be rebuilt elsewhere. See [`REPRODUCE.md`](REPRODUCE.md).
> Download: `hf download {repo} --local-dir nero-catch`

"""
    return (head + (ROOT / "README.md").read_text(encoding="utf-8")).encode()


def moved(path, moves):
    """Where `path` ends up after all moves, following chains (moved in one reorganisation and again in a later one)."""
    for _ in range(len(moves)):
        old = path if path in moves else next((o for o in moves if o.endswith("/") and path.startswith(o)), None)
        if old is None:
            break
        path = moves[old] + path[len(old):]
    return path


def move(api, repo, lists, apply):
    moves = {}
    for f in lists:
        for line in Path(f).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                old, new = line.split()[:2]
                moves[old] = new
    remote = {f.path: f for f in api.list_repo_tree(repo, recursive=True) if isinstance(f, RepoFile)}
    have, plan, sizes, targets = set(remote), [], [0, 0], set(moves.values())
    for path in sorted(remote, key=lambda p: (p not in targets, p)):  # newer copies (mid-chain paths) first
        new = moved(path, moves)
        if new == path:
            continue
        if (ROOT / path).exists():
            print(f"skip   {path}: still exists locally")
        elif new in have:
            print(f"delete {path} (already at {new})")
            plan.append((path, new, False))
        else:
            size, lfs = remote[path].size, remote[path].lfs is not None
            print(f"move   {path} -> {new} ({size} B{', LFS' if lfs else ''})")
            sizes[lfs] += size
            plan.append((path, new, True))
            have.add(new)
    copies = sum(c for _, _, c in plan)
    print(f"{copies} copies ({sizes[1] / 1e6:.1f} MB LFS copied server-side, {sizes[0] / 1e6:.1f} MB small files "
          f"re-sent), {len(plan)} deletes", flush=True)
    if not apply:
        print("dry run: nothing changed (add --apply to commit)")
        return
    for i in range(0, len(plan), 200):
        chunk = plan[i:i + 200]
        api.create_commit(repo_id=repo, operations=[CommitOperationCopy(p, n) for p, n, c in chunk if c] +
                          [CommitOperationDelete(p) for p, _, _ in chunk],
                          commit_message=f"Move {len(chunk)} files to the reorganised layout")
        print(f"committed {i + len(chunk)}/{len(plan)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="abzhong/nero-catch")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--message", default="Sync full project")
    ap.add_argument("--exclude", nargs="*", default=[], help="extra glob patterns to leave out (e.g. stray local files)")
    ap.add_argument("--move", nargs="+", default=None, metavar="MOVES_TXT",
                    help="apply these move lists on the Hub instead of syncing (skips old paths that exist locally)")
    ap.add_argument("--apply", action="store_true", help="with --move: commit the moves (default: only print them)")
    a = ap.parse_args()
    api = HfApi(token=token())
    if a.move:
        return move(api, a.repo, a.move, a.apply)
    url = api.create_repo(a.repo, private=not a.public, exist_ok=True)
    print("repo:", url, flush=True)
    api.upload_file(repo_id=a.repo, path_or_fileobj=HF_GITIGNORE, path_in_repo=".gitignore", commit_message="Mirror .gitignore")
    api.upload_folder(repo_id=a.repo, folder_path=str(ROOT), ignore_patterns=IGNORE + a.exclude, commit_message=a.message)
    api.upload_file(repo_id=a.repo, path_or_fileobj=card(a.repo), path_in_repo="README.md", commit_message="Model card")
    files = api.list_repo_files(a.repo)
    assert not any(f == ".env" or f.endswith("/.env") for f in files), ".env must never be uploaded"
    for pat in a.exclude:
        assert pat not in files, f"{pat} must not be uploaded"
    print(f"done: {len(files)} files in {a.repo}", flush=True)


if __name__ == "__main__":
    main()
