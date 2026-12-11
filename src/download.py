"""Stage 1: fetch SoccerTrack v2 files from Hugging Face (revision pinned in config.yaml).

The dataset is gated: accept its terms on huggingface.co and log in once with `hf auth login`.
Files already in data/raw/ are skipped, and interrupted downloads resume.

Examples:
    python -m src.download --match 128057             # demo match: gsr, bas, ball, videos
    python -m src.download --split train validation  # gsr, bas, ball for those matches
    python -m src.download --split all --dry-run     # list what would download, with sizes
    python -m src.download --match 117092 --kinds gsr
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from src.config import ROOT, load_config

KINDS = ("gsr", "bas", "ball", "videos")


def repo_patterns(kind: str, match: int) -> list[str]:
    """Repo-relative file paths for one kind and match (one per half, or one per match for bas)."""
    cfg = load_config()
    raw = Path(cfg["paths"]["raw"]).as_posix().rstrip("/") + "/"
    template: str = cfg["paths"][kind]
    if not template.startswith(raw):
        raise ValueError(f"paths.{kind} must live under paths.raw: {template}")
    template = template[len(raw):]
    if "{half_name}" not in template:
        return [template.format(match=match)]
    return [template.format(match=match, half_name=h) for h in cfg["halves"].values()]


def resolve_matches(matches: list[int] | None, splits: list[str] | None) -> list[int]:
    """Combine explicit match ids and split names ('train', 'validation', 'test', 'all')."""
    cfg_matches = load_config()["matches"]
    out: list[int] = list(matches or [])
    for s in splits or []:
        names = ("train", "validation", "test") if s == "all" else (s,)
        for n in names:
            out.extend(cfg_matches[n])
    return sorted(set(out))


def kinds_for(match: int, override: list[str] | None) -> list[str]:
    """Kinds to fetch for a match: the override, else demo_kinds for the demo match, else default_kinds."""
    if override:
        return override
    cfg = load_config()
    key = "demo_kinds" if match == cfg["matches"]["demo"] else "default_kinds"
    return cfg["download"][key]


def download(matches: list[int], kinds_override: list[str] | None, dry_run: bool) -> None:
    """Download (or list, with dry_run) the requested files into paths.raw."""
    cfg = load_config()
    patterns: list[str] = []
    for m in matches:
        for k in kinds_for(m, kinds_override):
            patterns.extend(repo_patterns(k, m))
    if not patterns:
        sys.exit("nothing to download: pass --match and/or --split")

    local_dir = ROOT / cfg["paths"]["raw"]
    print(f"{cfg['dataset']['repo_id']}@{cfg['dataset']['revision']} -> {local_dir}")
    print(f"{len(patterns)} files requested for matches {matches}")

    try:
        result = snapshot_download(
            cfg["dataset"]["repo_id"],
            repo_type="dataset",
            revision=cfg["dataset"]["revision"],
            local_dir=local_dir,
            allow_patterns=patterns,
            max_workers=cfg["download"]["max_workers"],
            dry_run=dry_run,
        )
    except GatedRepoError:
        sys.exit("access denied: accept the dataset terms on huggingface.co, then run `hf auth login`")
    except RepositoryNotFoundError:
        sys.exit("repo not found or not authorised: run `hf auth login`")

    if dry_run:
        files = sorted(result, key=lambda f: f.filename)
        todo = [f for f in files if f.will_download]
        for f in files:
            size = (f.file_size or 0) / 1e9
            state = "download" if f.will_download else "present "
            print(f"  {state} {size:7.3f} GB  {f.filename}")
        missing = set(patterns) - {f.filename for f in files}
        for p in sorted(missing):
            print(f"  MISSING in repo: {p}")
        total = sum(f.file_size or 0 for f in todo) / 1e9
        print(f"{len(todo)} of {len(files)} files to download, {total:.2f} GB")
    else:
        print(f"done: files are under {local_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match", type=int, nargs="+", help="match ids, e.g. 128057")
    ap.add_argument("--split", nargs="+", choices=("train", "validation", "test", "all"))
    ap.add_argument("--kinds", nargs="+", choices=KINDS, help="override the kinds from config.yaml")
    ap.add_argument("--dry-run", action="store_true", help="list files and sizes, download nothing")
    args = ap.parse_args()
    download(resolve_matches(args.match, args.split), args.kinds, args.dry_run)


if __name__ == "__main__":
    main()
