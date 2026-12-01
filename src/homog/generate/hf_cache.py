"""Free local disk after a model's jobs finish (D-039): Colab's disk holds few 7-8B checkpoints.

Deletes the cached revision through huggingface_hub's own cache API, so blobs shared with
other cached revisions of the same repo stay, and the repo folder goes once no revision is
left. Never touches dataset repos.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("homog.generate")


def purge_model_revision(model_id: str, sha: str, cache_dir: Path | None = None) -> int:
    """Delete one model revision from the HF hub cache. Returns the bytes freed (0 if absent)."""
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.errors import CacheNotFound

    try:
        info = scan_cache_dir(cache_dir)
    except CacheNotFound:
        return 0
    hashes = [
        rev.commit_hash
        for repo in info.repos
        if repo.repo_type == "model" and repo.repo_id == model_id
        for rev in repo.revisions
        if rev.commit_hash == sha
    ]
    if not hashes:
        return 0
    strategy = info.delete_revisions(*hashes)
    freed = strategy.expected_freed_size
    strategy.execute()
    log.info("freed %.1f GB of HF cache for %s@%s", freed / 1e9, model_id, sha[:12])
    return freed
