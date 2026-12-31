# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Persist a V1 dataloader cursor and its native TransferQueue snapshot as a unit."""

import hashlib
import json
import os
import posixpath
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath


def _location(directory: str, step: int):
    import fsspec

    if not isinstance(directory, str) or not directory.strip() or "::" in directory:
        raise ValueError("rollout_checkpoint_dir requires a nonempty path or single filesystem URI")
    fs, root = fsspec.core.url_to_fs(directory)
    return fs, posixpath.join(root, f"global_step_{step}", "rollout")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_digest(manifest: dict) -> str:
    # Per-file digests alone cannot detect a shard omitted from an otherwise valid manifest.
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _check_queue(folder: Path, step: int) -> None:
    # TransferQueue can finish a metadata-only save when the backend does not support checkpointing.
    queue = folder / "transfer_queue"
    metadata = json.loads((queue / "metadata.json").read_bytes())
    if metadata["user_metadata"]["global_steps"] != step:
        raise ValueError("TransferQueue checkpoint step mismatch")
    if not metadata["storage_saved"] or not (queue / "controller_state.pkl").is_file():
        raise ValueError("Rollout checkpoint requires TransferQueue controller and storage state")


def _queue_files(folder: Path) -> Iterator[Path]:
    # Unlike glob, iterdir propagates errors while enumerating storage shards.
    for path in folder.iterdir():
        if path.is_symlink():
            raise ValueError(f"Expected a self-contained TransferQueue snapshot, got a symlink: {path}")
        if path.is_dir():
            yield from _queue_files(path)
        else:
            yield path


def save_rollout_checkpoint(directory: str, step: int, local_folder: str) -> None:
    """Upload immutable files first so a failed retry cannot mix two versions of one step."""
    from fsspec.implementations.local import LocalFileSystem

    fs, root = _location(directory, step)
    folder = Path(local_folder)
    _check_queue(folder, step)
    generation = uuid.uuid4().hex
    files = {}
    for path in [folder / "data.pt", *_queue_files(folder / "transfer_queue")]:
        name = path.relative_to(folder).as_posix()
        remote = posixpath.join(root, generation, name)
        fs.makedirs(posixpath.dirname(remote), exist_ok=True)
        # Use the backend's file transfer API so large shards can use multipart uploads.
        files[name] = _sha256(path)
        fs.put_file(str(path), remote)

    # Publish one small object last. Mounted filesystems need an atomic rename instead of a truncate.
    manifest = {"step": step, "generation": generation, "files": files}
    manifest["sha256"] = _manifest_digest(manifest)
    payload = json.dumps(manifest).encode()
    marker = posixpath.join(root, "manifest.json")
    if isinstance(fs, LocalFileSystem):
        pending = Path(root, generation, "manifest.json")
        pending.write_bytes(payload)
        os.replace(pending, marker)
    else:
        fs.pipe_file(marker, payload)


@contextmanager
def rollout_checkpoint_folder(directory: str | None, step: int, local_folder: str):
    """Stage and verify both parts before restoring either. TQ nodes must share this directory."""
    if directory is None:
        yield local_folder
        return

    fs, root = _location(directory, step)
    manifest = json.loads(fs.cat_file(posixpath.join(root, "manifest.json")))
    expected_digest = manifest.pop("sha256", None)
    if _manifest_digest(manifest) != expected_digest:
        raise ValueError("Rollout checkpoint manifest checksum mismatch")
    generation = uuid.UUID(hex=manifest["generation"]).hex
    files = manifest["files"]
    if manifest["step"] != step or "data.pt" not in files:
        raise ValueError("Wrong step or missing cursor in rollout checkpoint")

    with tempfile.TemporaryDirectory(dir=os.path.abspath(local_folder)) as staging:
        for name, expected in files.items():
            path = PurePosixPath(name)
            if name != "data.pt" and (
                not name.startswith("transfer_queue/") or ".." in path.parts or path.as_posix() != name
            ):
                raise ValueError(f"Invalid rollout checkpoint path: {name}")
            dest = Path(staging, path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            fs.get_file(posixpath.join(root, generation, name), str(dest))
            if _sha256(dest) != expected:
                raise ValueError(f"Checksum mismatch for rollout checkpoint file: {name}")
        _check_queue(Path(staging), step)
        yield staging
