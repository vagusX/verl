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
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath


def resolve_rollout_checkpoint_dir(directory: str):
    """Resolve the storage backend on the dataloader actor before training starts."""
    import fsspec

    if not isinstance(directory, str) or not directory or directory != directory.strip() or "::" in directory:
        raise ValueError("rollout_checkpoint_dir requires a nonempty path or single filesystem URI")
    return fsspec.core.url_to_fs(directory)


def _location(directory: str, step: int):
    fs, root = resolve_rollout_checkpoint_dir(directory)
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


def _check_queue(folder: Path, step: int, files: Collection[str]) -> None:
    # TransferQueue can finish a metadata-only save when the backend does not support checkpointing.
    queue = folder / "transfer_queue"
    metadata = json.loads((queue / "metadata.json").read_bytes())
    user_metadata = metadata.get("user_metadata") if isinstance(metadata, dict) else None
    saved_step = user_metadata.get("global_steps") if isinstance(user_metadata, dict) else None
    if type(saved_step) is not int or saved_step != step:
        raise ValueError("TransferQueue checkpoint step mismatch")
    if metadata.get("storage_saved") is not True or not (queue / "controller_state.pkl").is_file():
        raise ValueError("Rollout checkpoint requires TransferQueue controller and storage state")

    # SimpleStorage workers write shards on different nodes. A stale directory listing
    # must not publish a generation whose manifest omits an indexed shard.
    index = queue / "simple_storage/storage_unit_info.json"
    if index.is_file():
        if index.relative_to(folder).as_posix() not in files:
            raise ValueError("Missing SimpleStorage index in rollout checkpoint")
        for unit in json.loads(index.read_bytes()):
            shard = f"su_{unit['position']}_{unit['storage_unit_id']}.pkl"
            if f"transfer_queue/simple_storage/{shard}" not in files:
                raise ValueError(f"Missing SimpleStorage shard in rollout checkpoint: {shard}")


def _queue_files(folder: Path) -> Iterator[Path]:
    # Unlike glob, iterdir propagates errors while enumerating storage shards.
    for path in folder.iterdir():
        if path.is_symlink():
            raise ValueError(f"Expected a self-contained TransferQueue snapshot, got a symlink: {path}")
        if path.is_dir():
            yield from _queue_files(path)
        elif path.is_file():
            yield path
        else:
            raise ValueError(f"Expected a regular TransferQueue checkpoint file: {path}")


def save_rollout_checkpoint(directory: str, step: int, local_folder: str) -> None:
    """Upload immutable files first so a failed retry cannot mix two versions of one step."""
    from fsspec.implementations.local import LocalFileSystem

    fs, root = _location(directory, step)
    folder = Path(local_folder)
    cursor, queue = folder / "data.pt", folder / "transfer_queue"
    if cursor.is_symlink() or not cursor.is_file() or queue.is_symlink() or not queue.is_dir():
        raise ValueError("Expected a self-contained rollout checkpoint")
    paths = {path.relative_to(folder).as_posix(): path for path in (cursor, *_queue_files(queue))}
    _check_queue(folder, step, paths)
    generation = uuid.uuid4().hex
    files = {}
    for name, path in paths.items():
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
    if not isinstance(manifest, dict):
        raise ValueError("Invalid rollout checkpoint manifest")
    expected_digest = manifest.pop("sha256", None)
    if _manifest_digest(manifest) != expected_digest:
        raise ValueError("Rollout checkpoint manifest checksum mismatch")
    generation = uuid.UUID(hex=str(manifest.get("generation"))).hex
    files = manifest.get("files")
    saved_step = manifest.get("step")
    if type(saved_step) is not int or saved_step != step or not isinstance(files, dict) or "data.pt" not in files:
        raise ValueError("Wrong step or missing cursor in rollout checkpoint")
    for name in files:
        path = PurePosixPath(name)
        if name != "data.pt" and (
            not name.startswith("transfer_queue/") or ".." in path.parts or path.as_posix() != name
        ):
            raise ValueError(f"Invalid rollout checkpoint path: {name}")

    # A new dataloader node may not have the model workers' step directory.
    parent = Path(local_folder).absolute()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as staging:
        for name, expected in files.items():
            dest = Path(staging, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            fs.get_file(posixpath.join(root, generation, name), str(dest))
            if _sha256(dest) != expected:
                raise ValueError(f"Checksum mismatch for rollout checkpoint file: {name}")
        _check_queue(Path(staging), step, files)
        yield staging
