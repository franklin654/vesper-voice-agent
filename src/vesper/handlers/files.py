"""Desktop-neutral file handlers, folder resolver, partial-copy cleanup, and `undo.last`.

Layer:
    Handlers / Files. Registers file search, open, reveal, copy, move, rename,
    trash, batch trash (`files.trash_many`), folder resolution, internal undo
    helpers (`files.trash_path`, `files.move_path`, `files.restore_trash`),
    and the session-level `undo.last` handler.

Boundaries:
    - All agent-visible file handlers accept opaque entity IDs (`file:*`,
      `dir:*`) from `EntityStore`, never raw filesystem paths.
    - Every path resolved from an entity ID is re-validated via
      `resolve_allowed()` at the moment of use (guards against symlink swaps).
    - Model-facing `args_model` classes and `Handler.description` strings are
      guarded by `tests/test_tool_descriptions_snapshot.py`.
    - Never invoke handlers directly; execute through `Dispatcher.call()`.

Feature flags:
    - Gated by `features.files` (replaces `files.search_placeholder`).

Concurrency:
    - Async handlers on the daemon's `asyncio` event loop; blocking copies run
      in `asyncio.to_thread(_perform_copy_sync, ...)`.
    - `cleanup_partial_files()` runs synchronously once at daemon start-up.

Invariants:
    - Refuses to open executables or launchers (`EXECUTABLE_EXTS` or `+x` bit).
    - Directory copies enforce `MAX_COPY_FILES = 5000` and `MAX_COPY_BYTES = 2 GiB`,
      write to `.vesper-partial-*` first, and atomically rename on completion.
    - `files.trash_many` caps batch size at `MAX_TRASH_MANY = 20` and is
      `risk="destructive"` (always confirms).
    - Copy, move, rename, and single trash are `risk="reversible"`, return an
      `Inverse`, and immediately update `EntityStore` (`upsert_path` /
      `remove_path`) so follow-up turns are never stale (ADR 0003).
    - Internal path-based undo helpers (`files.trash_path`, `files.move_path`,
      `files.restore_trash`) set `agent_visible=False`.

Failure modes:
    - Missing files or `PathDenied` violations return `Result.error_(...)`.
    - Partial copy files are cleaned up on exception and on next start-up.

Side effects:
    - Filesystem copies, renames, moves, XDG Trash writes/restores, detached
      `xdg-open` launches, and `EntityStore` / `WorkingSet` updates.

References:
    - Design v2.0.6 (Files & Safety), Phase 2 Guide v2.0.6 (§7), ADR 0003.
"""

import asyncio
import contextlib
import errno
import os
import shutil
import stat
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..backends.base import Backends
from ..config import Config
from ..files.safety import PathDenied, is_denied_name, resolve_allowed
from ..files.trash import default_trash_dir, restore_from_trash, trash_file
from ..files.workingset import WorkingSet
from ..index.base import Entity, stable_path_id
from ..index.store import EntityStore
from .ctx import HandlerContext
from .dispatcher import Dispatcher
from .proc import Runner, launch_detached, run_cmd
from .registry import Handler, Registry
from .result import Inverse, Result
from .undo import UndoLog

PARTIAL_PREFIX = ".vesper-partial-"
MAX_COPY_FILES = 5000
MAX_COPY_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
MAX_TRASH_MANY = 20

EXECUTABLE_EXTS = frozenset(
    {
        ".desktop",
        ".sh",
        ".bash",
        ".zsh",
        ".csh",
        ".ksh",
        ".run",
        ".appimage",
        ".jar",
        ".bat",
        ".cmd",
        ".exe",
        ".msi",
        ".py",
        ".pl",
        ".rb",
    }
)


def cleanup_partial_files(roots: Sequence[str | os.PathLike[str]]) -> int:
    """Remove leftover `.vesper-partial-*` temp files/dirs under `roots` on startup."""
    removed = 0
    for root in roots:
        root_path = Path(root).expanduser()
        if not root_path.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
            dp = Path(dirpath)
            for dname in list(dirnames):
                if dname.startswith(PARTIAL_PREFIX):
                    dirnames.remove(dname)
                    target = dp / dname
                    if not target.is_symlink():
                        shutil.rmtree(target, ignore_errors=True)
                        removed += 1
            for fname in filenames:
                if fname.startswith(PARTIAL_PREFIX):
                    target = dp / fname
                    if not target.is_symlink():
                        with contextlib.suppress(OSError):
                            target.unlink()
                            removed += 1
    return removed


_SAFE_DATA_EXTS = frozenset(
    {
        ".txt",
        ".md",
        ".rst",
        ".pdf",
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".xml",
        ".rtf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".odt",
        ".ods",
        ".odp",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".svg",
        ".mp3",
        ".flac",
        ".ogg",
        ".wav",
        ".m4a",
        ".opus",
        ".mp4",
        ".mkv",
        ".webm",
        ".avi",
        ".mov",
    }
)


def _is_executable_or_launcher(path: Path) -> bool:
    ext = path.suffix.lower()
    if ext in EXECUTABLE_EXTS:
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not (
        stat.S_ISREG(st.st_mode)
        and (st.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
    ):
        return False
    # Always block ELF binaries and shebang scripts regardless of extension.
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
    except OSError:
        return True
    if head.startswith((b"\x7fELF", b"#!")):
        return True
    # Allow plain documents/media that inherited +x bits from NTFS/exFAT/backup drives.
    return ext not in _SAFE_DATA_EXTS


def _validate_new_name(new_name: str, deny_names: Sequence[str]) -> str | None:
    cleaned = new_name.strip()
    if not cleaned:
        return "New name cannot be empty."
    if "/" in cleaned or "\0" in cleaned:
        return "New name cannot contain slashes or null bytes."
    if cleaned in (".", ".."):
        return "New name cannot be '.' or '..'."
    if len(cleaned.encode("utf-8")) > 255:
        return "New name is too long (maximum 255 bytes)."
    if is_denied_name(cleaned, deny_names):
        return "New name matches a protected file name."
    return None


def _unique_copy_target(dest_dir: Path, src: Path) -> Path:
    candidate = dest_dir / src.name
    if not candidate.exists() and not candidate.is_symlink():
        return candidate
    stem = src.stem if src.is_file() else src.name
    suffix = src.suffix if src.is_file() else ""
    n = 1
    while True:
        label = "(copy)" if n == 1 else f"(copy {n})"
        candidate = dest_dir / f"{stem} {label}{suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        n += 1


def _copy_file_nofollow(src: Path, partial: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    in_fd = os.open(src, flags)
    try:
        with os.fdopen(in_fd, "rb") as fin, partial.open("wb") as fout:
            shutil.copyfileobj(fin, fout, length=256 * 1024)
    except BaseException:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        raise


def _copy_dir_safe(
    src: Path,
    partial: Path,
    *,
    roots: Sequence[str],
    deny_paths: Sequence[str],
    deny_names: Sequence[str],
) -> None:
    file_count = 0
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        dp = Path(dirpath)
        for name in list(dirnames) + list(filenames):
            entry = dp / name
            # Validate every child (catches escaping symlinks & denied names)
            resolve_allowed(entry, roots, deny_paths, deny_names)
            if entry.is_file() and not entry.is_symlink():
                file_count += 1
                total_bytes += entry.stat().st_size
                if file_count > MAX_COPY_FILES:
                    raise ValueError(
                        f"Folder has more than {MAX_COPY_FILES} files; copy refused."
                    )
                if total_bytes > MAX_COPY_BYTES:
                    raise ValueError(
                        "Folder exceeds the 2 GB copy limit; copy refused."
                    )

    partial.mkdir(parents=True, exist_ok=False)
    try:
        for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
            rel = Path(dirpath).relative_to(src)
            out_dir = partial / rel
            out_dir.mkdir(parents=True, exist_ok=True)
            for fname in filenames:
                in_file = Path(dirpath) / fname
                _copy_file_nofollow(in_file, out_dir / fname)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def _perform_copy_sync(
    src_raw: Path,
    dest_dir_raw: Path,
    *,
    roots: Sequence[str],
    deny_paths: Sequence[str],
    deny_names: Sequence[str],
) -> Path:
    src = resolve_allowed(src_raw, roots, deny_paths, deny_names)
    dest_dir = resolve_allowed(dest_dir_raw, roots, deny_paths, deny_names)
    if not src.exists():
        raise FileNotFoundError("That file is gone")
    if not dest_dir.is_dir():
        raise NotADirectoryError("Destination is not a folder")

    final_dest = _unique_copy_target(dest_dir, src)
    partial = dest_dir / f"{PARTIAL_PREFIX}{uuid.uuid4().hex[:10]}-{final_dest.name}"
    try:
        if src.is_dir():
            _copy_dir_safe(
                src,
                partial,
                roots=roots,
                deny_paths=deny_paths,
                deny_names=deny_names,
            )
        else:
            _copy_file_nofollow(src, partial)
        os.rename(partial, final_dest)
    except BaseException:
        if partial.is_dir():
            shutil.rmtree(partial, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                partial.unlink(missing_ok=True)
        raise
    return final_dest


class _SearchArgs(BaseModel):
    query: str = Field(..., description="File or folder name to search for.")
    kind: str | None = Field(
        default=None, description="Optional kind filter: file, folder, or all."
    )


class _FileIdArgs(BaseModel):
    file_id: str = Field(..., description="File entity ID from files.search.")


class _CopyMoveArgs(BaseModel):
    file_id: str = Field(..., description="Source file or folder entity ID.")
    folder_id: str = Field(..., description="Destination folder entity ID.")


class _RenameArgs(BaseModel):
    file_id: str = Field(..., description="File or folder entity ID to rename.")
    new_name: str = Field(..., description="New filename (no slashes).")


class _TrashManyArgs(BaseModel):
    file_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_TRASH_MANY,
        description="Up to 20 file entity IDs to move to Trash.",
    )


class _FolderResolveArgs(BaseModel):
    name: str = Field(..., description="Spoken folder name or path segments.")


class _TrashPathArgs(BaseModel):
    path: str


class _MovePathArgs(BaseModel):
    src: str
    dst: str


class _RestoreTrashArgs(BaseModel):
    trash_name: str


def register_file_handlers(
    registry: Registry,
    store: EntityStore,
    working_set: WorkingSet,
    cfg: Config,
    backends: Backends,
    *,
    trash_dir: Path | None = None,
    runner: Runner = run_cmd,
) -> None:
    """Register all Step 7 file handlers on `registry`."""
    roots = cfg.files.allowed_roots
    deny_paths = cfg.files.deny_paths
    deny_names = cfg.files.deny_names
    tdir = trash_dir if trash_dir is not None else default_trash_dir()

    async def _resolve_entity_path(entity_id: str) -> tuple[Entity, Path]:
        ent = await store.get(entity_id)
        if ent is None or not ent.path:
            # Also check root dirs by stable_path_id in case folder_id is an allowed_root itself
            for r in roots:
                rp = Path(os.path.realpath(Path(r).expanduser()))
                if stable_path_id("dir", rp) == entity_id:
                    ent = Entity(
                        id=entity_id,
                        kind="dir",
                        name=rp.name or str(rp),
                        path=str(rp),
                        aliases=(),
                    )
                    break
        if ent is None or not ent.path:
            raise FileNotFoundError("That file is gone")
        p = Path(ent.path)
        if not p.exists() and not p.is_symlink():
            raise FileNotFoundError("That file is gone")
        # Always validate at the moment of use (catches symlink swaps & outside paths)
        real = resolve_allowed(p, roots, deny_paths, deny_names)
        if not real.exists():
            raise FileNotFoundError("That file is gone")
        return ent, real

    async def files_search(
        _ctx: HandlerContext, query: str, kind: str | None = None
    ) -> Result:
        search_kind = "folder" if kind in ("dir", "folder") else "file"
        scored = await store.search(search_kind, query, limit=10)
        results: list[dict[str, Any]] = []
        entities: list[Entity] = []
        for idx, item in enumerate(scored[:10], 1):
            ent = item.entity
            if not ent.path:
                continue
            try:
                resolve_allowed(ent.path, roots, deny_paths, deny_names)
            except PathDenied:
                continue
            entities.append(ent)
            results.append(
                {
                    "n": idx,
                    "id": ent.id,
                    "name": ent.name,
                    "kind": ent.kind,
                    "score": round(item.score, 1),
                }
            )
        working_set.set_candidates(entities)
        if not results:
            return Result(
                ok=True,
                data={"results": []},
                summary=f"No files found matching {query!r}.",
            )
        listing = ", ".join(f"{r['n']}. {r['name']}" for r in results[:5])
        more = f" (+{len(results) - 5} more)" if len(results) > 5 else ""
        return Result(
            ok=True,
            data={"results": results},
            summary=f"Found {len(results)}: {listing}{more}.",
        )

    async def files_open(_ctx: HandlerContext, file_id: str) -> Result:
        try:
            ent, real = await _resolve_entity_path(file_id)
        except FileNotFoundError:
            return Result.error_("That file is gone")
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        if _is_executable_or_launcher(real):
            return Result.error_("Refused to open an executable or launcher file.")
        await launch_detached(["xdg-open", str(real)], runner=runner)
        working_set.touch_file(ent)
        await store.recents.record_use(ent)
        return Result(ok=True, data={"file_id": ent.id}, summary=f"Opened {real.name}.")

    async def files_reveal(_ctx: HandlerContext, file_id: str) -> Result:
        try:
            ent, real = await _resolve_entity_path(file_id)
        except FileNotFoundError:
            return Result.error_("That file is gone")
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        parent = resolve_allowed(real.parent, roots, deny_paths, deny_names)
        await launch_detached(["xdg-open", str(parent)], runner=runner)
        working_set.touch_file(ent)
        return Result(
            ok=True,
            data={"file_id": ent.id},
            summary=f"Opened folder containing {real.name}.",
        )

    async def _describe_copy(args: dict[str, Any]) -> str:
        src = await store.get(args.get("file_id", ""))
        dst = await store.get(args.get("folder_id", ""))
        sname = src.name if src else args.get("file_id", "file")
        dname = dst.name if dst else args.get("folder_id", "folder")
        return f"Copy {sname} to {dname}?"

    async def files_copy(_ctx: HandlerContext, file_id: str, folder_id: str) -> Result:
        try:
            src_ent, src_real = await _resolve_entity_path(file_id)
            dst_ent, dst_real = await _resolve_entity_path(folder_id)
        except FileNotFoundError:
            return Result.error_("That file is gone")
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        try:
            final_dest = await asyncio.to_thread(
                _perform_copy_sync,
                src_real,
                dst_real,
                roots=roots,
                deny_paths=deny_paths,
                deny_names=deny_names,
            )
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        except FileNotFoundError:
            return Result.error_("That file is gone")
        except (ValueError, NotADirectoryError, OSError) as exc:
            return Result.error_(str(exc))

        await store.files.upsert_path(final_dest)
        working_set.touch_file(src_ent)
        working_set.touch_folder(dst_ent)
        await store.recents.record_use(src_ent)
        return Result(
            ok=True,
            data={
                "file_id": src_ent.id,
                "folder_id": dst_ent.id,
                "name": final_dest.name,
            },
            summary=f"Copied {src_real.name} to {dst_real.name} as {final_dest.name}.",
            inverse=Inverse("files.trash_path", {"path": str(final_dest)}),
        )

    async def _describe_move(args: dict[str, Any]) -> str:
        src = await store.get(args.get("file_id", ""))
        dst = await store.get(args.get("folder_id", ""))
        sname = src.name if src else args.get("file_id", "file")
        dname = dst.name if dst else args.get("folder_id", "folder")
        return f"Move {sname} to {dname}?"

    async def files_move(_ctx: HandlerContext, file_id: str, folder_id: str) -> Result:
        try:
            _src_ent, src_real = await _resolve_entity_path(file_id)
            dst_ent, dst_real = await _resolve_entity_path(folder_id)
        except FileNotFoundError:
            return Result.error_("That file is gone")
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        if not dst_real.is_dir():
            return Result.error_("Destination is not a folder.")
        dest = dst_real / src_real.name
        if dest.exists() or dest.is_symlink():
            return Result.error_(
                f"A file named {src_real.name!r} already exists in {dst_real.name}."
            )
        try:
            resolve_allowed(dest, roots, deny_paths, deny_names)
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        if src_real.stat().st_dev != dst_real.stat().st_dev:
            return Result.error_("Cross-filesystem moves are not supported.")
        try:
            await asyncio.to_thread(os.rename, src_real, dest)
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                return Result.error_("Cross-filesystem moves are not supported.")
            return Result.error_(f"Could not move file: {exc.strerror or exc}.")

        await store.files.remove_path(src_real)
        await store.files.upsert_path(dest)
        working_set.touch_folder(dst_ent)
        return Result(
            ok=True,
            data={"name": dest.name, "folder_id": dst_ent.id},
            summary=f"Moved {src_real.name} to {dst_real.name}.",
            inverse=Inverse(
                "files.move_path", {"src": str(dest), "dst": str(src_real)}
            ),
        )

    async def _describe_rename(args: dict[str, Any]) -> str:
        src = await store.get(args.get("file_id", ""))
        sname = src.name if src else args.get("file_id", "file")
        return f"Rename {sname} to {args.get('new_name', '')}?"

    async def files_rename(_ctx: HandlerContext, file_id: str, new_name: str) -> Result:
        err = _validate_new_name(new_name, deny_names)
        if err is not None:
            return Result.error_(err)
        try:
            _src_ent, src_real = await _resolve_entity_path(file_id)
        except FileNotFoundError:
            return Result.error_("That file is gone")
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")

        target_name = new_name.strip()
        if src_real.is_file() and src_real.suffix and "." not in target_name:
            target_name = f"{target_name}{src_real.suffix}"
        err2 = _validate_new_name(target_name, deny_names)
        if err2 is not None:
            return Result.error_(err2)

        dest = src_real.parent / target_name
        if dest.exists() or dest.is_symlink():
            return Result.error_(f"A file named {target_name!r} already exists.")
        try:
            resolve_allowed(dest, roots, deny_paths, deny_names)
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")

        await asyncio.to_thread(os.rename, src_real, dest)
        await store.files.remove_path(src_real)
        await store.files.upsert_path(dest)
        return Result(
            ok=True,
            data={"old_name": src_real.name, "new_name": dest.name},
            summary=f"Renamed {src_real.name} to {dest.name}.",
            inverse=Inverse(
                "files.move_path", {"src": str(dest), "dst": str(src_real)}
            ),
        )

    async def _describe_trash(args: dict[str, Any]) -> str:
        src = await store.get(args.get("file_id", ""))
        sname = src.name if src else args.get("file_id", "file")
        return f"Move {sname} to Trash?"

    async def files_trash(_ctx: HandlerContext, file_id: str) -> Result:
        try:
            _ent, real = await _resolve_entity_path(file_id)
        except FileNotFoundError:
            return Result.error_("That file is gone")
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        try:
            tname = await asyncio.to_thread(trash_file, real, tdir)
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                rc, _out, err_s = await runner("gio", "trash", str(real), timeout=10.0)
                if rc != 0:
                    return Result.error_(
                        f"Could not trash file: {err_s.strip() or rc}."
                    )
                await store.files.remove_path(real)
                return Result(
                    ok=True,
                    data={"name": real.name},
                    summary=f"Moved {real.name} to Trash (cannot be undone across filesystems).",
                )
            return Result.error_(f"Could not trash file: {exc.strerror or exc}.")

        await store.files.remove_path(real)
        return Result(
            ok=True,
            data={"name": real.name, "trash_name": tname},
            summary=f"Moved {real.name} to Trash.",
            inverse=Inverse("files.restore_trash", {"trash_name": tname}),
        )

    async def _describe_trash_many(args: dict[str, Any]) -> str:
        fids = args.get("file_ids") or []
        names: list[str] = []
        for fid in fids[:3]:
            ent = await store.get(fid)
            names.append(ent.name if ent else fid)
        extra = f" and {len(fids) - 3} more" if len(fids) > 3 else ""
        return f"Move {len(fids)} files to Trash ({', '.join(names)}{extra})?"

    async def files_trash_many(_ctx: HandlerContext, file_ids: list[str]) -> Result:
        trashed: list[str] = []
        for fid in file_ids:
            try:
                _ent, real = await _resolve_entity_path(fid)
            except FileNotFoundError:
                return Result.error_("That file is gone")
            except PathDenied as exc:
                return Result.error_(f"Refused: {exc}.")
            try:
                await asyncio.to_thread(trash_file, real, tdir)
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    rc, _out, _err = await runner(
                        "gio", "trash", str(real), timeout=10.0
                    )
                    if rc != 0:
                        return Result.error_(f"Failed to trash {real.name}.")
                else:
                    return Result.error_(f"Failed to trash {real.name}: {exc}.")
            await store.files.remove_path(real)
            trashed.append(real.name)
        return Result(
            ok=True,
            data={"count": len(trashed), "names": trashed},
            summary=f"Moved {len(trashed)} files to Trash.",
        )

    async def folders_resolve(_ctx: HandlerContext, name: str) -> Result:
        matches = await store.resolve_folder_candidates(name, roots=roots)
        if not matches:
            return Result.error_(f"No folder found matching {name!r}.")
        return Result(
            ok=True,
            data={"folders": [{"id": e.id, "name": e.name} for e in matches]},
            summary=f"Matched folder {matches[0].name}.",
        )

    # Internal undo helpers (not agent-visible)
    async def files_trash_path(_ctx: HandlerContext, path: str) -> Result:
        p = Path(path)
        if not p.exists() and not p.is_symlink():
            return Result.error_("Cannot undo: copied file no longer exists.")
        try:
            real = resolve_allowed(p, roots, deny_paths, deny_names)
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        try:
            await asyncio.to_thread(trash_file, real, tdir)
        except OSError as exc:
            return Result.error_(f"Could not undo copy: {exc}.")
        await store.files.remove_path(real)
        return Result(ok=True, summary=f"Removed copy {real.name}.")

    async def files_move_path(_ctx: HandlerContext, src: str, dst: str) -> Result:
        src_p = Path(src)
        dst_p = Path(dst)
        if not src_p.exists() and not src_p.is_symlink():
            return Result.error_("Cannot undo: file no longer exists.")
        try:
            real_src = resolve_allowed(src_p, roots, deny_paths, deny_names)
            real_dst = resolve_allowed(dst_p, roots, deny_paths, deny_names)
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        if real_dst.exists() or real_dst.is_symlink():
            return Result.error_("Cannot undo: original location is occupied.")
        await asyncio.to_thread(os.rename, real_src, real_dst)
        await store.files.remove_path(real_src)
        await store.files.upsert_path(real_dst)
        return Result(ok=True, summary=f"Restored {real_dst.name}.")

    async def files_restore_trash(_ctx: HandlerContext, trash_name: str) -> Result:
        try:
            restored = await asyncio.to_thread(
                restore_from_trash,
                trash_name,
                tdir,
                roots=roots,
                deny_paths=deny_paths,
                deny_names=deny_names,
            )
        except FileNotFoundError:
            return Result.error_("Cannot undo: file is no longer in Trash.")
        except FileExistsError:
            return Result.error_(
                "Cannot undo: original location is occupied; file stays in Trash."
            )
        except PathDenied as exc:
            return Result.error_(f"Refused: {exc}.")
        await store.files.upsert_path(restored)
        return Result(ok=True, summary=f"Restored {restored.name} from Trash.")

    registry.register(
        Handler(
            id="files.search",
            risk="safe",
            read_only=True,
            untrusted_output=True,
            agent_visible=True,
            model_name="search_files",
            description="Search files or folders inside allowed roots by name.",
            args_model=_SearchArgs,
            run=files_search,
        )
    )
    registry.register(
        Handler(
            id="files.open",
            risk="safe",
            read_only=False,
            agent_visible=True,
            description="Open a non-executable file with the default desktop app.",
            args_model=_FileIdArgs,
            run=files_open,
        )
    )
    registry.register(
        Handler(
            id="files.reveal",
            risk="safe",
            read_only=False,
            agent_visible=True,
            description="Open the folder containing a file.",
            args_model=_FileIdArgs,
            run=files_reveal,
        )
    )
    registry.register(
        Handler(
            id="files.copy",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            timeout_s=60.0,
            description="Copy a file or folder into a destination folder without overwriting.",
            args_model=_CopyMoveArgs,
            describe=_describe_copy,
            run=files_copy,
        )
    )
    registry.register(
        Handler(
            id="files.move",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            timeout_s=60.0,
            description="Move a file or folder to another folder on the same filesystem.",
            args_model=_CopyMoveArgs,
            describe=_describe_move,
            run=files_move,
        )
    )
    registry.register(
        Handler(
            id="files.rename",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            description="Rename a file or folder in place.",
            args_model=_RenameArgs,
            describe=_describe_rename,
            run=files_rename,
        )
    )
    registry.register(
        Handler(
            id="files.trash",
            risk="reversible",
            read_only=False,
            agent_visible=True,
            description="Move a single file or folder to Trash.",
            args_model=_FileIdArgs,
            describe=_describe_trash,
            run=files_trash,
        )
    )
    registry.register(
        Handler(
            id="files.trash_many",
            risk="destructive",
            read_only=False,
            agent_visible=True,
            description="Move up to 20 files or folders to Trash (always confirms).",
            args_model=_TrashManyArgs,
            describe=_describe_trash_many,
            run=files_trash_many,
        )
    )
    registry.register(
        Handler(
            id="folders.resolve",
            risk="safe",
            read_only=True,
            agent_visible=False,
            description="Internal folder resolver used by the router.",
            args_model=_FolderResolveArgs,
            run=folders_resolve,
        )
    )
    registry.register(
        Handler(
            id="files.trash_path",
            risk="reversible",
            read_only=False,
            agent_visible=False,
            description="Internal undo helper: trash a copied file.",
            args_model=_TrashPathArgs,
            run=files_trash_path,
        )
    )
    registry.register(
        Handler(
            id="files.move_path",
            risk="reversible",
            read_only=False,
            agent_visible=False,
            description="Internal undo helper: move a file back to its prior path.",
            args_model=_MovePathArgs,
            run=files_move_path,
        )
    )
    registry.register(
        Handler(
            id="files.restore_trash",
            risk="reversible",
            read_only=False,
            agent_visible=False,
            description="Internal undo helper: restore a file from XDG Trash.",
            args_model=_RestoreTrashArgs,
            run=files_restore_trash,
        )
    )


def register_undo_handler(
    registry: Registry, dispatcher: Dispatcher, undo_log: UndoLog
) -> None:
    """Register `undo.last` so 'undo that' replays the newest reversible action in the session."""

    async def undo_last(ctx: HandlerContext) -> Result:
        res = await undo_log.last(ctx.turn.session_id, dispatcher, ctx.turn)
        if not res.ok:
            return res
        return Result(
            ok=True,
            data=res.data,
            summary=f"Undone: {res.summary}" if res.summary else "Undone.",
        )

    registry.register(
        Handler(
            id="undo.last",
            risk="safe",
            read_only=False,
            agent_visible=True,
            description="Undo the most recent reversible action in this session.",
            run=undo_last,
        )
    )
