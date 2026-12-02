import zlib
import gzip
import io
import stat
import tarfile
import zipfile
from os import scandir
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, NamedTuple, Optional, Tuple

from model_repo_scan.load import InputError, default_open, default_read, read_capped
from model_repo_scan.pickles import LZMAError, MAX_PICKLE_FILES, MEMBER_LIMIT, PICKLE_CAP, PICKLE_SUFFIXES, UNPACKED_LIMIT, Item, pickle_items, zip_items, zip_directory_problem

CONFIG_NAMES = ("config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json")
JSON_LIMIT = 1048576
ARCHIVE_LIMIT = 67108864
LINK_TEXT_LIMIT = 4096


class Member(NamedTuple):
    name: str
    kind: str
    target: str


class Source(NamedTuple):
    label: str
    members: List[Member]
    files: Dict[str, bytes]
    pickle_items: Tuple[Item, ...] = ()
    config_issues: Tuple[Tuple[str, str], ...] = ()


class CappedReader(io.RawIOBase):
    def __init__(self, inner: Any, limit: int) -> None:
        super().__init__()
        self.inner = inner
        self.limit = limit
        self.count = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray) -> int:
        data = self.inner.read(len(buffer))
        self.count += len(data)
        if self.count > self.limit:
            raise InputError("archive is too large when unpacked")
        buffer[: len(data)] = data
        return len(data)


def load_dir(
    root: str,
    read_bytes: Optional[Callable[[str, int], bytes]] = None,
    open_binary: Optional[Callable[[str], BinaryIO]] = None,
) -> Source:
    base = Path(root)
    members: List[Member] = []
    stack: List[Path] = [base]
    while stack:
        folder = stack.pop()
        try:
            children = []
            with scandir(folder) as entries:
                for entry in entries:
                    if len(children) >= MEMBER_LIMIT - len(members):
                        raise InputError("folder has too many entries")
                    children.append(folder / entry.name)
            children.sort(key=lambda item: item.name)
        except OSError:
            raise InputError("cannot read input")
        for child in children:
            relative = child.relative_to(base).as_posix()
            if len(members) >= MEMBER_LIMIT:
                raise InputError("folder has too many entries")
            try:
                metadata = child.lstat()
            except OSError:
                raise InputError("cannot read input")
            if stat.S_ISLNK(metadata.st_mode):
                try:
                    target = str(child.readlink())
                except OSError:
                    target = ""
                members.append(Member(relative, "symlink", target))
            elif getattr(metadata, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
                # Junctions and other reparse points can redirect outside the root.
                members.append(Member(relative, "other", ""))
            elif child.is_dir():
                members.append(Member(relative, "dir", ""))
                stack.append(child)
            elif child.is_file():
                members.append(Member(relative, "file", ""))
            elif child.is_fifo():
                members.append(Member(relative, "fifo", ""))
            else:
                members.append(Member(relative, "device", ""))
    members.sort(key=lambda item: item.name)
    files: Dict[str, bytes] = {}
    issues: List[Tuple[str, str]] = []
    for name in CONFIG_NAMES:
        aliases: List[Member] = []
        for item in members:
            if '/' in item.name or item.name.casefold() != name:
                continue
            if item.name == name:
                aliases.append(item)
                continue
            try:
                if (base / name).samefile(base / item.name):
                    aliases.append(item)
            except FileNotFoundError:
                # A missing canonical path is normal on a case-sensitive
                # filesystem. A missing candidate is not a safe alias.
                try:
                    (base / item.name).stat()
                except OSError:
                    issues.append((item.name, "config alias cannot be resolved"))
            except OSError:
                issues.append((item.name, "config alias cannot be resolved"))
        if len(aliases) > 1:
            issues.append((name, "ambiguous config filenames"))
        canonical = next((item for item in aliases if item.name == name), None)
        selected = canonical if canonical is not None else aliases[0] if len(aliases) == 1 else None
        if selected is not None and selected.kind == "file":
            try:
                files[name] = (read_bytes if read_bytes is not None else default_read)(str(base / selected.name), JSON_LIMIT + 1)
            except OSError:
                raise InputError("cannot read input")
        elif selected is not None and (selected.name != name or selected.kind != "symlink"):
            # Canonical links already receive a specific unscanned-link finding.
            issues.append((selected.name, "config is not a regular file and was not scanned"))
    reader = read_bytes if read_bytes is not None else default_read
    opener = open_binary if open_binary is not None else default_open
    found: List[Item] = []
    names = [item.name for item in members if item.kind == "file" and item.name.endswith(PICKLE_SUFFIXES)]
    for index, name in enumerate(names):
        if index >= MAX_PICKLE_FILES:
            found.append((name, "too-large", "more than %d pickle files" % MAX_PICKLE_FILES, False))
            break
        try:
            head = reader(str(base / name), 4)
            with opener(str(base / name)) as handle:
                try:
                    zip_checkpoint = zipfile.is_zipfile(handle)
                except (zipfile.BadZipFile, OSError, EOFError, ValueError):
                    found.append((name, "unreadable-pickle", "cannot probe zip", False))
                    continue
                if zip_checkpoint or head in (b"PK\x03\x04", b"PK\x05\x06"):
                    found.extend(zip_items(name, handle, PICKLE_CAP))
            if not zip_checkpoint and head not in (b"PK\x03\x04", b"PK\x05\x06"):
                found.extend(pickle_items(name, reader(str(base / name), PICKLE_CAP + 1), PICKLE_CAP))
            elif zip_checkpoint and head not in (b"PK\x03\x04", b"PK\x05\x06"):
                # A prefixed checkpoint can be both a pickle and a ZIP. Scan
                # both interpretations instead of trusting either format.
                found.extend(pickle_items(name, reader(str(base / name), PICKLE_CAP + 1), PICKLE_CAP))
        except OSError:
            raise InputError("cannot read input")
    return Source("folder", members, files, tuple(found), tuple(issues))


def tar_kind(info: tarfile.TarInfo) -> str:
    if info.issym():
        return "symlink"
    if info.islnk():
        return "hardlink"
    if info.isdir():
        return "dir"
    if info.isreg():
        return "file"
    if info.isfifo():
        return "fifo"
    if info.ischr() or info.isblk():
        return "device"
    return "other"


def load_tar(data: bytes) -> Source:
    raw: Any = io.BytesIO(data)
    if data[:2] == b"\x1f\x8b":
        raw = gzip.GzipFile(fileobj=io.BytesIO(data))
    members: List[Member] = []
    unpacked = 0
    try:
        with tarfile.open(fileobj=io.BufferedReader(CappedReader(raw, UNPACKED_LIMIT)), mode="r|") as archive:
            for info in archive:
                if len(members) >= MEMBER_LIMIT:
                    raise InputError("archive has too many members")
                if info.isreg():
                    if info.size < 0:
                        raise InputError("cannot read archive")
                    unpacked += info.size
                    if unpacked > UNPACKED_LIMIT:
                        raise InputError("archive is too large when unpacked")
                members.append(Member(info.name, tar_kind(info), info.linkname if info.issym() or info.islnk() else ""))
    except InputError:
        raise
    except (tarfile.TarError, OSError, EOFError, ValueError):
        raise InputError("cannot read archive")
    return Source("tar", members, {})


def zip_kind(info: zipfile.ZipInfo) -> str:
    mode = (info.external_attr >> 16) & 0xFFFF
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISFIFO(mode):
        return "fifo"
    if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
        return "device"
    if stat.S_ISSOCK(mode):
        return "other"
    if info.filename.endswith("/"):
        return "dir"
    return "file"


def load_zip(data: bytes) -> Source:
    members: List[Member] = []
    try:
        problem = zip_directory_problem(io.BytesIO(data))
        if problem:
            raise InputError("cannot read archive" if problem == "cannot read zip" else problem)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > MEMBER_LIMIT:
                raise InputError("archive has too many members")
            if sum(info.file_size for info in infos) > UNPACKED_LIMIT:
                raise InputError("archive is too large when unpacked")
            for info in infos:
                kind = zip_kind(info)
                target = ""
                if kind == "symlink":
                    if info.file_size > LINK_TEXT_LIMIT:
                        target = "/(link text too long)"
                    else:
                        target = archive.read(info).decode("utf-8", "replace")
                members.append(Member(info.filename, kind, target))
            found = zip_items("", io.BytesIO(data), PICKLE_CAP)
    except InputError:
        raise
    except (zipfile.BadZipFile, OSError, EOFError, ValueError, NotImplementedError, RuntimeError, zlib.error, LZMAError):
        raise InputError("cannot read archive")
    return Source("zip", members, {}, tuple(found))


def load_archive(data: bytes) -> Source:
    if data[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        # ZIP magic can also be the first bytes of a valid TAR member name.
        if len(data) >= 512:
            try:
                tarfile.TarInfo.frombuf(data[:512], "utf-8", "surrogateescape")
            except tarfile.HeaderError:
                pass
            else:
                if zipfile.is_zipfile(io.BytesIO(data)):
                    raise InputError("ambiguous archive formats")
        return load_zip(data)
    # A ZIP can carry an arbitrary prefix, including an empty TAR or gzip.
    # Reject both interpretations rather than silently dropping either payload.
    if data[:2] == b"\x1f\x8b" or (len(data) >= 1024 and data[:1024] == bytes(1024)):
        try:
            if zipfile.is_zipfile(io.BytesIO(data)):
                raise InputError("ambiguous archive formats")
        except (zipfile.BadZipFile, OSError, EOFError, ValueError):
            raise InputError("cannot read archive") from None
        return load_tar(data)
    if len(data) >= 512:
        try:
            tarfile.TarInfo.frombuf(data[:512], "utf-8", "surrogateescape")
        except tarfile.HeaderError:
            pass
        else:
            try:
                if zipfile.is_zipfile(io.BytesIO(data)):
                    raise InputError("ambiguous archive formats")
            except (zipfile.BadZipFile, OSError, EOFError, ValueError):
                raise InputError("cannot read archive") from None
            return load_tar(data)
    try:
        if zipfile.is_zipfile(io.BytesIO(data)):
            return load_zip(data)
    except (zipfile.BadZipFile, OSError, EOFError, ValueError):
        raise InputError("cannot read archive") from None
    return load_tar(data)


def load_path(
    path: str,
    read_bytes: Optional[Callable[[str, int], bytes]] = None,
    open_binary: Optional[Callable[[str], BinaryIO]] = None,
) -> Source:
    if Path(path).is_dir():
        return load_dir(path, read_bytes, open_binary)
    return load_archive(read_capped(path, ARCHIVE_LIMIT, read_bytes))
