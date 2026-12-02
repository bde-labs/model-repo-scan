import io
import pickletools
import struct
import zipfile
import zlib
from typing import Any, BinaryIO, Dict, List, Tuple

try:
    from lzma import LZMAError
except ImportError:
    # ZIP handling remains available on Python builds without _lzma.
    class LZMAError(Exception):
        pass

PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
PICKLE_CAP = 16777216
UNPACKED_LIMIT = 268435456
MEMBER_LIMIT = 20000
ZIP_DIRECTORY_LIMIT = 8 * 1024 * 1024
MAX_PICKLES = 8
MAX_OPS = 2000000
MAX_DISTINCT = 200
MAX_UNRESOLVED = 200
MAX_PICKLE_FILES = 200
STORAGES = ("Float", "Double", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte", "Bool")
ALLOWED = frozenset(
    ["collections.OrderedDict", "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_parameter"]
    + ["torch.%sStorage" % name for name in STORAGES]
)
UNKNOWN = object()
MARK = object()
STRING_OPS = ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING")
GET_OPS = ("GET", "BINGET", "LONG_BINGET")
PUT_OPS = ("PUT", "BINPUT", "LONG_BINPUT")
Item = Tuple[str, str, str, bool]


class PickleWalk:
    def __init__(self) -> None:
        self.globals: List[str] = []
        self.seen: set = set()
        self.global_count = 0
        self.distinct_overflow = False
        self.unresolved: List[int] = []
        self.unresolved_overflow = False
        self.too_large = False
        self.count = 0
        self.failed = False
        self.truncated = False

    def add_unresolved(self, pos: int) -> None:
        if len(self.unresolved) < MAX_UNRESOLVED:
            self.unresolved.append(pos)
        else:
            self.unresolved_overflow = True

    def add_global(self, name: str) -> None:
        self.global_count += 1
        if allowed(name) or name in self.seen or self.distinct_overflow:
            return
        if len(self.globals) == MAX_DISTINCT:
            self.distinct_overflow = True
            return
        self.seen.add(name)
        self.globals.append(name)


def walk_one(stream: io.BytesIO, result: PickleWalk, ops_left: List[int]) -> bool:
    stack: List[Any] = []
    memo: Dict[int, Any] = {}
    seen_stop = False
    for op, arg, pos in pickletools.genops(stream):
        ops_left[0] -= 1
        if ops_left[0] < 0:
            result.too_large = True
            return False
        name = op.name
        if name == "STOP" and (not stack or stack[-1] is MARK):
            return False
        if name in ("GLOBAL", "INST"):
            module, _, attr = str(arg).partition(" ")
            result.add_global(module + "." + attr)
        if name == "MEMOIZE":
            if not stack:
                return False
            memo[len(memo)] = stack[-1]
            continue
        before = len(op.stack_before)
        popped: List[Any] = []
        if any(item is pickletools.markobject for item in op.stack_before):
            found_mark = False
            while stack:
                value = stack.pop()
                if value is MARK:
                    found_mark = True
                    break
                popped.append(value)
            if not found_mark:
                return False
        else:
            if len(stack) < before and name != "STACK_GLOBAL":
                return False
            for _ in range(before):
                if stack:
                    popped.append(stack.pop())
        if name == "STACK_GLOBAL":
            attr_value = popped[0] if len(popped) > 0 else UNKNOWN
            module_value = popped[1] if len(popped) > 1 else UNKNOWN
            if isinstance(module_value, str) and isinstance(attr_value, str):
                result.add_global(module_value + "." + attr_value)
            else:
                result.add_unresolved(pos)
        elif name in ("EXT1", "EXT2", "EXT4"):
            result.add_unresolved(pos)
        if name in STRING_OPS:
            stack.append(arg if isinstance(arg, str) else UNKNOWN)
        elif name in GET_OPS:
            stack.append(memo.get(arg, UNKNOWN))
        elif name == "MARK":
            stack.append(MARK)
        elif name == "DUP":
            value = popped[0] if popped else UNKNOWN
            stack.extend([value, value])
        else:
            for _ in op.stack_after:
                stack.append(UNKNOWN)
        if name in PUT_OPS and stack:
            memo[arg] = stack[-1]
        if name == "STOP":
            seen_stop = True
            break
    return seen_stop


def walk_pickles(data: bytes, cap: int = PICKLE_CAP, capped: bool = False) -> PickleWalk:
    result = PickleWalk()
    stream = io.BytesIO(data)
    ops_left = [MAX_OPS]
    while result.count < MAX_PICKLES:
        if stream.tell() >= len(data):
            break
        try:
            done = walk_one(stream, result, ops_left)
        except (ValueError, IndexError, KeyError, TypeError, OverflowError, MemoryError, UnicodeDecodeError):
            done = False
            if capped and stream.tell() >= len(data):
                result.truncated = True
            if result.count == 0:
                result.failed = True
        if result.too_large:
            break
        if not done:
            if result.count == 0 and not result.failed:
                result.failed = True
            break
        if capped and stream.tell() > cap:
            result.truncated = True
            break
        result.count += 1
    return result


def allowed(name: str) -> bool:
    return name in ALLOWED


def pickle_items(where: str, data: bytes, cap: int) -> List[Item]:
    result = walk_pickles(data[: cap + 1] if len(data) > cap + 1 else data, cap, len(data) > cap)
    items: List[Item] = []
    if result.too_large:
        return [(where, "too-large", "more than %d opcodes" % MAX_OPS, False)]
    if result.failed or result.count == 0:
        if len(data) > cap:
            return [(where, "too-large", "pickle is larger than %d bytes" % cap, False)]
        return [(where, "unreadable-pickle", "cannot parse opcodes", False)]
    for name in result.globals:
        items.append((where, "unexpected-global", name, False))
    if result.distinct_overflow:
        items.append((where, "too-large", "more than %d distinct globals" % MAX_DISTINCT, False))
    if result.truncated:
        items.append((where, "too-large", "possible later pickle crosses %d byte cap" % cap, False))
    for pos in result.unresolved:
        items.append((where, "unresolved-global", "STACK_GLOBAL or extension code at byte %d" % pos, False))
    if result.unresolved_overflow:
        items.append((where, "unresolved-global", "more than %d unresolved globals; remaining positions omitted" % MAX_UNRESOLVED, False))
    if not items:
        items.append((where, "pickle-present", "%d globals, all on the allowlist" % result.global_count, True))
    return items


def zip_directory_problem(handle: BinaryIO) -> str:
    """Bound ZIP metadata before ZipFile constructs its member objects."""
    end = zipfile._EndRecData(handle)
    if end is None:
        return "cannot read zip"
    if end[zipfile._ECD_SIZE] > ZIP_DIRECTORY_LIMIT:
        return "zip directory is too large"
    if end[zipfile._ECD_ENTRIES_TOTAL] > MEMBER_LIMIT:
        return "archive has too many members"
    size = end[zipfile._ECD_SIZE]
    location = end[zipfile._ECD_LOCATION]
    # Older Python versions leave the location at the classic EOCD for ZIP64.
    # Newer versions point it at the ZIP64 EOCD instead.
    if end[zipfile._ECD_SIGNATURE] == zipfile.stringEndArchive64:
        handle.seek(location)
        if handle.read(4) == zipfile.stringEndArchive:
            location -= zipfile.sizeEndCentDir64 + zipfile.sizeEndCentDir64Locator
    start = location - size
    if start < 0:
        return "cannot read zip"
    handle.seek(start)
    directory = handle.read(size)
    if len(directory) != size:
        return "cannot read zip"
    offset = 0
    count = 0
    while offset < size:
        if size - offset < zipfile.sizeCentralDir:
            return "cannot read zip"
        record = struct.unpack_from(zipfile.structCentralDir, directory, offset)
        if record[zipfile._CD_SIGNATURE] != zipfile.stringCentralDir:
            return "cannot read zip"
        count += 1
        if count > MEMBER_LIMIT:
            return "archive has too many members"
        offset += (zipfile.sizeCentralDir + record[zipfile._CD_FILENAME_LENGTH]
                   + record[zipfile._CD_EXTRA_FIELD_LENGTH] + record[zipfile._CD_COMMENT_LENGTH])
        if offset > size:
            return "cannot read zip"
    return ""


def zip_items(where: str, handle: BinaryIO, cap: int) -> List[Item]:
    items: List[Item] = []
    try:
        problem = zip_directory_problem(handle)
        if problem:
            return [(where, "unreadable-pickle" if problem == "cannot read zip" else "too-large", problem, False)]
        with zipfile.ZipFile(handle) as archive:
            infos = archive.infolist()
            if len(infos) > MEMBER_LIMIT:
                return [(where, "too-large", "archive has too many members", False)]
            if sum(info.file_size for info in infos
                   if (info.filename == "data.pkl" or info.filename.endswith("/data.pkl"))
                   and info.file_size <= cap) > UNPACKED_LIMIT:
                return [(where, "too-large", "archive is too large when unpacked", False)]
            for info in infos:
                if info.filename == "data.pkl" or info.filename.endswith("/data.pkl"):
                    label = (where + ":" if where else "") + info.filename
                    if info.file_size > cap:
                        items.append((label, "too-large", "pickle is larger than %d bytes" % cap, False))
                        continue
                    with archive.open(info) as member:
                        data = member.read(cap + 1)
                    items.extend(pickle_items(label, data, cap))
    except (zipfile.BadZipFile, OSError, EOFError, ValueError, NotImplementedError, RuntimeError, zlib.error, LZMAError):
        return [(where, "unreadable-pickle", "cannot read zip", False)]
    return items
