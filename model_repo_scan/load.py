from typing import BinaryIO, Callable, Optional


class InputError(Exception):
    pass


def default_read(path: str, size: int) -> bytes:
    with open(path, "rb") as handle:
        return handle.read(size)


def read_capped(path: str, limit: int, read_bytes: Optional[Callable[[str, int], bytes]] = None) -> bytes:
    reader = read_bytes if read_bytes is not None else default_read
    try:
        data = reader(path, limit + 1)
    except OSError:
        raise InputError("cannot read input")
    if len(data) > limit:
        raise InputError("input is too large")
    return data


def default_open(path: str) -> BinaryIO:
    return open(path, "rb")
