import gzip
import io
import stat
import tarfile
import zipfile
from typing import List, Tuple

Spec = Tuple[str, str, str]

TAR_TYPES = {
    "file": tarfile.REGTYPE, "dir": tarfile.DIRTYPE, "symlink": tarfile.SYMTYPE, "hardlink": tarfile.LNKTYPE,
    "chr": tarfile.CHRTYPE, "blk": tarfile.BLKTYPE, "fifo": tarfile.FIFOTYPE,
}
ZIP_MODES = {"file": stat.S_IFREG, "symlink": stat.S_IFLNK, "chr": stat.S_IFCHR, "blk": stat.S_IFBLK, "fifo": stat.S_IFIFO, "dir": stat.S_IFDIR}


def make_tar(members: List[Spec], gz: bool = False) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.GNU_FORMAT) as archive:
        for name, kind, target in members:
            info = tarfile.TarInfo(name)
            info.type = TAR_TYPES[kind]
            if kind in ("symlink", "hardlink"):
                info.linkname = target
            archive.addfile(info)
    data = buffer.getvalue()
    return gzip.compress(data) if gz else data


def make_zip(members: List[Spec]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, kind, target in members:
            info = zipfile.ZipInfo(name)
            info.external_attr = (ZIP_MODES[kind] | 0o644) << 16
            archive.writestr(info, target if kind == "symlink" else "")
    return buffer.getvalue()
