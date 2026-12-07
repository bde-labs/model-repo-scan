import sys
from typing import BinaryIO, Callable, List, Optional, TextIO, Tuple

from model_repo_scan.load import InputError
from model_repo_scan.report import render
from model_repo_scan.rules import analyze
from model_repo_scan.source import Source, load_path


def scan_source(source: Source) -> Tuple[str, int]:
    return render(source.label, analyze(source))


def main(
    argv: List[str],
    stdout: TextIO,
    stderr: TextIO,
    read_bytes: Optional[Callable[[str, int], bytes]] = None,
    open_binary: Optional[Callable[[str], BinaryIO]] = None,
) -> int:
    for arg in argv:
        if arg.startswith("-"):
            stderr.write("error: unknown option\n")
            return 2
    if len(argv) != 1:
        stderr.write("error: expected one PATH argument\n")
        return 2
    try:
        out, code = scan_source(load_path(argv[0], read_bytes, open_binary))
    except InputError as exc:
        stderr.write("error: %s\n" % exc)
        return 2
    stdout.write(out)
    return code


def main_cli() -> int:
    """Console-script entry point."""
    return main(sys.argv[1:], sys.stdout, sys.stderr)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], sys.stdout, sys.stderr))
