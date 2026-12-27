"""Keep the previous export intact until its replacement is complete."""

from __future__ import annotations

import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def _state(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular output file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode


@contextmanager
def staged_output(path: Path, suffix: str) -> Iterator[Path]:
    if path.suffix and path.suffix.lower() != suffix:
        raise ValueError(f"Expected a {suffix} output path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.parent.resolve(strict=True) / path.name
    before = _state(target)
    with TemporaryDirectory(dir=target.parent, prefix=".mindfork-") as directory:
        pending = Path(directory) / ("export" + suffix)
        yield pending
        if not pending.stat().st_size:
            raise OSError("Export did not produce any data")
        if before is not None:
            pending.chmod(before[-1] & 0o777)
        if _state(target) != before:
            raise OSError(f"Output changed while exporting: {target}")
        pending.replace(target)
