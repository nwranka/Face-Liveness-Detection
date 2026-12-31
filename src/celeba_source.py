"""Read the official CelebA-Spoof release in place without extracting a second copy."""
from bisect import bisect_right
from contextlib import contextmanager, ExitStack
from io import SEEK_CUR, SEEK_END, SEEK_SET
from pathlib import Path
from zipfile import ZipFile


class Parts:
    """Treat byte-split ZIP parts as one seekable file. Open no more than one part at once."""
    def __init__(self, paths):
        self.paths = paths
        self.offsets = [0]
        for path in paths:
            self.offsets.append(self.offsets[-1] + path.stat().st_size)
        self.position = 0
        self.handle = self.index = None

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=SEEK_SET):
        start = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.offsets[-1]}[whence]
        if start + offset < 0:
            raise OSError("Invalid ZIP offset")
        self.position = start + offset
        return self.position

    def read(self, size=-1):
        remaining = self.offsets[-1] - self.position
        if size >= 0:
            remaining = min(remaining, size)
        chunks = []
        while remaining > 0:
            idx = bisect_right(self.offsets, self.position) - 1
            if self.index != idx:
                self.close()
                self.handle = self.paths[idx].open("rb")
                self.index = idx
            self.handle.seek(self.position - self.offsets[idx])
            block = self.handle.read(min(remaining, self.offsets[idx + 1] - self.position))
            if not block:
                raise EOFError("Truncated ZIP part")
            chunks.append(block)
            self.position += len(block)
            remaining -= len(block)
        return b"".join(chunks)

    def close(self):
        if self.handle:
            self.handle.close()
        self.handle = self.index = None


@contextmanager
def release(location):
    """Yield a reader for relative dataset paths. Never extract arbitrary archive entries."""
    root = Path(location).expanduser().resolve()
    target = "metas/intra_test/train_label.json"
    if (root / "CelebA_Spoof" / target).is_file():
        root = root / "CelebA_Spoof"
    if (root / target).is_file():
        def read(name):
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError("File outside release directory")
            return path.read_bytes()
        yield read
        return

    with ExitStack() as stack:
        if root.is_dir() and (root / "CelebA_Spoof.zip").is_file():
            root = root / "CelebA_Spoof.zip"
        if root.is_file() and root.suffix.lower() == ".zip":
            archive = stack.enter_context(ZipFile(root))
        else:
            folder = root.parent if root.name.endswith(".zip.001") else root
            parts = [folder / f"CelebA_Spoof.zip.{i:03d}" for i in range(1, 75)]
            missing = [p.name for p in parts if not p.is_file() or not p.stat().st_size]
            if missing:
                raise FileNotFoundError(f"Expected {target} or all 74 archive parts in {folder}. "
                                        f"Missing {len(missing)} starting with {missing[0]}")
            stream = Parts(parts)
            stack.callback(stream.close)
            archive = stack.enter_context(ZipFile(stream))
        prefixes = [p for p in ("", "CelebA_Spoof/") if p + target in archive.NameToInfo]
        if len(prefixes) != 1 or len(archive.infolist()) != len(archive.NameToInfo):
            raise ValueError("Expected a unique official archive layout without duplicate names")
        def read(name):
            try:
                entry = archive.getinfo(prefixes[0] + name)
            except KeyError:
                raise FileNotFoundError(name) from None
            return archive.read(entry)
        yield read
