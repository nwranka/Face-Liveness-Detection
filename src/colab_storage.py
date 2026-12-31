"""Stage the private release on a Colab runtime without copying it to a laptop."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile

from tqdm.auto import tqdm

from src import celeba_spoof as cs


def stage_parts(raw, scratch):
    """Copy complete parts once per runtime. Resume an interrupted transfer by rerunning."""
    raw = Path(raw)
    paths = [raw / f"CelebA_Spoof.zip.{i:03d}" for i in range(1, 75)]
    if any(not p.is_file() or not p.stat().st_size for p in paths):
        raise FileNotFoundError("Need all 74 nonempty archive parts in RAW")
    stage = Path(scratch) / "parts"
    stage.mkdir(parents=True, exist_ok=True)
    if stage.resolve() == raw.resolve():
        raise ValueError("Use a separate temporary directory for staging")
    pending = [p for p in paths if not (stage/p.name).is_file()
               or (stage/p.name).stat().st_size != p.stat().st_size]
    if shutil.disk_usage(stage).free < 25_000_000_000 + sum(p.stat().st_size for p in pending):
        raise OSError("Insufficient runtime space for archive and RGB crops")

    def copy_part(source):
        target = stage/source.name
        temp = stage/(source.name + ".partial")
        shutil.copyfile(source, temp)
        if temp.stat().st_size != source.stat().st_size:
            raise IOError(f"Incomplete part {source.name}")
        temp.replace(target)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in tqdm(pool.map(copy_part, pending), total=len(pending), desc="Archive parts"):
            pass
    return stage


def copy_verified(source, destination):
    """Verify a private dataset before publishing its directory name on Drive or local disk."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Prepared destination already exists at {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads((source/"dataset_metadata.json").read_text())
    files = ["protocol.csv", "excluded.csv", *(s+".rgb" for s in cs.SPLITS), "dataset_metadata.json"]
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp)/"prepared"
        pending.mkdir()
        for name in tqdm(files, desc="Copying prepared files"):
            shutil.copyfile(source/name, pending/name)
        _, verified = cs.load_prepared(pending)
        if verified != report or destination.exists():
            raise ValueError("Prepared dataset or destination changed during copy")
        pending.rename(destination)
    return report


def cache_prepared(data, scratch):
    """Reuse a verified local copy only when the persistent manifest still matches."""
    data, scratch = Path(data), Path(scratch)
    target = scratch/"gpu-data"
    if target.exists():
        _, report = cs.load_prepared(target)
        if report != json.loads((data/"dataset_metadata.json").read_text()):
            raise ValueError("Local copy differs from Drive. Choose a fresh cache.")
    else:
        copy_verified(data, target)
    return target
