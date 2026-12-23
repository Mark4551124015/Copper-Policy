"""Bind an evaluation directory to one checkpoint and evaluation recipe."""
from pathlib import Path
import hashlib
import json
import sys


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bind_output(root, checkpoint, resume, settings):
    """Caller holds the directory lock for the lifetime of the launcher."""
    path = root / "evaluation_run.json"
    if path.exists() and not resume:
        raise ValueError("Existing evaluation. Choose a new --out-dir or explicitly resume.")
    if not path.exists() and any(p.name != "launcher.log" for p in root.iterdir()):
        raise ValueError("Unverified existing output. Select a fresh --out-dir.")
    identity = {"checkpoint_sha256": file_sha256(checkpoint), "settings": settings}
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Checkpoint or evaluation settings differ. Select a fresh --out-dir.")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    root, ckpt, resume, *options = sys.argv[1:]
    try:
        bind_output(Path(root), Path(ckpt), resume.lower() in {"true", "1"}, options)
    except ValueError as error:
        raise SystemExit(f"{root}: {error}") from error
