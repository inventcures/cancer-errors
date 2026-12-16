"""Hash-linked local evidence archive. Preserve the printed tip separately."""

import fcntl
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def chain(root, check):
    prev = None
    seen = set()
    for line in (root / "events.jsonl").read_bytes().splitlines():
        event = json.loads(line)
        if event["previous"] != prev:
            raise ValueError("Broken event chain")
        if check:
            for item in event["files"]:
                key = item["sha256"]
                if (
                    key not in seen
                    and sha((root / "objects" / key).read_bytes()) != key
                ):
                    raise ValueError("Archive mismatch: " + item["path"])
                seen.add(key)
        prev = sha(line)
    return prev


def verify(root):
    tip = chain(root, True)
    if not tip or (root / "HEAD").read_text().strip() != tip:
        raise ValueError("Tip mismatch")
    return tip


def record(root, kind, paths, details):
    objects = root / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    with (root / "events.jsonl").open("ab") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        prev = chain(root, False)
        if (root / "HEAD").exists() and (root / "HEAD").read_text().strip() != prev:
            raise ValueError("Tip mismatch")
        files = []
        for path in sorted(set(paths)):
            if not path.is_file():
                continue
            data = path.read_bytes()
            key = sha(data)
            target = objects / key
            if not target.exists():
                with target.open("xb") as stream:
                    stream.write(data)
            files.append(
                {
                    "path": str(path.resolve()),
                    "sha256": key,
                    "bytes": len(data),
                    "mtime_ns": path.stat().st_mtime_ns,
                }
            )
        event = {
            "previous": prev,
            "recorded_utc": datetime.now(UTC).isoformat(),
            "kind": kind,
            "details": details,
            "files": files,
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                p: version(p) for p in ("numpy", "Pillow", "opencv-python-headless")
            },
        }
        line = json.dumps(event, sort_keys=True).encode()
        log.write(line + b"\n")
        log.flush()
        tip = sha(line)
        (root / "HEAD").write_text(tip + "\n")
        return tip


def snapshot(manifest, out, kind, details):
    inputs = [manifest]
    base = manifest.parent.resolve()
    for row in json.loads(manifest.read_text()):
        path = (base / row["file"]).resolve()
        if path.is_relative_to(base):
            inputs.append(path)
    inputs.extend(base.glob("*.json"))
    inputs.append(base / "requests.jsonl")
    inputs.extend(base.glob("PMC*/*.xml"))
    inputs.extend(Path(__file__).parent.glob("*.py"))
    inputs.append(Path(__file__).with_name("requirements.txt"))
    inputs.extend(out.glob("*.*"))
    inputs.extend((out / "evidence").glob("*"))
    return record(out / "trail", kind, inputs, details)


if __name__ == "__main__":
    tip = verify(Path(sys.argv[1]))
    if len(sys.argv) > 2 and tip != sys.argv[2]:
        raise SystemExit("External digest mismatch")
    print(tip)
