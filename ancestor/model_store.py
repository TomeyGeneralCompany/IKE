"""Install a trusted main-branch IKE export once, then stay offline."""
import hashlib
import os
from pathlib import Path
import shutil
import ssl
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

REPO = "TomeyGeneralCompany/IKE"
RELEASE = os.getenv("IKE_RELEASE_URL") or f"https://github.com/{REPO}/releases/download/ike-desktop-v2-preview"
NAME = "ike-sovereign.ike"
LIMIT = 8 * 1024 ** 3
ALLOWED_ARCHIVE_EXTRAS = frozenset({
    "ike-byte-bpe.json",
    "ike-sovereign-manifest.json",
    "option-a-summary.json",
    "option-a-exam.json",
    "ike-capability-exam.json",
    "ike-capability-int8.json",
    "SHA256SUMS.txt",
})


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def cache_path():
    return Path.home() / ".ike" / "models" / "v2-preview" / NAME


def sovereign_path():
    return Path.home() / ".ike" / "models" / "sovereign" / NAME


def resolve_installed_model():
    """Find the active local `.ike` model: env override, sovereign v2, v2-preview, or legacy root."""
    override = os.getenv("IKE_MODEL_PATH", "").strip()
    if override:
        p = Path(override).expanduser()
        if p.is_file():
            return p
    target = cache_path()
    models_root = target.parent.parent
    for path in (models_root / "sovereign" / target.name, target, models_root / target.name):
        if path.is_file():
            return path
    return None


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 ** 2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def install(archive, target, expected=None):
    if expected and expected != "sha256:" + digest(archive):
        raise ValueError("GitHub archive checksum mismatch. Download it again.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        required = {NAME, NAME + ".sha256"}
        allowed = required | ALLOWED_ARCHIVE_EXTRAS
        if (
            not required.issubset(names)
            or any("/" in n or "\\" in n or ".." in n or n not in allowed for n in names)
        ):
            raise ValueError("Expected the ike-chat-model ZIP from IKE training.")
        size = bundle.getinfo(NAME).file_size
        if not 8 < size <= LIMIT or bundle.getinfo(NAME + ".sha256").file_size > 256:
            raise ValueError("Invalid IKE archive sizes.")
        if shutil.disk_usage(target.parent).free < size:
            raise OSError(f"Free at least {size / 1e9:.1f} GB to install IKE.")
        checksum = bundle.read(NAME + ".sha256").decode("ascii").strip()
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            tmp = Path(folder) / NAME
            h = hashlib.sha256()
            with bundle.open(NAME) as src, tmp.open("wb") as dst:
                magic = src.read(8)
                if magic != b"IKE\x00MODL":
                    raise ValueError("Invalid IKE model signature.")
                dst.write(magic)
                h.update(magic)
                for block in iter(lambda: src.read(4 * 1024 ** 2), b""):
                    h.update(block)
                    dst.write(block)
            if checksum != f"{h.hexdigest()}  {NAME}" or tmp.stat().st_size != size:
                raise ValueError("IKE model checksum mismatch.")
            os.replace(tmp, target)
    return target


def asset(name):
    base = (os.getenv("IKE_RELEASE_URL") or RELEASE).rstrip("/")
    return urllib.request.urlopen(f"{base}/{name}", timeout=90, context=_ssl_context())


def check_stop(stop):
    if stop and stop.is_set():
        raise ValueError("Setup cancelled.")


def fetch(report=print, stop=None):
    target = cache_path()
    if target.is_file():
        return target
    report("Checking the public IKE release…")
    check_stop(stop)
    try:
        with asset(NAME + ".manifest") as response:
            manifest = response.read(512).decode("ascii").split()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ValueError("The public IKE model is not available yet. Try Get IKE again later.") from exc
        raise
    if len(manifest) not in (3, 4) or manifest[1] != NAME or len(manifest[0]) != 64:
        raise ValueError("Invalid model manifest.")
    expected, _, size_raw = manifest[:3]
    declared_parts = int(manifest[3]) if len(manifest) == 4 else None
    size = int(size_raw)
    if not 8 < size <= LIMIT:
        raise ValueError("Unexpected model size.")
    if declared_parts is not None and not 1 <= declared_parts <= 32:
        raise ValueError("Unexpected model part count.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < size:
        raise OSError(f"Make {size / 1e9:.1f} GB available for IKE.")
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / NAME
        received = 0
        percent = -1
        h = hashlib.sha256()
        max_parts = declared_parts if declared_parts is not None else 16
        with tmp.open("wb") as out:
            part_index = 0
            while received < size and part_index < max_parts:
                part = f"{part_index:02d}"
                start = received
                before = h.copy()
                for attempt in range(3):
                    check_stop(stop)
                    try:
                        with asset(NAME + ".part" + part) as response:
                            while True:
                                check_stop(stop)
                                block = response.read(2 ** 20)
                                if not block:
                                    break
                                received += len(block)
                                if received > size:
                                    raise ValueError("Model download exceeds its declared size.")
                                out.write(block)
                                h.update(block)
                                current = 100 * received // size
                                if current // 10 != percent // 10:
                                    report(f"Downloading IKE… {current}% of {size / 1e9:.2f} GB")
                                    percent = current
                        is_last = declared_parts is not None and part_index == declared_parts - 1
                        if received == start or (is_last and received != size):
                            raise OSError("Incomplete model download.")
                        break
                    except urllib.error.HTTPError:
                        raise
                    except OSError:
                        if attempt == 2:
                            raise
                        report("Connection interrupted. Retrying this part…")
                        received = start
                        h = before.copy()
                        out.seek(start)
                        out.truncate()
                        time.sleep(2 ** attempt)
                part_index += 1
            if received != size:
                raise OSError("Incomplete model download.")
        check_stop(stop)
        with tmp.open("rb") as model:
            if model.read(8) != b"IKE\x00MODL" or h.hexdigest() != expected:
                raise ValueError("Model checksum mismatch. Retry Get IKE.")
        os.replace(tmp, target)
    report("Verified. Loading your local model…")
    return target
