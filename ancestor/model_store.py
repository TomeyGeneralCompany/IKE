"""Install a trusted main-branch IKE export once, then stay offline."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.error
import time
import urllib.request
import zipfile

REPO = "TomeyGeneralCompany/IKE"
RELEASE = f"https://github.com/{REPO}/releases/download/ike-desktop-v2-preview"
NAME = "ike-sovereign.ike"
LIMIT = 8 * 1024 ** 3


def cache_path():
    return Path.home() / ".ike" / "models" / "v2-preview" / NAME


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
        if sorted(bundle.namelist()) != [NAME, NAME + ".sha256"]:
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
    return urllib.request.urlopen(f"{RELEASE}/{name}", timeout=90)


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
    if len(manifest) != 3 or manifest[1] != NAME or len(manifest[0]) != 64:
        raise ValueError("Invalid model manifest.")
    expected, _, size = manifest
    size = int(size)
    if not 8 < size <= LIMIT:
        raise ValueError("Unexpected model size.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < size:
        raise OSError(f"Make {size / 1e9:.1f} GB available for IKE.")
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / NAME
        received = 0
        percent = -1
        h = hashlib.sha256()
        with tmp.open("wb") as out:
            for part in ("00", "01"):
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
                        if received == start or (part == "01" and received != size):
                            raise OSError("Incomplete model download.")
                        break
                    except OSError:
                        if attempt == 2:
                            raise
                        report("Connection interrupted. Retrying this part…")
                        received = start
                        h = before.copy()
                        out.seek(start)
                        out.truncate()
                        time.sleep(2 ** attempt)
        check_stop(stop)
        with tmp.open("rb") as model:
            if model.read(8) != b"IKE\x00MODL" or h.hexdigest() != expected:
                raise ValueError("Model checksum mismatch. Retry Get IKE.")
        os.replace(tmp, target)
    report("Verified. Loading your local model…")
    return target
