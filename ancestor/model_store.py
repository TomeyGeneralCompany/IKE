"""Install a trusted main-branch IKE export once, then stay offline."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request
import webbrowser
import zipfile

REPO = "TomeyGeneralCompany/IKE"
API = f"https://api.github.com/repos/{REPO}/actions"
WORKFLOW = "ancestor-cloud-training.yml"
ARTIFACT = "ike-chat-model"
NAME = "ike-sovereign.ike"
LIMIT = 8 * 1024 ** 3


def cache_path():
    return Path.home() / ".ike" / "models" / NAME


def metadata(route):
    req = urllib.request.Request(f"{API}/{route}", headers={"User-Agent": "IKE-launcher"})
    with urllib.request.urlopen(req, timeout=25) as response:
        return json.load(response)


def latest():
    runs = metadata(f"workflows/{WORKFLOW}/runs?branch=main&status=success&per_page=12")
    for run in runs["workflow_runs"]:
        if run["event"] not in ("schedule", "push", "workflow_dispatch"):
            continue
        if run["head_branch"] != "main" or run["head_repository"]["full_name"] != REPO:
            continue
        run_id = int(run["id"])
        for item in metadata(f"runs/{run_id}/artifacts")["artifacts"]:
            if item["name"] == ARTIFACT and not item["expired"]:
                return run_id, item
    raise ValueError("No completed IKE model export is available yet. Retry after training finishes.")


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


def browser_download(run_id, item, report, stop):
    downloads = Path.home() / "Downloads"
    link = f"https://github.com/{REPO}/actions/runs/{run_id}/artifacts/{int(item['id'])}"
    report("Sign in to GitHub in your browser and save the ZIP in Downloads. IKE will open it automatically.")
    report(link)
    if not webbrowser.open(link):
        raise ValueError("Open the displayed link and choose Open .ike / ZIP in the desktop window.")
    rejected = set()
    for _ in range(900):
        for path in downloads.glob(ARTIFACT + "*.zip"):
            if path.is_file() and path.stat().st_size == item["size_in_bytes"] and zipfile.is_zipfile(path):
                if (path, path.stat().st_mtime_ns) in rejected:
                    continue
                if item.get("digest") and "sha256:" + digest(path) != item["digest"]:
                    rejected.add((path, path.stat().st_mtime_ns))
                    continue
                return path
        if stop is None:
            time.sleep(2)
        elif stop.wait(2):
            raise ValueError("Setup cancelled.")
    raise ValueError("Download timed out. Choose Open .ike / ZIP when your download finishes.")


def fetch(report=print, stop=None):
    target = cache_path()
    if target.is_file():
        return target
    report("Looking for a verified IKE model on GitHub…")
    run_id, item = latest()
    if stop and stop.is_set():
        raise ValueError("Setup cancelled.")
    size = int(item["size_in_bytes"])
    if not 0 < size <= LIMIT + 1048576:
        raise ValueError("Unexpected model download size.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        archive = Path(folder) / "model.zip"
        gh = shutil.which("gh")
        if gh and subprocess.run([gh, "auth", "status", "--hostname", "github.com"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            report(f"Downloading IKE ({size / 1e9:.1f} GB)…")
            route = f"repos/{REPO}/actions/artifacts/{int(item['id'])}/zip"
            with archive.open("wb") as out:
                result = subprocess.run([gh, "api", "--hostname", "github.com", route], stdout=out)
            if result.returncode:
                archive.unlink()
        if not archive.exists():
            archive = browser_download(run_id, item, report, stop)
        if stop and stop.is_set():
            raise ValueError("Setup cancelled.")
        report("Checking and installing IKE…")
        return install(archive, target, item.get("digest"))
