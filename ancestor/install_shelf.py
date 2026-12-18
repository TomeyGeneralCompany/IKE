"""Install the same pinned reference pack used in GitHub chat and desktop builds."""
from hashlib import sha256
from pathlib import Path
import shutil
import ssl
import time
from urllib.request import urlopen


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

ROOT=Path(__file__).parent/"books"
BASE="https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-sources-50047347620/"
HASHES={
    "owner.pt":"addc24ec700f409fd1f3fe2c3868dc92f50a5aa0628728032b7779cf0c6698bb",
    "sources.db":"0f74352b78d6ab2ef9d68e0af094b6561cd0f14f2e052cc5beae975e3ef2c1f5",
    "router.pt":"a3d6829aa36847995d7b06390262ded3d76b57104643c04a825519d35fdece7b",
}


def install_editions():
    import gzip
    from tempfile import TemporaryDirectory
    url="https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-library-50295498043/editions.db.gz"
    digest="47d5ebb584d22d4b7a071fb8b918ab154430c2e0350771bd502f6177cab8a72c"
    dest=ROOT/"editions.db"
    stamp=ROOT/"editions.sha256"
    def checksum(path):
        h=sha256()
        with path.open("rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""):
                h.update(block)
        return h.hexdigest()
    if dest.is_file() and stamp.is_file() and stamp.read_text()==digest+" "+checksum(dest):
        return
    with TemporaryDirectory(dir=ROOT) as tmp:
        archive=Path(tmp)/"editions.gz"
        expanded=Path(tmp)/dest.name
        for attempt in range(3):
            try:
                with urlopen(url,timeout=120,context=_ssl_context()) as incoming,archive.open("wb") as out:
                    shutil.copyfileobj(incoming,out)
                if checksum(archive)!=digest:
                    raise OSError("Historical library checksum mismatch")
                break
            except OSError:
                if attempt==2: raise
                time.sleep(2**attempt)
        with gzip.open(archive) as data,expanded.open("wb") as out:
            shutil.copyfileobj(data,out)
        expanded.replace(dest)
        stamp.write_text(digest+" "+checksum(dest))


def install():
    ROOT.mkdir(exist_ok=True)
    install_editions()
    for filename,expected in HASHES.items():
        dest=ROOT/filename
        if dest.exists() and sha256(dest.read_bytes()).hexdigest()==expected:
            continue
        tmp=dest.with_suffix(".part")
        for attempt in range(3):
            try:
                with urlopen(BASE+filename,timeout=60,context=_ssl_context()) as incoming,tmp.open("wb") as out:
                    shutil.copyfileobj(incoming,out)
                if sha256(tmp.read_bytes()).hexdigest()!=expected:
                    raise ValueError("Checksum mismatch for "+filename)
                tmp.replace(dest)
                break
            except OSError:
                if attempt==2:
                    raise
                time.sleep(2**attempt)
            finally:
                tmp.unlink(missing_ok=True)


if __name__=="__main__":
    install()
