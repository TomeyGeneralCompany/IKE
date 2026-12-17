"""Install the same pinned reference pack used in GitHub chat and desktop builds."""
from hashlib import sha256
from pathlib import Path
import shutil
import time
from urllib.request import urlopen

ROOT=Path(__file__).parent/"books"
BASE="https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-sources-50047347620/"
HASHES={
    "owner.pt":"addc24ec700f409fd1f3fe2c3868dc92f50a5aa0628728032b7779cf0c6698bb",
    "sources.db":"0f74352b78d6ab2ef9d68e0af094b6561cd0f14f2e052cc5beae975e3ef2c1f5",
    "router.pt":"a3d6829aa36847995d7b06390262ded3d76b57104643c04a825519d35fdece7b",
}


def install():
    for filename,expected in HASHES.items():
        dest=ROOT/filename
        if dest.exists() and sha256(dest.read_bytes()).hexdigest()==expected:
            continue
        tmp=dest.with_suffix(".part")
        for attempt in range(3):
            try:
                with urlopen(BASE+filename,timeout=60) as incoming,tmp.open("wb") as out:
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
