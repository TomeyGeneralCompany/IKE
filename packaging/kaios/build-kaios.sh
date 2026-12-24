#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p ../../artifacts

python3 - <<'EOF'
import zipfile
from pathlib import Path

root = Path(".")
artifacts = Path("../../artifacts")

common_files = [
    "index.html",
    "app.css",
    "app.js",
    "symbolic-engine.js",
    "pocket-vault.js",
    "micro-brain.js",
    "vault/catalog_500.js",
    "vault/shard_economics.js",
    "vault/shard_theology.js",
    "vault/shard_philosophy.js",
    "vault/shard_mathematics.js",
    "vault/shard_physics.js",
    "icons/icon_56.png",
    "icons/icon_112.png",
    "icons/icon_128.png",
    "icons/icon_512.png",
]

z25 = artifacts / "IKE-Pocket-KaiOS-v2.5.zip"
with zipfile.ZipFile(z25, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    zf.write(root / "manifest.webapp", "manifest.webapp")
    for f in common_files:
        zf.write(root / f, f)

z30 = artifacts / "IKE-Pocket-KaiOS-v3.0.zip"
with zipfile.ZipFile(z30, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    zf.write(root / "manifest.webmanifest", "manifest.webmanifest")
    for f in common_files:
        zf.write(root / f, f)

print(f"Built {z25} ({z25.stat().st_size:,} bytes)")
print(f"Built {z30} ({z30.stat().st_size:,} bytes)")
EOF
