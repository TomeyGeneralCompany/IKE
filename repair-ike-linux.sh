#!/usr/bin/env bash
set -euo pipefail
install_dir="$HOME/Applications/IKE"
mkdir -p "$install_dir"
cd "$install_dir"
stage=$(mktemp -d "$install_dir/.stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
url=https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-desktop-v2-reasoning-70f9b32
(
  cd "$stage"
  curl --retry 3 -fL "$url/IKE-Linux.tar.gz" -o IKE-Linux.tar.gz
  curl --retry 3 -fsSL "$url/SHA256SUMS.txt" | grep -E '^[0-9a-f]{64}  IKE-Linux.tar.gz$' | sha256sum -c -
  tar -xzf IKE-Linux.tar.gz
  test -x IKE/IKE
)
backup="$install_dir/previous-$(date +%s)-$$"
if [[ -e IKE ]]; then
  mv -- IKE "$backup"
  echo "Previous application kept at $backup"
fi
if ! mv -- "$stage/IKE" IKE; then
  if [[ -d "$backup" ]]; then mv -- "$backup" IKE; fi
  exit 1
fi
mkdir -p "$HOME/.local/share/applications"
cat > "$HOME/.local/share/applications/ike.desktop" <<EOF
[Desktop Entry]
Name=IKE
Exec="$install_dir/IKE/IKE"
Type=Application
Terminal=false
Categories=Utility;
Icon=applications-science
EOF
chmod +x "$HOME/.local/share/applications/ike.desktop"
echo "Starting IKE. Keep this terminal open for diagnostics."
"$install_dir/IKE/IKE" --int8 2>&1 | tee -a "$install_dir/ike.log"
