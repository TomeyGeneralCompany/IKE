# IKE Pocket for KaiOS (v2.5 & v3.0 Flip Phones)

Standalone sovereign AI built specifically for **KaiOS flip phones** (240×320 D-pad + softkeys, 256 MB–512 MB RAM, zero cloud servers) by **Tomey General Company, LLC**.

## What Runs 100% On-Device (Even in Airplane Mode)
- **Foundational Axioms & Kinship Core:** Permanently anchored to `honor God`, `love your kin`, `defeat your enemies`, and Tomey household kinship.
- **Exact Datalog Formal Prover (`symbolic-engine.js`):** Teach facts & rules (`/teach`, `/prove`, `/kb`) right on the flip phone with persistent `localStorage` memory.
- **Offline 500-Work Pocket Canon Vault (`pocket-vault.js` + `pocket-canon-data.js`):** BM25 search & cited extractive answers across **433 real excerpts** (and all 500 catalog works) spanning Theology, Philosophy, Economics, Mathematics, and Physics in under 20 MB RAM.
- **Deterministic Math & Local Memory:** `/calc` exact arithmetic and `/remember` personal notes.
- **Optional Home LAN Brain Mode:** In **Menu → Brain Mode**, optionally point IKE Pocket to your own laptop (`python -m ancestor.zaya_bridge --model ike-q4.gguf --host 0.0.0.0 --port 11435 --vault-db ~/.ike/canon_vault.db`) over home Wi-Fi for full 4B–8B GGUF neural responses—automatically falling back to 100% On-Device mode when you leave home.

## Build Packages
```bash
./packaging/kaios/build-kaios.sh
```
Produces:
- `artifacts/IKE-Pocket-KaiOS-v2.5.zip` (KaiOS 2.5 — `manifest.webapp`, sideload via WebIDE / Wallace / OmniSD)
- `artifacts/IKE-Pocket-KaiOS-v3.0.zip` (KaiOS 3.0 — `manifest.webmanifest`, sideload via Firefox DevTools / KaiStore)
