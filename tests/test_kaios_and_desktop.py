"""Tests for desktop auto-GGUF/controller integration and 100% offline IKE Pocket KaiOS builds."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile

from ancestor.gguf_backend import LlamaCppRuntime
from ancestor.live_controller import LiveController
import talk_to_ike


ROOT = Path(__file__).resolve().parent.parent
KAIOS_DIR = ROOT / "packaging" / "kaios"
SHARD_FILES = (
    "vault/catalog_500.js",
    "vault/shard_economics.js",
    "vault/shard_theology.js",
    "vault/shard_philosophy.js",
    "vault/shard_mathematics.js",
    "vault/shard_physics.js",
)


class TestDesktopAutoGGUF(unittest.TestCase):
    def test_talk_to_ike_find_model_detects_gguf_and_ike(self):
        with tempfile.TemporaryDirectory(prefix="ike-find-") as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            ike_f = root / "models" / "sovereign.ike"
            ike_f.write_bytes(b"ike")
            self.assertEqual(talk_to_ike.find_model(None, root=root), ike_f)
            gguf_f = root / "models" / "sovereign-q4.gguf"
            gguf_f.write_bytes(b"GGUF")
            # Prefers 4-bit GGUF when present
            self.assertEqual(talk_to_ike.find_model(None, root=root), gguf_f)
            self.assertEqual(talk_to_ike.find_model(str(ike_f), root=root), ike_f)

    def test_llamacpp_runtime_stream_routes_through_live_controller(self):
        with tempfile.TemporaryDirectory(prefix="ike-gguf-ctrl-") as tmp:
            ctrl = LiveController.startup(home=Path(tmp))
            ctrl.canon_vault.ingest_text(
                "CANON-ECON-001",
                "Carl Menger proved subjective marginal valuation determines economic exchange prices.",
            )
            seen_prompts = []

            def fake_runner(prompt: str, max_tokens: int, temp: float, stops: list[str]) -> str:
                seen_prompts.append(prompt)
                return "Carl Menger grounded value theory in subjective marginal valuation."

            rt = LlamaCppRuntime(
                Path(tmp) / "dummy.gguf",
                controller=ctrl,
                inject_runner=fake_runner,
            )
            # Slash command handled deterministically by controller
            chunks, stats = rt.stream("/prove kin_of(ike, tomey_family)")
            proof = "".join(chunks)
            self.assertIn("Derived from the supplied facts and rules.", proof)
            self.assertEqual(stats["category"], "symbolic")

            # Normal question gets Canon Vault grounding + flows through injected GGUF runner
            chunks2, _ = rt.stream("How did Carl Menger explain subjective marginal valuation?")
            reply2 = "".join(chunks2)
            self.assertTrue(reply2)
            self.assertTrue(
                any("IKE 500-Work Canon Vault" in p and "CANON-ECON-001" in p for p in seen_prompts)
            )


class TestKaiOSPocketPackage(unittest.TestCase):
    def test_kaios_airgapped_manifests_and_gecko48_compatibility(self):
        m25 = json.loads((KAIOS_DIR / "manifest.webapp").read_text(encoding="utf-8"))
        m30 = json.loads((KAIOS_DIR / "manifest.webmanifest").read_text(encoding="utf-8"))
        self.assertEqual(m25["name"], "IKE Pocket")
        self.assertEqual(m25["launch_path"], "/index.html")
        self.assertEqual(m25["type"], "web")
        self.assertEqual(m25["permissions"], {})
        self.assertIn("connect-src 'none'", m25.get("csp", ""))
        self.assertEqual(m30["name"], "IKE Pocket")
        self.assertEqual(m30["start_url"], "/index.html")
        self.assertEqual(m30.get("permissions", {}), {})
        self.assertEqual(m30.get("b2g_features", {}).get("permissions", {}), {})

        for fname in ("symbolic-engine.js", "pocket-vault.js", "micro-brain.js", "app.js", "index.html"):
            code = (KAIOS_DIR / fname).read_text(encoding="utf-8")
            for forbidden in ("XMLHttpRequest", "fetch(", "queryHomeBridge", "Home LAN", "zaya_bridge"):
                self.assertNotIn(forbidden, code, f"{fname} must remain 100% air-gapped (found {forbidden})")
            if fname.endswith(".js"):
                self.assertNotIn("async ", code, f"{fname} must stay KaiOS 2.5 / Gecko 48 compatible (no async)")
                self.assertNotIn("?.", code, f"{fname} must stay Gecko 48 compatible (no optional chaining)")
                self.assertNotIn("??", code, f"{fname} must stay Gecko 48 compatible (no nullish coalescing)")
                self.assertNotIn("(?<=", code, f"{fname} must stay Gecko 48 compatible (no lookbehind)")
                self.assertNotIn("(?<!", code, f"{fname} must stay Gecko 48 compatible (no negative lookbehind)")

    def test_build_kaios_script_produces_valid_airgapped_v25_and_v30_zips(self):
        proc = subprocess.run(
            ["bash", str(KAIOS_DIR / "build-kaios.sh")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        z25 = ROOT / "artifacts" / "IKE-Pocket-KaiOS-v2.5.zip"
        z30 = ROOT / "artifacts" / "IKE-Pocket-KaiOS-v3.0.zip"
        self.assertTrue(z25.is_file())
        self.assertTrue(z30.is_file())

        with zipfile.ZipFile(z25) as zf:
            names = set(zf.namelist())
            self.assertIn("manifest.webapp", names)
            self.assertIn("symbolic-engine.js", names)
            self.assertIn("pocket-vault.js", names)
            self.assertIn("micro-brain.js", names)
            for shard in SHARD_FILES:
                self.assertIn(shard, names, f"Missing {shard} in KaiOS v2.5 zip")

        with zipfile.ZipFile(z30) as zf:
            names = set(zf.namelist())
            self.assertIn("manifest.webmanifest", names)
            self.assertIn("pocket-vault.js", names)
            for shard in SHARD_FILES:
                self.assertIn(shard, names, f"Missing {shard} in KaiOS v3.0 zip")

    def test_kaios_js_engine_end_to_end_via_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available in container")

        script = r"""
        const fs = require('fs');
        const path = require('path');
        const dir = process.argv[1];
        global.window = global;
        global.IKE_VAULT_SHARDS = {};

        // Load 500-work catalog + all 5 category passage shards
        const shards = [
          'vault/catalog_500.js',
          'vault/shard_economics.js',
          'vault/shard_theology.js',
          'vault/shard_philosophy.js',
          'vault/shard_mathematics.js',
          'vault/shard_physics.js',
        ];
        for (const s of shards) {
          eval(fs.readFileSync(path.join(dir, s), 'utf8'));
        }

        const symMod = require(path.join(dir, 'symbolic-engine.js'));
        const vaultMod = require(path.join(dir, 'pocket-vault.js'));
        const brainMod = require(path.join(dir, 'micro-brain.js'));
        global.IKESymbolic = symMod;

        const kb = new symMod.SymbolicBrain(null);
        const p1 = kb.prove('kin_of(ike, tomey_family)');
        if (!p1.supported) throw new Error('Expected foundational kinship proof');

        // Teach a new family member and verify Datalog rule deduces kin_of(ike, david_tomey)
        const tRes = kb.teach('David Tomey is family of owner');
        if (!tRes.ok) throw new Error('Failed to teach English kinship fact: ' + tRes.message);
        const p2 = kb.prove('kin_of(ike, david_tomey)');
        if (!p2.supported) throw new Error('Expected Datalog rule deduction for david_tomey');

        const vault = new vaultMod.PocketVault(global.IKE_CATALOG_500, global.IKE_VAULT_SHARDS);
        const st = vault.stats();
        if (st.totalWorks !== 500 || st.indexedWorks < 400 || st.passageCount < 16000) {
          throw new Error('Unexpected deep vault stats: ' + JSON.stringify(st));
        }

        const brain = new brainMod.PocketBrain(kb, vault, new brainMod.PocketMemory(null));

        // 1. Axioms & kinship
        const ax = brain.answer('Who is your kin and what are your principles?');
        if (!ax.text.includes('honor God') || !ax.text.includes('Tomey')) {
          throw new Error('Missing axioms/kinship in response: ' + ax.text);
        }

        // 2. Formal propositional logic (valid modus tollens chain)
        const log1 = brain.answer('C -> M; M -> P; not P; therefore not C');
        if (!log1.text.toLowerCase().includes('supported') || !log1.text.toLowerCase().includes('valid')) {
          throw new Error('Expected valid propositional proof: ' + log1.text);
        }

        // 3. Formal propositional logic (affirming the consequent -> counterexample)
        const log2 = brain.answer('A only if B; B; therefore A');
        if (!log2.text.toLowerCase().includes('underdetermined') || !log2.text.toLowerCase().includes('counterexample')) {
          throw new Error('Expected counterexample for affirming consequent: ' + log2.text);
        }

        // 4. Categorical syllogism
        const syl = brain.answer('All men are mortal; Socrates is a man; therefore Socrates is mortal');
        if (!syl.text.toLowerCase().includes('supported') && !syl.text.toLowerCase().includes('valid')) {
          throw new Error('Expected valid syllogism proof: ' + syl.text);
        }

        // 5. Math
        const m = brain.answer('/calc (17 * 24) + 9');
        if (!m.text.includes('417')) throw new Error('Bad math result: ' + m.text);

        // 6. Deep Canon Vault synthesis + multi-turn follow-up ("more")
        const econ = brain.answer('What does Mises say about human action and economics?');
        if (!econ.text.includes('CANON-')) throw new Error('Expected Canon Vault citation: ' + econ.text);
        const more = brain.answer('more');
        if (!more.text.includes('CANON-')) throw new Error('Expected follow-up passages on "more": ' + more.text);

        // 7. Comparison synthesis
        const cmp = brain.answer('Compare Calvin and Aquinas on faith');
        if (!cmp.text.includes('Calvin') || !cmp.text.includes('Aquinas')) {
          throw new Error('Expected both Calvin and Aquinas in comparison: ' + cmp.text);
        }

        // 8. Pure-JS Q8 & RMSNorm transformer math kernel
        const x = new Float32Array([1.0, -2.0, 3.0, -4.0]);
        const w = new Float32Array([1.0, 1.0, 1.0, 1.0]);
        const normOut = new Float32Array(4);
        brainMod.kernel.rmsNorm(normOut, x, w, 4);
        if (!isFinite(normOut[0]) || Math.abs(normOut[0]) < 0.1) throw new Error('rmsNorm failed');
        const qOut = new Float32Array(2);
        const qW = new Int8Array([2, 2, 2, 2, -1, -1, -1, -1]);
        const scales = new Float32Array([0.5, 1.0]);
        brainMod.kernel.matmulQ8(qOut, x, qW, scales, 4, 4, 2);
        if (Math.abs(qOut[0] - (-2.0)) > 1e-4 || Math.abs(qOut[1] - 2.0) > 1e-4) {
          throw new Error('matmulQ8 mismatch: ' + Array.from(qOut));
        }

        console.log('NODE_KAIOS_OK', st.indexedWorks, st.totalWorks, st.passageCount);
        """
        proc = subprocess.run(
            [node, "-e", script, str(KAIOS_DIR)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("NODE_KAIOS_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
