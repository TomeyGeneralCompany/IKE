"""Hermetic tests for IKE's 500-Work Categorized Canon Vault, Fetcher & FTS5 Engine."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from urllib.parse import urlparse
import zipfile

from ancestor.canon_vault import (
    CANON_CATEGORIES,
    CanonVault,
    chunk_text,
    extract_html_text_and_links,
    extract_text_from_epub_bytes,
    handle_vault_command,
    load_canon_catalog,
    resolve_source_candidates,
    strip_gutenberg_boilerplate,
)
from ancestor.library_catalog import canon_vault_summary, list_catalog, read_work
from ancestor.live_controller import LiveController
from ancestor.neuro_symbolic import SymbolicBrain
from ancestor.zaya_bridge import handle_ollama_chat


def _make_sample_epub(body_html: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr(
            "OEBPS/ch01.xhtml",
            f"<html><head><title>Sample</title><style>body{{color:black}}</style></head>"
            f"<body><nav>Menu</nav><article>{body_html}</article></body></html>",
        )
    return buf.getvalue()


class TestCanonCatalogIntegrity(unittest.TestCase):
    def test_bundled_catalog_has_500_unique_clean_works(self):
        works = load_canon_catalog()
        self.assertEqual(len(works), 500)
        by_cat = {}
        urls = set()
        ids = set()
        for w in works:
            by_cat[w["category"]] = by_cat.get(w["category"], 0) + 1
            urls.add(w["url"])
            ids.add(w["id"])
            parsed = urlparse(w["url"])
            self.assertIn(parsed.scheme, ("http", "https"))
            self.assertTrue(parsed.netloc)
            self.assertNotIn("google.com/search", w["url"].lower())
        self.assertEqual(set(by_cat.keys()), set(CANON_CATEGORIES))
        for cat in CANON_CATEGORIES:
            self.assertEqual(by_cat[cat], 100, f"Expected 100 works in {cat}")
        self.assertEqual(len(urls), 500)
        self.assertEqual(len(ids), 500)


class TestExtractionAndResolvers(unittest.TestCase):
    def test_resolve_source_candidates_for_all_major_hosts(self):
        gb = resolve_source_candidates("https://www.gutenberg.org/ebooks/3300")
        self.assertEqual(gb[0], ("gutenberg_txt", "https://www.gutenberg.org/cache/epub/3300/pg3300.txt"))

        arc = resolve_source_candidates("https://archive.org/details/humanaction00mise")
        self.assertEqual(arc[0], ("archive_meta", "https://archive.org/metadata/humanaction00mise"))

        arx = resolve_source_candidates("https://arxiv.org/abs/gr-qc/9712019")
        self.assertEqual(arx[0][0], "arxiv_html")
        self.assertEqual(arx[1][0], "arxiv_pdf")
        self.assertEqual(arx[2][0], "arxiv_abs")

        ccel = resolve_source_candidates("https://www.ccel.org/ccel/aquinas/summa.pdf")
        self.assertEqual(ccel[0][0], "direct_txt")
        self.assertTrue(any(k == "direct_pdf" for k, _ in ccel))

        mises = resolve_source_candidates("https://mises.org/library/book/principles-economics")
        self.assertEqual(mises[0][0], "html_discover")

    def test_strip_gutenberg_boilerplate(self):
        raw = (
            "Header text\n*** START OF THE PROJECT GUTENBERG EBOOK WEALTH OF NATIONS ***\n\n"
            "The greatest improvement in the productive powers of labour.\n\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK WEALTH OF NATIONS ***\nFooter legal"
        )
        cleaned = strip_gutenberg_boilerplate(raw)
        self.assertIn("productive powers of labour", cleaned)
        self.assertNotIn("Header text", cleaned)
        self.assertNotIn("Footer legal", cleaned)

    def test_html_and_epub_extraction_pure_stdlib(self):
        html = (
            "<html><head><script>alert(1)</script></head>"
            "<body><nav>Skip Nav</nav><p>Value is subjective and marginal.</p>"
            "<a href='book.epub'>Download EPUB</a></body></html>"
        )
        text, links = extract_html_text_and_links(html)
        self.assertIn("Value is subjective and marginal.", text)
        self.assertNotIn("Skip Nav", text)
        self.assertNotIn("alert", text)
        self.assertIn("book.epub", links)

        epub_bytes = _make_sample_epub(
            "<h1>Principles</h1><p>Economic goods derive their value from human wants and marginal utility.</p>"
        )
        epub_text = extract_text_from_epub_bytes(epub_bytes)
        self.assertIn("marginal utility", epub_text)
        self.assertNotIn("Menu", epub_text)

    def test_chunk_text_overlaps_cleanly(self):
        para = "Marginal utility governs exchange ratios in voluntary markets. " * 25
        chunks = chunk_text(para + "\n\n" + para, chunk_chars=500, overlap_chars=80)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(c) <= 750 for c in chunks))


class TestCanonVaultStoreAndFetcher(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="ike-vault-test-")
        self.home = Path(self._tmp.name)
        self.vault = CanonVault(self.home / "canon_vault.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_offline_catalog_sync_and_metadata_search(self):
        st = self.vault.stats()
        self.assertEqual(st["total_works"], 500)
        self.assertEqual(st["downloaded_works"], 0)
        self.assertEqual(st["pending_works"], 500)

        menger = self.vault.search_catalog("Carl Menger")
        self.assertTrue(any(w["work_id"] == "CANON-ECON-001" for w in menger))

        feynman = self.vault.search_catalog("Feynman", category="Physics")
        self.assertTrue(any("Feynman" in w["author"] for w in feynman))

    def test_ingest_bm25_search_category_filter_and_grounding(self):
        self.vault.ingest_text(
            "CANON-ECON-001",
            "Carl Menger explains that economic value does not exist outside the consciousness of economizing men. "
            "Marginal utility determines subjective valuation and market exchange prices across time.",
        )
        self.vault.ingest_text(
            "CANON-THEO-001",
            "Saint Augustine writes in Confessions that our hearts are restless until they rest in God, "
            "reflecting on grace, providence, and divine eternity.",
        )
        self.vault.ingest_text(
            "CANON-PHYS-001",
            "Richard Feynman describes conservation of energy, quantum electrodynamics, and least action "
            "as foundational symmetries governing physical mechanics.",
        )

        econ_hits = self.vault.search("subjective valuation marginal utility", category="Economics")
        self.assertTrue(econ_hits)
        self.assertEqual(econ_hits[0].work_id, "CANON-ECON-001")

        theo_only = self.vault.search("subjective valuation marginal utility", category="Theology")
        self.assertEqual(theo_only, [])

        grounding = self.vault.format_prompt_grounding("How does Menger explain subjective marginal utility?")
        self.assertIn("Relevant excerpts from IKE 500-Work Canon Vault:", grounding)
        self.assertIn("CANON-ECON-001", grounding)

        unrelated = self.vault.format_prompt_grounding("zzzzqwxxyy nonexistent token")
        self.assertEqual(unrelated, "")

        docs = self.vault.export_documents_for_knn(category="Economics")
        self.assertEqual(len(docs), 1)
        self.assertIn("CANON-ECON-001", docs[0][0])

    def test_ingest_local_epub_file(self):
        epub_path = self.home / "menger.epub"
        epub_path.write_bytes(
            _make_sample_epub(
                "<p>Goods of higher order derive their goods-character from complementary goods of lower order "
                "used to satisfy concrete human needs.</p>" * 4
            )
        )
        info = self.vault.ingest_local_file("CANON-ECON-001", epub_path)
        self.assertGreater(info["passages"], 0)
        hits = self.vault.search("goods of higher order")
        self.assertEqual(hits[0].work_id, "CANON-ECON-001")

    def test_hermetic_fetch_batch_gutenberg_archive_mises_and_resume(self):
        # Find one Gutenberg work, one Archive.org work, and one Mises work from the real 500 catalog
        all_works = self.vault.list_works(limit=500)
        gb_work = next(w for w in all_works if "gutenberg.org/ebooks/" in w["url"])
        arc_work = next(w for w in all_works if "archive.org/details/" in w["url"])
        mises_work = next(w for w in all_works if "mises.org/" in w["url"])

        sample_epub = _make_sample_epub(
            "<p>Praxeology studies purposeful human action, time preference, and capital accumulation in society.</p>" * 8
        )

        def fake_http(url: str, timeout: float):
            if "gutenberg.org/cache/epub/" in url:
                body = (
                    "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
                    + ("Division of labor increases productive output across voluntary markets.\n\n" * 12)
                    + "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***"
                )
                return body.encode("utf-8"), "text/plain; charset=utf-8", url
            if "archive.org/metadata/" in url:
                meta = {"files": [{"name": "book_djvu.txt"}]}
                return json.dumps(meta).encode("utf-8"), "application/json", url
            if "archive.org/download/" in url and url.endswith("_djvu.txt"):
                body = ("Historical treatise on natural law, constitutional order, and liberty.\n\n" * 15)
                return body.encode("utf-8"), "text/plain", url
            if "mises.org/" in url and not url.endswith(".epub"):
                html = "<html><body><h1>Book</h1><a href='/files/book.epub'>EPUB</a></body></html>"
                return html.encode("utf-8"), "text/html", url
            if url.endswith("/files/book.epub"):
                return sample_epub, "application/epub+zip", url
            raise RuntimeError(f"Unexpected URL in stub: {url}")

        res1 = self.vault.fetch_batch(
            work_ids=[gb_work["work_id"], arc_work["work_id"], mises_work["work_id"]],
            workers=2,
            delay_s=0.0,
            http_get=fake_http,
        )
        self.assertEqual(res1["downloaded"], 3)
        self.assertEqual(res1["failed"], 0)

        # Second run without force should skip all 3 already-downloaded works
        res2 = self.vault.fetch_batch(
            work_ids=[gb_work["work_id"], arc_work["work_id"], mises_work["work_id"]],
            workers=1,
            delay_s=0.0,
            http_get=fake_http,
        )
        self.assertEqual(res2["downloaded"], 0)
        self.assertEqual(res2["skipped"], 3)

    def test_binary_rejection_and_archive_fallback_on_403(self):
        from ancestor.canon_vault import is_clean_prose
        self.assertFalse(is_clean_prose("\ufffd\ufffd\ufffd" * 80))
        self.assertTrue(is_clean_prose("Purposeful human action employs scarce means to attain chosen ends. " * 3))

        def fake_403_then_archive(url: str, timeout: float):
            if "mises.org" in url:
                raise RuntimeError("HTTP Error 403: Forbidden")
            if "archive.org/advancedsearch.php" in url:
                return json.dumps({"response": {"docs": [{"identifier": "mises_open_copy"}]}}).encode(), "application/json", url
            if "archive.org/metadata/mises_open_copy" in url:
                meta = {"files": [
                    {"name": "locked_djvu.txt", "private": "true"},
                    {"name": "garbled.txt"},
                    {"name": "clean_djvu.txt"},
                ]}
                return json.dumps(meta).encode(), "application/json", url
            if url.endswith("/garbled.txt"):
                return b"\xff\xfe\x80\x90\x00\x01" * 200, "text/plain", url
            if url.endswith("/clean_djvu.txt"):
                body = ("Praxeology studies purposeful human action and subjective marginal utility.\n\n" * 15)
                return body.encode("utf-8"), "text/plain", url
            raise RuntimeError(f"Unexpected URL: {url}")

        res = self.vault.fetch_work("CANON-ECON-010", http_get=fake_403_then_archive)
        self.assertEqual(res["status"], "downloaded")
        self.assertGreater(res["passages"], 0)
        hits = self.vault.search("praxeology purposeful action", category="Economics")
        self.assertEqual(hits[0].work_id, "CANON-ECON-010")

    def test_pack_export_and_offline_hydration_roundtrip(self):
        self.vault.ingest_text(
            "CANON-ECON-001",
            "Carl Menger explains subjective marginal valuation and the structure of production across time." * 6,
        )
        self.vault.ingest_text(
            "CANON-THEO-001",
            "John Calvin examines providence, Scripture, and covenant grace in the Institutes." * 6,
        )
        packs_dir = self.home / "packs"
        exp = self.vault.export_packs(packs_dir)
        self.assertEqual(exp["works_exported"], 2)
        self.assertTrue((packs_dir / "economics.jsonl.gz").is_file())
        self.assertTrue((packs_dir / "theology.jsonl.gz").is_file())

        fresh = CanonVault(self.home / "hydrated.db", packs_dir=packs_dir, auto_hydrate=True)
        st = fresh.stats()
        self.assertEqual(st["downloaded_works"], 2)
        hits = fresh.search("subjective marginal valuation", category="Economics")
        self.assertEqual(hits[0].work_id, "CANON-ECON-001")

    def test_seed_symbolic_brain_preserves_kinship_axioms(self):
        brain = SymbolicBrain(self.home / "kb.db")
        seeded = self.vault.seed_symbolic_brain(brain, category="Economics")
        self.assertEqual(seeded["works_seeded"], 100)
        self.assertEqual(seeded["facts_added"], 300)
        # Verify owner kinship invariants remain intact alongside the canon
        self.assertTrue(brain.prove("kin_of(ike, tomey_family)")["supported"])
        self.assertTrue(brain.prove("extension_of(ike, owner)")["supported"])


class TestRuntimeIntegration(unittest.TestCase):
    def test_live_controller_vault_commands_and_prompt_grounding(self):
        with tempfile.TemporaryDirectory(prefix="ike-lc-vault-") as tmp:
            ctrl = LiveController.startup(home=Path(tmp))
            self.assertIsNotNone(getattr(ctrl, "canon_vault", None))
            ctrl.canon_vault.ingest_text(
                "CANON-ECON-001",
                "Carl Menger founded marginal utility theory showing that subjective valuation governs prices.",
            )

            chunks, st = ctrl.review("/vault-stats", draft=None)
            stats_reply = "".join(chunks)
            self.assertEqual(st["category"], "canon_vault")
            self.assertIn("1/500 downloaded", stats_reply)
            self.assertIn("Economics", stats_reply)

            chunks, _ = ctrl.review("/vault marginal utility", draft=None)
            search_reply = "".join(chunks)
            self.assertIn("CANON-ECON-001", search_reply)

            chunks, _ = ctrl.review("/vault-catalog Theology", draft=None)
            cat_reply = "".join(chunks)
            self.assertIn("CANON-THEO-001", cat_reply)

            seen_prompts = []
            def fake_draft(prompt: str):
                seen_prompts.append(prompt)
                return (
                    "Carl Menger established that subjective valuation determines marginal utility.",
                    {"tokens_generated": 12, "elapsed_s": 0.01},
                )

            chunks, _ = ctrl.review("How did Carl Menger define marginal utility?", draft=fake_draft)
            answer = "".join(chunks)
            self.assertTrue(answer)
            self.assertTrue(
                any("IKE 500-Work Canon Vault" in p and "CANON-ECON-001" in p for p in seen_prompts),
                f"Expected vault grounding in prompt, got: {seen_prompts}",
            )

    def test_library_catalog_exposes_canon_summary_without_breaking_tiers(self):
        summary = canon_vault_summary()
        self.assertEqual(summary["total_works"], 500)

        default_cat = list_catalog()
        self.assertEqual(default_cat["canon_vault_count"], 500)
        self.assertTrue(all(i["tier"] in ("primary", "secondary") for i in default_cat["items"]))

        full_cat = list_catalog(include_canon=True)
        canon_items = [i for i in full_cat["items"] if i["tier"] == "canon_vault"]
        self.assertEqual(len(canon_items), 500)

        work_view = read_work("CANON-ECON-001")
        self.assertIsNotNone(work_view)
        self.assertEqual(work_view["tier"], "canon_vault")
        self.assertEqual(work_view["category"], "Economics")

    def test_zaya_bridge_injects_vault_grounding_except_read_stage(self):
        with tempfile.TemporaryDirectory(prefix="ike-bridge-vault-") as tmp:
            vault = CanonVault(Path(tmp) / "canon_vault.db")
            vault.ingest_text(
                "CANON-PHYS-001",
                "Feynman explains the principle of least action in classical and quantum mechanics.",
            )
            seen = []

            class DummyRuntime:
                def __init__(self, v):
                    self.canon_vault = v
                def __call__(self, prompt: str) -> str:
                    seen.append(prompt)
                    return "Least action determines physical trajectories."

            rt = DummyRuntime(vault)
            handle_ollama_chat(
                rt,
                {"messages": [{"role": "user", "content": "Explain Feynman least action in mechanics."}]},
            )
            self.assertIn("IKE 500-Work Canon Vault", seen[-1])

            handle_ollama_chat(
                rt,
                {
                    "messages": [
                        {"role": "system", "content": "READ stage: extract exact quotes only."},
                        {"role": "user", "content": "Feynman least action"},
                    ]
                },
            )
            self.assertNotIn("IKE 500-Work Canon Vault", seen[-1])


if __name__ == "__main__":
    unittest.main()
