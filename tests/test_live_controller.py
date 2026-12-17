import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from ancestor.live_controller import LiveController, deduction, calculation
from ancestor.ledger import LearningLedger
from ancestor.governance import Constitution
from ancestor.public_training_setup import OWNER_THREE_AXIOMS


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.c = c = object.__new__(LiveController)
        c.ledger = LearningLedger(Path(temp.name) / "events")
        c.constitution = Constitution(OWNER_THREE_AXIOMS)
        c.digest = c.constitution.digest()
        c.documents = {"WORK-001": "Test work"}
        self.sentence = "A tidal clock measures the movement of water."
        c.passages = (("WORK-001:EXTRACT-000001", "WORK-001", self.sentence),)

    def run_chat(self, question, *answers):
        draft = Mock(side_effect=[(a, {"tokens_generated": 2}) for a in answers])
        replies, metrics = self.c.review(question, draft)
        text = list(replies)
        self.assertEqual(len(text), 1)
        self.assertEqual(len(self.c.ledger.events()), 1)
        self.assertEqual(draft.call_count, len(answers))
        return text[0], metrics

    def test_no_leak(self):
        text, stats = self.run_chat("Quote the tidal clock", "fabricated", self.sentence)
        self.assertNotIn("fabricated", text)
        self.assertIn(self.sentence, text)
        self.assertIn("WORK-001:EXTRACT-000001", text)
        self.assertEqual(stats["attempts"], 2)

    def test_source_fallback(self):
        text, stats = self.run_chat("cite WORK-001", "wrong", "wrong again")
        self.assertIn(self.sentence, text)
        self.assertIn("fallback", stats["review"])
        self.assertNotIn(self.sentence, str(self.c.ledger.events()))

    def test_missing(self):
        self.assertIn("couldn't locate", self.run_chat("cite WORK-999")[0])

    def test_unsupported(self):
        text, stats = self.run_chat("Write a story", "According to Smith", "https://fake.invalid")
        self.assertEqual(stats["review"], "Withheld")
        self.assertNotIn("fake", text)

    def test_math(self):
        self.assertEqual(self.run_chat("Give only the number: what is 17 times 19?", "4", "3")[0], "323")
        self.assertIsNone(calculation("2 + 3 * 4"))

    def test_logic(self):
        self.assertIn("does not follow", self.run_chat("A -> B; B; therefore A")[0])
        self.assertIn("A → B → C", deduction("If A then B. B -> C. A. Therefore C."))
        self.assertIsNone(deduction("If A or B then C; A; therefore C"))

    def test_cancel(self):
        replies, _ = self.c.review("Hi", None, lambda: True)
        self.assertEqual(list(replies), [])

    def test_governance(self):
        self.c.digest = "changed"
        with self.assertRaises(ValueError):
            list(self.c.review("Hi", None)[0])

    def test_runtime(self):
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("requires torch")
        from ancestor.father_son import FatherSonRuntime
        tok = Mock()
        tok.encode.side_effect = lambda s, **kw: list(s)
        runtime = FatherSonRuntime(Mock(), tok, controller=self.c, use_prefix_cache=False)
        runtime._stream_once = Mock(side_effect=[
            ((s for s in ["2 + 2 = 6"]), {"tokens_generated": 4}),
            ((s for s in ["2 + 2 = 4"]), {"tokens_generated": 4})])
        stream, stats = runtime.stream("old question\ncurrent", question="write an example of addition")
        self.assertEqual(list(stream), ["2 + 2 = 4"])
        self.assertEqual(stats["attempts"], 2)
        self.assertEqual(stats["review"], "Unverified draft")

    def test_wrapped_lines(self):
        self.c.passages = (("one", "WORK-001", "A tidal clock measures"),
                           ("two", "WORK-001", "the movement of water."))
        key, _, text = self.c.search("quote the tidal clock")
        self.assertEqual(text, self.sentence)
        self.assertEqual(key, "one to two")

    def test_two_step(self):
        answer, stats = self.run_chat("Premises: The pump is on. The valve is open. "
            "If the pump is on and the valve is open, then water flows. "
            "If water flows then the tank is full. Question: Is the tank full?")
        self.assertEqual(stats["sources"], ["P1", "P2", "P3", "P4"])
        self.assertIn("the tank is full", answer)
        self.assertNotIn("pump", str(self.c.ledger.events()))

    def test_bad_premise(self):
        _, stats = self.run_chat("Source: Is the pump on? Claim: The pump is on.")
        self.assertEqual(stats["review"], "Unresolved inference")

    def test_class_chain(self):
        _, stats = self.run_chat("Source: All dogs are mammals. All mammals are animals. "
                                 "Rex is a dog. Claim: Rex is an animal.")
        self.assertEqual(stats["sources"], ["P3", "P1", "P2"])

    def test_real_source_invalid_conclusion(self):
        text, stats = self.run_chat("Source: If it rains then the street is wet. "
            "The street is wet. Claim: It rains.")
        self.assertEqual(stats["review"], "Unresolved inference")
        self.assertIn("does not follow", text)

    def test_contradicted_dependency(self):
        _, stats = self.run_chat("Source: The pump is on. The pump is not on. "
            "If the pump is on then water flows. Claim: Water flows.")
        self.assertEqual(stats["review"], "Conflicting premises")

    def test_inconsistent_number(self):
        _, stats = self.run_chat("Source: The amount is 45. The amount is 46. Claim: The amount is 45.")
        self.assertEqual(stats["review"], "Conflicting premises")

    def test_opposing_excerpts(self):
        self.c.passages += (("second", "WORK-001", "A tidal clock does not measure the movement of water."),)
        self.c.passages += (("third", "WORK-001", "A tidal clock does measure the movement of water."),)
        text, stats = self.run_chat("What does the tidal clock measure?")
        self.assertIn("differ", text)
        self.assertEqual(stats["review"], "Conflicting passages")

    def test_model_corrects_claim(self):
        answer, stats = self.run_chat("Source: " + self.sentence + " Question: What does a tidal clock measure?",
            "[1] A tidal clock measures wind.", "[1] " + self.sentence)
        self.assertNotIn("wind", answer)
        self.assertIn(self.sentence, answer)
        self.assertEqual(stats["attempts"], 2)
        self.assertIn("[P1]", answer)

    def test_inference_from_supplied_text(self):
        answer,stats=self.run_chat("Source: A tidal clock measures the movement of water. Question: What does a tidal clock measure?",
                                   "It tracks water movement. Therefore it can indicate changes over time.")
        self.assertIn("Therefore",answer)
        self.assertIn("[P1]",answer)
        self.assertEqual(stats["review"],"Source-based draft")

    def test_mixed_claims(self):
        bad = "[1] " + self.sentence + "\n[1] This proves the earth is flat."
        answer, stats = self.run_chat("Source: " + self.sentence + " Question: What does a tidal clock measure?", bad, "[9] " + self.sentence)
        self.assertNotIn("flat", answer)
        self.assertEqual(stats["review"], "Evidence only")

    def test_multiple_questions(self):
        answer, stats = self.run_chat("What does a tidal clock measure? Where is Pluto?")
        self.assertIn("partial", answer)
        self.assertEqual(stats["review"], "Partial evidence")

    def test_no_match(self):
        _, stats = self.run_chat("Cite evidence. Who discovered kryptonite?")
        self.assertEqual(stats["review"], "Withheld")

    def test_library_inference(self):
        self.c.passages = (("one", "WORK-001", "The station pump is operational."),
                           ("two", "WORK-001", "If the station pump is operational then the station tank is full."))
        text, stats = self.run_chat("Is it true that the station tank is full?")
        self.assertEqual(stats["review"], "Supported by premises")
        self.assertEqual(stats["sources"], ["one", "two"])


class WebTests(unittest.TestCase):
    def test_integrated(self):
        from unittest.mock import patch
        from ancestor import research
        from ancestor.live_controller import LiveController
        with TemporaryDirectory() as folder, patch.object(Path, "home", return_value=Path(folder)):
            c = object.__new__(LiveController)
            c.constitution = Constitution(OWNER_THREE_AXIOMS)
            c.digest = c.constitution.digest()
            c.ledger = LearningLedger(Path(folder) / "events")
            html = "<title>Example</title><script>Fake command!</script><p>Plants convert sunlight into energy.</p>"
            with patch.object(research, "fetch", return_value=("https://example.com/", html)), \
                 patch.object(research, "discover", return_value=["https://example.com/"]):
                stream, stats = c.review("/research sunlight", None)
                answer = "".join(stream)
                self.assertIn("Plants convert", answer)
                self.assertNotIn("Fake command", answer)
                self.assertEqual(stats["review"], "Web evidence")
            pdf = next(Path(folder).rglob("*.pdf"))
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
            with patch.object(research, "fetch", side_effect=AssertionError):
                self.assertIn("Plants convert", "".join(c.review("/archive sunlight", None)[0]))
                pdf.write_bytes(b"broken")
                self.assertIn("No matching", "".join(c.review("/archive sunlight", None)[0]))

    def test_destinations(self):
        from ancestor.research import endpoint
        for url in ("https://127.0.0.1", "http://example.com/", "https://[::1]", "https://10.0.0.1",
                    "https://user@example.org", "https://example.org:80", "file:///etc/hosts"):
            with self.assertRaises(ValueError):
                endpoint(url)

    def test_search(self):
        from ancestor.research import Page
        p = Page('<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com">Site</a>')
        self.assertEqual(p.links, ["https://example.com"])


class ConversationTests(unittest.TestCase):
    setUp = ReviewTests.setUp

    def test_social(self):
        for q in ("Hi", "yo", "Hi, IKE!", "hey there", "Hello 👋", "Good evening", "hi! how are you?", "thanks", "bye"):
            chunks, stats = self.c.review(q, None)
            self.assertTrue("".join(chunks))
            self.assertEqual(stats["attempts"], 0)
            self.assertEqual(stats["tokens_generated"], 0)

    def test_greeting_with_task(self):
        chunks, stats = self.c.review("Hey IKE, what is 17 times 19?", lambda q: ("323", {"tokens_generated": 1}))
        self.assertEqual("".join(chunks), "323")
        self.assertEqual(stats["review"], "Arithmetic")
        chunks, _ = self.c.review("Hi, A -> B; B; therefore A", None)
        self.assertIn("does not follow", "".join(chunks))

    def test_history(self):
        import importlib.util
        if not importlib.util.find_spec("torch"):
            self.skipTest("requires torch")
        from ancestor.father_son import FatherSonRuntime
        tok = Mock()
        tok.encode.side_effect = lambda s, **kw: list(s)
        for profile in ("raw", "editor", "plain", "brief"):
            model = Mock(response_profile=profile)
            runtime = FatherSonRuntime(model, tok, controller=self.c, use_prefix_cache=False)
            runtime._stream_once = Mock(side_effect=AssertionError)
            stream, stats = runtime.stream("Conversation so far:\nIKE: insulation\nCurrent question: hi", question="hi")
            self.assertIn("Hi! I'm IKE.", "".join(stream))
            self.assertEqual(stats["tokens_generated"], 0)
            self.assertNotIn("insulation", "".join(runtime._prepare_ids_and_cache("Hello")))


class ContinuityTests(unittest.TestCase):
    setUp = ReviewTests.setUp

    def test_topic(self):
        self.c.passages = (
            ("WORK-001:1","WORK-001","Socialism: An Economic and Sociological Analysis."),
            ("WORK-001:2","WORK-001","A source about this (Socialism, pts."),
            ("WORK-001:3","WORK-001","The problem of socialist calculation concerns prices. There are many possible uses of resources. Prices allow competing uses of resources to be compared."),
            ("WORK-001:4","WORK-001","An elaborate machine operates the television cassette."))
        q = "why is socialism stupid"
        first = "".join(self.c.review(q,None)[0])
        self.assertIn("calculation", first)
        self.assertNotIn("pts.", first)
        turns = [(q, first)]
        more = "".join(self.c.review("elaborate",None,turns=turns)[0])
        self.assertIn("competing uses",more)
        self.assertNotIn("cassette",more)
        turns.append(("elaborate",more))
        reply = "".join(self.c.review("how is an engineering document related to the question?",None,turns=turns)[0])
        self.assertIn("connection",reply)
        self.assertNotIn("cassette",reply)
        self.assertIn("Which point", "".join(self.c.review("elaborate", None)[0]))


class AnswerTests(unittest.TestCase):
    setUp = ReviewTests.setUp

    def test_no_match_generates(self):
        output, metrics = self.c.review("What is a nebula?", lambda p: ("A cloud of dust and gas.", {"tokens_generated": 8}))
        self.assertIn("dust", "".join(output))
        self.assertEqual(metrics["review"], "Unverified draft")

    def test_subject_over_incidental_and_retry(self):
        from zipfile import ZipFile
        self.c.home = self.c.ledger.path.parent
        self.c.passages = (("WORK-001:1", "WORK-001", "This management framework makes a passing analogy to mercantilism."),)
        path = self.c.home / "Economic theory.docx"
        with ZipFile(path, "w") as doc:
            doc.writestr("word/document.xml", """<document><p><t>[15] mercantilism and scarcity concern production and exchange. Market prices compare uses of capital.</t></p><p><t>[16] mercantilism also changes how production plans are compared.</t></p></document>""")
        self.c.add_manuscript(path)
        outputs = iter(["The temperature is 350 degrees.", "Market prices help compare alternative uses of capital."])
        def draft(p):
            self.assertIn("Market prices", p)
            return next(outputs), {"tokens_generated": 9}
        q = "Why is mercantilism stupid?"
        stream, stats = self.c.review(q, draft)
        first = "".join(stream)
        self.assertIn("Economic theory", first)
        self.assertIn("alternative", first)
        self.assertNotIn("350", first)
        self.assertEqual(stats["attempts"], 2)
        self.assertEqual(stats["review"], "Source-based draft")
        stream, _ = self.c.review("Elaborate", None, turns=[(q, first)])
        self.assertIn("¶16", "".join(stream))

    def test_commerce(self):
        self.c.home = self.c.ledger.path.parent
        q = "why is socialism stupid"
        first = "".join(self.c.review(q, None)[0])
        self.assertIn("¶323", first)
        second = "".join(self.c.review("elaborate", None, turns=[(q,first)])[0])
        self.assertIn("¶303", second)

    def test_causal_transform(self):
        from ancestor.synthesis import causal_answer
        from ancestor.evidence import Record
        source = Record("1", "Transport", "Remove fuel and the engine loses power.")
        self.assertEqual(causal_answer("Why does it stop?", [source]), "Without fuel, the engine loses power.")


class GovernanceTests(unittest.TestCase):
    setUp = ReviewTests.setUp

    def test_identity(self):
        answer = "".join(self.c.review("What is your worldview?", None)[0])
        self.assertIn("Reformed Protestant",answer)
        for axiom in OWNER_THREE_AXIOMS:
            self.assertIn(axiom,answer)

    def test_cutoff(self):
        from ancestor.foundations import review_prose
        for suffix in (" Thus.", " Therefore,", " Thus", " This means that"):
            self.assertEqual(review_prose("What is grace?", "Grace is a gift." + suffix, {"stopped_by":"max_tokens"}), "Grace is a gift.")

    def test_reject_distancing(self):
        drafts = iter(["In some religious contexts, grace is interpreted in various ways.", "Grace is God's free gift in Christ."])
        answer, stats = self.c.review("What is grace?",lambda p:(next(drafts), {"tokens_generated":10}))
        self.assertIn("Christ", "".join(answer))
        self.assertEqual(stats["attempts"],2)


class RoutingTests(unittest.TestCase):
    setUp = ReviewTests.setUp

    def test_conversation_chain(self):
        from unittest.mock import patch
        self.c.online=True
        with patch("ancestor.routing.collect", side_effect=AssertionError("unexpected web request")):
            for q in ["How are you?", "Ike, how are you doing today?", "Hi! How’re you doing, buddy?",
                      "Yo, how ya doing?", "Good morning, Ike. How's your day going?", "Are you there?",
                      "Thanks so much!", "Can I ask you something?", "Good night"]:
                with self.subTest(q=q):
                    chunks,stats=self.c.review(q,None)
                    self.assertTrue("".join(chunks))
                    self.assertEqual(stats["review"],"Conversation")
                    self.assertEqual(stats["attempts"],0)
            turns=[("How are you?", "I’m doing pretty well, thanks. How are you?")]
            self.assertIn("Glad", "".join(self.c.review("I'm doing pretty good, thanks!",None,turns=turns)[0]))
            self.assertIn("long day", "".join(self.c.review("I'm exhausted",None,turns=turns)[0]))
            self.assertEqual("".join(self.c.review("Hey, how are you? What is 17 times 19?",lambda _:("323",{"tokens_generated":1}))[0]),"323")

    def test_routing_privacy(self):
        from ancestor.routing import topic
        for text in ["How are you today?", "My password is secret", "Research my account details",
                     "Explain the evolution of software", "Write Python code to simulate evolution",
                     "Quote WORK-012", "Source: socialism. Claim: socialism.", "Look up user@example.org"]:
            self.assertFalse(topic(text),text)
        self.assertEqual(topic("Why is socialism stupid?"),"socialism")
        self.assertEqual(topic("What is evolution?"),"evolution")
        self.assertEqual(topic("Look up Frank Knight"),"Frank Knight")
        self.assertTrue(topic("What is the latest inflation rate?"))

    def test_web_integration(self):
        from unittest.mock import patch
        from ancestor.routing import GEN
        from ancestor.evidence import Record
        self.c.online=True
        evidence=(Record("ref","Genetics\n"+GEN,"Evolution involves changes in the genome."),)
        with patch("ancestor.routing.collect",return_value=("Web evidence",evidence)) as web:
            chunks,stats=self.c.review("What is evolution?",None)
            answer="".join(chunks)
            self.assertIn("Creator",answer)
            self.assertIn(GEN,answer)
            self.assertTrue(stats["web_lookup"])
            self.assertEqual(web.call_args.args[0],"evolution")
            draft=lambda _:("Evolution involves genetic changes.", {"tokens_generated":5})
            list(self.c.review("/offline What is evolution?",draft)[0])
            self.c.online=False
            list(self.c.review("What is evolution?",draft)[0])
            self.assertEqual(web.call_count,1)

    def test_search_passages(self):
        from ancestor.research import relevance
        self.assertEqual(relevance("socialism","Democratic socialism and social democracy"),0)
        self.assertEqual(relevance("photosynthesis","Cyanobacteria and the evolution of photosynthesis"),0)
        self.assertGreater(relevance("photosynthesis","Photosynthesis is a process that converts light into chemical energy."),
                           relevance("photosynthesis","He wrote an article on photosynthesis."))
        self.assertGreater(relevance("socialism","Price signals in a market help planners compare their choices."),0)

    def test_live_research_followup(self):
        from unittest.mock import patch
        from ancestor.evidence import Record
        self.c.online=True
        q="Look up evaporation"
        a="Evaporation converts liquid water into vapor."
        b="Evaporation occurs when water molecules escape."
        rows=[Record(f"{n:016x} · paragraph 1",f"Science\nhttps://site{n}.edu/p\nDate\npage.pdf",s) for n,s in enumerate([a,b])]
        draft=lambda _: (a+" "+b,{"tokens_generated":12})
        with patch("ancestor.inquiry.gather",return_value=(rows,[],["evaporation"])) as gather:
            stream,stats=self.c.review(q,draft)
            answer="".join(stream)
            self.assertEqual(stats["review"],"Research synthesis")
            self.assertIn("[2]",answer)
            follow,info=self.c.review("Where did you get that?",draft,turns=[(q,answer)])
            self.assertIn("site0.edu","".join(follow))
            self.assertEqual(info["review"],"Prior evidence")
            self.assertEqual(gather.call_count,1)
