"""End-to-end controller tests including a reproducible family of contrast cases."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import test_live_controller as fixtures
from ancestor import discourse as d, session, synthesis
from ancestor.evidence import Record
from ancestor.topic_memory import find


class ReasoningTests(unittest.TestCase):
    setUp = fixtures.ReviewTests.setUp

    def ask(self, q, turns):
        forbidden = Mock(side_effect=AssertionError("unexpected neural draft"))
        chunks, stats = self.c.review(q,forbidden,turns=turns)
        answer = "".join(chunks)
        forbidden.assert_not_called()
        self.assertFalse(stats["web_lookup"] or stats["attempts"])
        turns.append((q,answer))
        return answer,stats["review"]

    def test_proof_survives_save_resume_and_correction(self):
        turns=[]
        self.ask("Premise: If it rains then the street is wet.", turns)
        self.ask("Premise: It rains.", turns)
        self.ask("Thanks", turns)
        with tempfile.TemporaryDirectory() as path:
            file = Path(path)/"chat.json"
            session.save(file,turns)
            turns=session.load(file)
        answer,mode=self.ask("Claim: The street is wet.",turns)
        self.assertEqual(mode,"Supported by premises")
        self.assertIn("[T1.P1]",answer)
        self.assertIn("[T2.P1]",answer)
        self.ask("Dispute: It rains.", turns)
        self.assertEqual(self.ask("Does that still follow?",turns)[1],"Open question")
        state=self.ask("Show reasoning state",turns)[0]
        self.assertIn("Disputed — It rains",state)
        self.assertIn("Open questions — Claim",state)
        self.assertNotIn("street",str(self.c.ledger.events()))

    def test_chain_is_not_transitive_proof(self):
        turns=[]
        self.ask("Premise: Private property enables voluntary exchange.",turns)
        self.ask("Premise: Voluntary exchange produces market prices.",turns)
        answer,mode=self.ask("How does private property lead to market prices?",turns)
        self.assertEqual(mode,"Premise path")
        self.assertIn("T1.P1",answer)
        self.assertIn("T2.P1",answer)
        self.assertEqual(self.ask("Claim: Private property causes market prices.",turns)[1],"Open question")
        self.ask("Dispute: Voluntary exchange produces market prices.",turns)
        self.assertEqual(self.ask("Connect private property to market prices.",turns)[1],"Open question")

    def test_multiple_referents(self):
        turns=[]
        self.ask("North acquired Pine.",turns)
        self.assertIn("North",self.ask("Who bought it?",turns)[0])
        self.ask("South acquired Cedar.",turns)
        self.assertEqual(self.ask("Who bought it?",turns)[1],"Clarification")
        self.assertIn("South",self.ask("Who bought Cedar?",turns)[0])

    def test_no_self_evidence(self):
        state=d.resolve("Claim: North bought Pine.", [("Who did it?", "North bought Pine.")],lambda:False)
        self.assertIsNone(state)
        self.assertIsNone(d.parse("North might acquire Pine."))
        self.assertIsNone(d.parse("If North acquires Pine then profits rise."))

    def test_contradiction_and_reinstatement(self):
        turns=[]
        self.ask("Fact: North acquired Pine.", turns)
        self.ask("Fact: North did not buy Pine.",turns)
        self.assertEqual(self.ask("Did North acquire Pine?",turns)[1],"Conflicting premises")
        self.ask("Correction: North acquired Pine.",turns)
        self.assertEqual(self.ask("Did North acquire Pine?",turns)[1],"Supported by premises")
        self.assertIn("did not",self.ask("What changed?",turns)[0])

    def test_reversed_draft_must_revise(self):
        records=[Record("A","Record","North acquired Pine.")]
        draft=Mock(side_effect=["Pine acquired North.","Pine was acquired by North."])
        answer=synthesis.explain("Who acquired Pine?",records,draft,lambda:False,None)
        self.assertEqual(answer,"Pine was acquired by North.")
        self.assertIn("reversed",draft.call_args.args[0])
        self.assertIsNotNone(synthesis.issue("North bought Pine. North bought Pine.", records[0].text))

    def test_topic_directions(self):
        self.assertFalse(find("Faith produces grace",[("Grace produces faith","wrong")]).rows)

    def test_conversation_matrix(self):
        count=0
        for a,b in [("North","Pine"),("Tomey","Cedar"),("Orion","Atlas"),("River","Harbor"),("Acme","Beta")]:
            for past,base in [("acquired","buy"),("hired","employ"),("paid","pay"),("owned","own")]:
                for passive in (False,True):
                    fact=f"{b} was {past} by {a}" if passive else f"{a} {past} {b}"
                    for variant in ("normal","reverse","negate","dispute","correct","ambiguous","side_topic","challenge"):
                        with self.subTest(a=a,verb=past,passive=passive,variant=variant):
                            turns=[]
                            self.ask("Premise: "+fact,turns)
                            q=f"Did {a} {base} {b}?"
                            expected="Supported by premises"
                            if variant=="reverse":
                                q=f"Did {b} {base} {a}?"
                                expected="Open question"
                            elif variant=="negate":
                                q=f"Claim: {a} did not {base} {b}."
                                expected="Opposed by premises"
                            elif variant=="dispute":
                                self.ask("Dispute: "+fact,turns)
                                q=f"Claim: {a} {past} {b}."
                                expected="Open question"
                            elif variant=="correct":
                                self.ask(f"Correction: {b} {past} {a}.",turns)
                                expected="Open question"
                            elif variant=="ambiguous":
                                self.ask(f"Premise: Other {past} Birch.",turns)
                                q=f"Who {past} it?"
                                expected="Clarification"
                            elif variant=="side_topic":
                                self.ask("What is 7 times 8?",turns)
                            elif variant=="challenge":
                                self.ask(q,turns)
                                q="Why?"
                            self.assertEqual(self.ask(q,turns)[1],expected)
                            count+=1
        self.assertEqual(count,320)

    def test_abstract_concepts(self):
        for x,y,z in [("Grace","faith","good works"), ("Scarcity","choice","opportunity cost"),
                      ("Causality","order","predictability"), ("Trust","cooperation","exchange"),
                      ("Accountability","verification","reliability"), ("Ownership","consent","authority")]:
            for link in ["enables","supports","facilitates","produces"]:
                turns=[]
                self.ask(f"Premises: {x} {link} {y}. {y} enables {z}.",turns)
                self.assertEqual(self.ask(f"Connect {x} to {z}.",turns)[1],"Premise path")
                self.assertEqual(self.ask(f"Claim: {z} enables {y}.",turns)[1],"Open question")
                self.ask(f"Dispute: {x} {link} {y}.",turns)
                self.assertEqual(self.ask(f"Connect {x} to {z}.",turns)[1],"Open question")

    def test_contextual_vectors(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from ancestor.native_engine import SovereignConfig,SovereignLM
        from ancestor.topic_memory import ContextualSimilarity
        cfg=SovereignConfig(vocab_size=320, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            rms_norm_eps=1e-6, rope_theta=10000., max_position_embeddings=256,
            tie_word_embeddings=True, eos_token_id=300)
        model=SovereignLM(cfg).eval()
        tokenizer=Mock()
        tokenizer.encode.side_effect=lambda text,**kwargs:list(text.encode())
        similarity=ContextualSimilarity(tokenizer,model)
        scores=similarity.sentences("A paid B",["A paid B","B paid A","The first transaction"])
        self.assertAlmostEqual(scores[0],1,places=5)
        self.assertLess(scores[1],scores[0])
        self.assertIsNone(similarity.sentences("a"*100,["short"]))
