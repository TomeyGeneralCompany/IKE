"""Run the actual controller. A formal verdict must never depend on prose generation."""
import unittest
from unittest.mock import Mock,patch
from itertools import product
import test_live_controller as fixtures
from ancestor import formal


class ProofTests(unittest.TestCase):
    setUp=fixtures.ReviewTests.setUp

    def ask(self,q,turns=()):
        self.c.online=True
        draft=Mock(side_effect=AssertionError("unexpected sampling"))
        with patch("ancestor.inquiry.answer",side_effect=AssertionError("unexpected search")):
            stream,stats=self.c.review(q,draft,turns=turns)
            body="".join(stream)
        draft.assert_not_called()
        self.assertFalse(stats["attempts"] or stats["web_lookup"] or stats["search_count"])
        return stats["review"],body

    def test_economic_argument(self):
        for q in ["C → M, M → P, ¬P, therefore ¬C",
                  "/prove C -> M; M -> P; not P; therefore not C",
                  "Premises: Economic calculation requires market prices. Market prices require private ownership. Not private ownership. Claim: Not economic calculation."]:
            mode,body=self.ask(q)
            self.assertEqual(mode,"Supported by premises",body)
            self.assertIn("[P3]",body)
        self.assertNotIn("private ownership",str(self.c.ledger.events()))

    def test_direction(self):
        for rule,expected in [("A only if B", True),("B if A", True),("B is necessary for A",True),
                            ("A is sufficient for B",True),("A if B",False),("B only if A",False)]:
            mode,body=self.ask(rule+"; A; therefore B")
            self.assertEqual(mode=="Supported by premises",expected,body)
            if not expected:
                self.assertIn("Counterexample",body)

    def test_reject_inconsistent_premises_before_claim(self):
        mode,body=self.ask("A; ¬A; B; therefore B")
        self.assertEqual(mode,"Conflicting premises")
        self.assertNotIn("[P3]",body)

    def test_invalid_and_contradicted(self):
        mode,body=self.ask("If it rains then the street is wet. The street is wet. Therefore it rains.")
        self.assertEqual(mode,"Unresolved inference")
        self.assertIn("it rains = false",body)
        self.assertIn("the street is wet = true",body)
        self.assertEqual(self.ask("A -> B; not B; therefore A")[0],"Opposed by premises")

    def test_integers(self):
        self.assertEqual(self.ask("x >= 7; x < 8; therefore x = 7")[0],"Supported by premises")
        self.assertEqual(self.ask("x < 3; x >= 3; therefore x = 4")[0],"Conflicting premises")
        self.assertIn("Counterexample",self.ask("x > 4; therefore x > 8")[1])

    def test_ambiguity_and_bad_input(self):
        for rule in ["A and B or C","A -> B -> C","(A -> B", "not A and B",
                     "Some whales are blue","A may imply B","x < 2.4", "__import__('os')"]:
            mode,body=self.ask("/prove "+rule+"; therefore A")
            self.assertEqual(mode,"Unresolved inference",body)
            self.assertNotIn("Counterexample",body)

    def test_across_turns_and_retraction(self):
        turns=[]
        for q in ["Premise: C -> M", "Premise: M -> P", "Premise: ¬P", "Claim: ¬C", "Dispute: ¬P", "Does that still follow?"]:
            mode,body=self.ask(q,turns)
            if q=="Claim: ¬C":
                self.assertEqual(mode,"Supported by premises",body)
            turns.append((q,body))
        self.assertEqual(mode,"Open question")
        self.assertIn("Counterexample",body)

    def test_datalog_recursive_provenance(self):
        q="/datalog parent(ada,bob); parent(bob,cal); ancestor(X,Y) :- parent(X,Y); ancestor(X,Y) :- parent(X,Z), ancestor(Z,Y); ?- "
        mode,body=self.ask(q+"ancestor(ada,cal)")
        self.assertEqual(mode,"Supported by premises")
        for i in range(1,5):
            self.assertIn(f"[P{i}]",body)
        self.assertEqual(self.ask(q+"ancestor(cal,ada)")[0],"Unresolved inference")
        self.assertIn("variable",self.ask("/datalog owns(X,Y) :- works(X); ?- owns(ada,Y)")[1])

    def test_assessments(self):
        for q,mode in [("induction 8 of 10 pumps passed","Sample observation"),
                       ("abduction If rain then wet. If sprinkler then wet. ? wet","Plausible inference"),
                       ("analogy A has wheels. B has wheels. A has brakes. ? B has brakes","Plausible inference"),
                       ("causal A correlates with B. ? A -> B","Open question")]:
            self.assertEqual(self.ask("/assess "+q)[0],mode)

    def test_exhaustive_connectives(self):
        for a,b in product([False,True],repeat=2):
            for sign,truth in [("∧",a and b),("∨",a or b),("→",not a or b),("↔",a==b)]:
                q=("A" if a else "¬A")+"; "+("B" if b else "¬B")+"; therefore A "+sign+" B"
                self.assertEqual(self.ask(q)[0],"Supported by premises" if truth else "Opposed by premises",q)

    def test_compiler_direction_fault(self):
        orig=formal.compile_text
        def bad(text,*a):
            f=orig(text,*a)
            return formal.Formula(f.op,f.args[::-1]) if f.op=="→" else f
        with patch.object(formal,"compile_text",bad):
            self.assertIn("disagree",self.ask("A only if B; A; therefore B")[1])
