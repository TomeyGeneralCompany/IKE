"""Real fresh-weight off-laptop training and stateful continuation."""
from argparse import Namespace
from ancestor.cloud_training import run, safe_token_segments
from ancestor.corpus import Corpus
from ancestor.governance import Constitution
from ancestor.tokenizer import ByteBPE

def test_utf8_segments_preserve_complete_original():
    t = ByteBPE([])
    text = "A great many ελληνικά characters—are retained. " * 20
    segments = safe_token_segments(t, text, 45)
    assert len(segments) > 1
    assert "".join(segments) == text

def test_remote_training_cycle_real_optimizer_and_resume(tmp_path, monkeypatch):
    source = tmp_path/"work.txt"
    source.write_text("1. Truth proceeds from the governing principle.\n"
                      "2. The consequent conclusion follows the original premises.",
                      encoding="utf-8")
    data = tmp_path/"data"
    corpus = Corpus(data)
    assert corpus.ingest_text(source, "BOOK", "Test owner work") == 2
    tokenizer = ByteBPE([])
    tok = tmp_path/"tokenizer.json"
    tokenizer.save(tok)
    governance = tmp_path/"governance.json"
    Constitution(("Identity is a unity of self and other.",)).save_initial(governance)
    heldout = tmp_path/"heldout.txt"
    heldout.write_text("Previously unseen English text with different content.",
                       encoding="utf-8")
    params = dict(data=str(data),tokenizer=str(tok),governance=str(governance),
                  heldout=str(heldout),output=str(tmp_path/"checkpoints"),
                  block=1024,width=24,layers=1,heads=4,ffn=48,
                  updates=1,max_minutes=1,seed=5)
    summary = run(Namespace(**params, resume=None))
    assert summary["completed_updates"] == 1
    assert summary["learning_units"] == 2
    assert summary["best_improved_this_run"]
    assert summary["best_heldout_loss"] == summary["heldout_loss"]
    checkpoint = tmp_path/"checkpoints"/"latest.pt"
    assert checkpoint.exists()
    assert checkpoint.with_suffix(".json").exists()
    assert (tmp_path/"checkpoints"/"best.pt").exists()
    assert (tmp_path/"checkpoints"/"best.json").exists()
    from hashlib import sha256
    import ancestor.cloud_training as cloud
    preserved = sha256((tmp_path/"checkpoints"/"best.pt").read_bytes()).hexdigest()
    # Force a regression. Latest must advance, but the best weights must not.
    monkeypatch.setattr(
        cloud, "heldout_validation",
        lambda trainer, *rest: summary["heldout_loss"]
        if trainer.completed_updates == 1 else 1000.0)
    again = run(Namespace(**params, resume=str(checkpoint)))
    assert again["completed_updates"] == 2
    assert not again["best_improved_this_run"]
    assert again["best_heldout_loss"] == summary["best_heldout_loss"]
    assert sha256((tmp_path/"checkpoints"/"best.pt").read_bytes()).hexdigest() == preserved

def test_regressed_latest_recovers_verified_best_without_rewinding_cursor(tmp_path, monkeypatch):
    from hashlib import sha256
    import ancestor.cloud_training as cloud
    source = tmp_path / "book.txt"
    source.write_text("1. First passage establishes the premise.\n"
                      "2. Second passage develops the consequence.", encoding="utf-8")
    data = tmp_path / "corpus"
    assert Corpus(data).ingest_text(source, "BOOK", "Owner work") == 2
    tok = tmp_path / "tokens.json"
    ByteBPE([]).save(tok)
    governance = tmp_path / "axioms.json"
    Constitution(("Identity is a unity of self and other.",)).save_initial(governance)
    heldout = tmp_path / "heldout.txt"
    heldout.write_text("Some independent English diagnostic text.", encoding="utf-8")
    out = tmp_path / "out"
    args = dict(data=str(data), tokenizer=str(tok), governance=str(governance),
                heldout=str(heldout), output=str(out), block=1024,
                width=24, layers=1, heads=4, ffn=48,
                updates=1, max_minutes=1, seed=5)

    # The deliberately controlled diagnostic makes the second run regress.
    monkeypatch.setattr(cloud, "heldout_validation",
                        lambda trainer, *rest: float(trainer.completed_updates))
    first = run(Namespace(**args, resume=None))
    assert first["best_improved_this_run"]
    latest = out / "latest.pt"
    second = run(Namespace(**args, resume=str(latest)))
    assert second["completed_updates"] == 2
    assert second["heldout_loss"] > second["best_heldout_loss"]
    best_hash = sha256((out / "best.pt").read_bytes()).hexdigest()

    # Both artifacts must be independently scored; the newer, worse weights
    # are NOT the starting state even though the total update cursor advances.
    inspected = []
    original_restore = cloud.restore_checkpoint
    def observed_restore(path, trainer, **kwargs):
        result = original_restore(path, trainer, **kwargs)
        inspected.append((str(path), trainer.completed_updates,
                          tuple(next(trainer.model.parameters()).detach()
                                .flatten()[:16].tolist())))
        return result
    monkeypatch.setattr(cloud, "restore_checkpoint", observed_restore)
    third = run(Namespace(**args, resume=str(latest)))
    assert third["resume_selection"] == "best"
    assert third["resume_latest_heldout_loss"] == 2.0
    assert third["resume_best_heldout_loss"] == 1.0
    assert third["completed_updates"] == 3
    assert inspected[0][1] == 2 and inspected[1][1] == 1
    assert inspected[0][2] != inspected[1][2]
    assert sha256((out / "best.pt").read_bytes()).hexdigest() == best_hash

def test_controller_shuffles_and_replays_without_skipping_records(tmp_path):
    from ancestor.controller import Controller
    from ancestor.context import ContextBuilder
    from ancestor.ledger import LearningLedger
    source = tmp_path/"work.txt"
    source.write_text("\n".join(f"{i}. Passage number {i} is approved." for i in range(1,9)))
    corpus = Corpus(tmp_path/"corpus")
    corpus.ingest_text(source,"BOOK","Source")
    constitution = Constitution(("Identity is a unity of self and other.",))
    controller = Controller(corpus, ContextBuilder(ByteBPE([]),constitution,1024),
                            LearningLedger(tmp_path/"events.jsonl"), constitution)
    from ancestor.cloud_training import source_records
    records = source_records(corpus)
    first = [controller.cloud_exposure_selection(records,i,1729)[0].id for i in range(len(records))]
    second = [controller.cloud_exposure_selection(records,i+len(records),1729)[0].id for i in range(len(records))]
    assert set(first) == set(second) == {r.id for r in records}
    assert len(first) == len(set(first))
    assert first != second
    assert not controller.ledger.events()

def test_heldout_validation_uses_all_segments(tmp_path):
    from ancestor.cloud_training import heldout_validation
    from ancestor.model import AncestorModel,ModelConfig
    from ancestor.training import Trainer,TrainConfig
    tok=ByteBPE([])
    const=Constitution(("Identity is a unity of self and other.",))
    model=AncestorModel(ModelConfig(tok.vocab_size,1024,24,1,4,48))
    trainer=Trainer(model,TrainConfig(block_size=1024))
    long_text="Independent phrase with consequences. " * 120
    score=heldout_validation(trainer,tok,const,long_text)
    assert score > 0


def test_sequential_book_reading_walks_top_to_bottom_without_shuffling(tmp_path):
    from ancestor.cloud_training import build_sequential_book_windows
    from ancestor.controller import Controller
    from ancestor.context import ContextBuilder
    from ancestor.ledger import LearningLedger

    book1 = tmp_path / "book1.txt"
    book1.write_text(
        "\n".join(f"{i}. First manuscript paragraph number {i} develops the foundational premise in sequence." for i in range(1, 25)),
        encoding="utf-8",
    )
    book2 = tmp_path / "book2.txt"
    book2.write_text(
        "\n".join(f"{i}. Second manuscript paragraph number {i} advances the economic argument in sequence." for i in range(1, 25)),
        encoding="utf-8",
    )
    corpus = Corpus(tmp_path / "corpus")
    corpus.ingest_text(book1, "WORK-001", "Book One")
    corpus.ingest_text(book2, "WORK-002", "Book Two")
    tok = ByteBPE.train([book1.read_text(), book2.read_text()], target_base_vocab_size=320)
    const = Constitution(("honor God", "love your kin", "defeat your enemies"))

    windows = build_sequential_book_windows(corpus, tok, const, 256)
    assert len(windows) >= 4
    # Strictly top-to-bottom: all WORK-001 windows precede all WORK-002 windows in ascending order
    doc_order = [w.document_id for w in windows]
    first_w2 = doc_order.index("WORK-002")
    assert all(d == "WORK-001" for d in doc_order[:first_w2])
    assert all(d == "WORK-002" for d in doc_order[first_w2:])
    # First window of each book starts with empty prior context; subsequent windows carry prior context
    assert windows[0].context_ids == ()
    assert len(windows[1].context_ids) > 0
    assert windows[first_w2].context_ids == ()

    controller = Controller(
        corpus,
        ContextBuilder(tok, const, 256),
        LearningLedger(tmp_path / "events.jsonl"),
        const,
    )
    picked = [controller.sequential_book_exposure_selection(windows, i)[0].window_id for i in range(len(windows))]
    assert picked == [w.window_id for w in windows]

    # End-to-end sequential run with real optimizer & checkpoint resume
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    gov_path = tmp_path / "governance.json"
    const.save_initial(gov_path)
    heldout = tmp_path / "heldout.txt"
    heldout.write_text("Previously unseen English text with different content.", encoding="utf-8")
    summary = run(Namespace(
        data=str(tmp_path / "corpus"),
        tokenizer=str(tok_path),
        governance=str(gov_path),
        heldout=str(heldout),
        output=str(tmp_path / "seq_out"),
        resume=None,
        reading_mode="sequential",
        dropout=0.15,
        block=1024,
        width=24,
        layers=1,
        heads=4,
        ffn=48,
        updates=2,
        max_minutes=1,
        batch_size=1,
        accumulation=1,
        eval_every=0,
        device="cpu",
        precision="fp32",
        threads=1,
        seed=5,
    ))
    windows_1024 = build_sequential_book_windows(corpus, tok, const, 1024)
    assert summary["reading_mode"] == "sequential"
    assert summary["completed_updates"] == 2
    assert summary["learning_units"] == len(windows_1024)
