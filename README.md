# IKE Desktop

**[Talk to IKE on GitHub](https://github.com/TomeyGeneralCompany/IKE/issues/60)**

In the issue, post `/ike What do you believe?` and wait for IKE to reply before sending the next comment. A new issue starts fresh. The workflow takes up to 96 prior exchanges from the same author in the thread. Owners, members and collaborators can use it. Every question starts a CPU job, so allow a few minutes. Comments and workflow output are public. Leave private information out.

For a single question, open [Talk to IKE in Actions](https://github.com/TomeyGeneralCompany/IKE/actions/workflows/talk-to-ike.yml), select **Run workflow**, enter a message, then open the completed run summary. Both paths use the desktop CPU INT8 model and live controller. Files imported on your own computer stay there.

To return to an earlier subject, try `Back to the tidal clock` or `What did we say about the tidal clock?`. IKE searches your earlier questions in English. For example, after asking how a firm could lower expenses, try `Back to cutting business costs`. The controller recognizes common phrases and checks details such as negation and numbers. If those rules don't resolve the topic, it can suggest a related question using the word embeddings already in your local model. Reply `yes` or `no` to one suggestion, or choose a number from a list. It asks you to choose if several match. A recalled answer is a copy of the earlier reply, without a fresh web check. Try `Back to the tidal clock, sources?` to recover citations. The desktop can search a resumed conversation when **Include recent replies** is enabled.

IKE can handle independent requests in one turn. Try `What is 12 times 3? And who are you?`, then `What was the second one?`. For a calculation, try `What is 17 times 19?`, `thanks`, then `now add 5`. Keep recent replies enabled. IKE checks the earlier arithmetic before using a result. Clarifications that reuse text from the previous turn stay offline.

Try `hey hows it going what is 17 times 19?` or `What is 2+2 and what is 6 times 3?`. The controller separates conversational openings from requests, answers supported integer expressions directly, and asks for context when it cannot identify a request.

The desktop and GitHub session apply the owner’s Reformed Protestant premises. The controller can answer certain questions directly from its configured positions and numbered sources. Other answers use model generation, local sources, or explicit reasoning rules.

[**Download for Windows**](https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-desktop-v2-reading-966ff92/IKE-Windows.zip) · [**Download for Linux**](https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-desktop-v2-reading-966ff92/IKE-Linux.tar.gz) · [**KaiOS 2.5 Flip Phone (.zip)**](https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-pocket-kaios-v1.0.0/IKE-Pocket-KaiOS-v2.5.zip) · [**KaiOS 3.0 Flip Phone (.zip)**](https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-pocket-kaios-v1.0.0/IKE-Pocket-KaiOS-v3.0.zip) · [Desktop Release](https://github.com/TomeyGeneralCompany/IKE/releases/tag/ike-desktop-v2-reading-966ff92)

1. Extract the whole archive and keep its files together.
2. Open **IKE.exe** on Windows or **IKE** on Linux. The CPU builds include Python and the inference runtime.
3. On first launch IKE downloads about 3.42 GB of weights and verifies their SHA-256 checksum. Leave the app open. No GitHub login is needed.
4. When **Ready** appears, type a message and press Enter. Shift+Enter adds a line. **Clear** starts a fresh conversation. Turn off **Include recent replies** for independent tests.

The downloaded model stays in `~/.ike/models/v2-preview/ike-sovereign.ike`. Subsequent launches work offline. Chats stay local. If setup fails, check free disk space and internet access, then click **Get IKE**.

IKE runs on its standalone sovereign `.ike` / `.gguf` runtime with local formal verification, a neuro-symbolic knowledge graph, and the bundled 500-work Canon Vault. This is an experimental local model. Verify important answers independently.

## Formal verification

Try the following messages in desktop or GitHub chat. In the GitHub issue prefix each message with `/ike ` as usual.

| Message | Expected result |
| --- | --- |
| `/prove C → M; M → P; ¬P; therefore ¬C` | Follows by contraposition |
| `Premises: Economic calculation requires market prices. Market prices require private ownership. Not private ownership. Claim: Not economic calculation.` | Same argument using English propositions |
| `A only if B; B; therefore A` | Underdetermined. A can be false while B is true. |
| `A; ¬A; therefore B` | Inconsistent premises |
| `x >= 7; x < 8; therefore x = 7` | Follows for integer x |
| `/datalog parent(ada,bob); parent(bob,cal); grand(X,Z) :- parent(X,Y), parent(Y,Z); ?- grand(ada,Z)` | Returns grand(ada, cal) and the supporting facts and rule |

The controller tests consistency first. It checks both the claim and its negation against the premises with Z3. It replays the cited proof subset, checks counterexamples in Python and independently enumerates Boolean arguments with at most ten atoms. Read the formal translation to check that the controller understood your wording. The arrow points from a sufficient condition to a necessary one. Proof establishes what follows from those assumptions. It does not authenticate them.

Use parentheses, inclusive `or`, `and`, `not`, `if … then …`, `only if`, `if and only if`, `unless` (inclusive), or symbolic operators. Keep proposition wording consistent. Simple regular plural class rules apply to named individuals. Integer comparisons accept one quantity and an integer literal. A standalone statement can be an opaque proposition. Ambiguous wording, limits and unsupported syntax can leave a question unresolved. Maximum 100 premises, 512 grounded formulas, 1.5 seconds per solver check.

Datalog is a local positive rule engine. Use lowercase predicates and constants, uppercase variables, up to four arguments and no functions or negation. Recursion is allowed. Each head variable must occur in the rule body. A missing derivation leaves the question open. The controller limits joins and result counts.

For assessments outside deduction, try these bounded formats.

- `/assess induction 37 of 50 pumps passed` reports a sample rate.
- `/assess abduction If rain then wet. If sprinkler then wet. ? wet` identifies compatible single-step explanations.
- `/assess causal Heat causes vapor. Vapor produces pressure. ? Heat -> pressure` traces stated links.
- `/assess analogy A has wheels. B has wheels. A has brakes. ? B has brakes` checks shared properties.

For theology and philosophy, state the premises explicitly to test an inference. Ordinary questions retain the existing doctrine and source review. The solver never counts the model's prose as an assumption.

Source installations need the updated dependencies. Run `python -m pip install -e .` from the checkout. Desktop builds include Z3 4.13.4 and [its MIT license](Z3-LICENSE.txt). No additional model download is required.

## Reasoning across turns

Keep **Include recent replies** enabled. Try these messages in order, one per turn.

1. `Premise: Private property enables voluntary exchange.`
2. `Premise: Voluntary exchange produces market prices.`
3. `How does private property lead to market prices?`
4. `Dispute: Voluntary exchange produces market prices.`
5. `Does that still follow?`
6. `Show reasoning state`

Each link refers to its user turn and premise number. For example, T2.P1 identifies the first premise in the second retained turn. The graph describes the supplied relationships. It does not establish their truth or make causation transitive. For formal checks use `Premises: All humans are mortal. Ada is a human.` then `Claim: Ada is mortal.` Try `Fact: North acquired Pine.`, `Did Pine acquire North?`, `Correction: Pine acquired North.` and `What changed?` A correction can supersede the reverse relation or an explicit opposite. For other edits, retract the previous sentence with `Retract:` and add the replacement.

State is rebuilt from the user messages in the active or resumed conversation. Clearing the conversation resets it. GitHub retains up to 96 completed exchanges, so old premises can age out. Model drafts are never promoted to premises. The supported English relations and their inflections are defined in `ancestor/discourse.py`. Draft checks cover recognized relationships, contradictions and repetitions. They cannot establish arbitrary entailment.

If several topic candidates remain, the controller can compare up to six short sentences using the first six transformer layers. The controller keeps ambiguous selections open for you. This uses the installed weights without generating text or advancing the conversation cache.

Run `python -m unittest discover -s tests -p test_reasoning_state.py -v` for the 320 generated role and correction cases, 24 abstract chains, saved-session checks, draft review and contextual encoding tests.

## Research conversations

Try `Look up plate tectonics`, then `Where did you get that?`, `That doesn’t follow` or `Elaborate`. Source requests reuse the cited passages. An objection triggers a search for more evidence, with a preference for another host. A follow-up can reuse the saved evidence offline. Start a new subject to change topics.

For a comparison try `Research evaporation and condensation`. The general research path breaks a request into up to three parts and uses up to four searches within a shared 32-second retrieval budget. Each search can save up to three pages. Generation and PDF processing take additional time. Numbered references connect sentences to passages. The controller checks text overlap, numbers, quotations and simple contradictions. **Research digest** indicates partial coverage. Check the passages for context.

On desktop, choose **Conversation → Save conversation** to save your exchanges and sources in a local JSON file. **Resume conversation** restores the thread with automatic web access off. Enable it again to run new searches. A saved file includes questions, answers and quoted material. **Clear** resets the current thread. It leaves previously saved files intact.

## Web research and saved PDFs

The controller handles greetings, check-ins and short replies locally. Ask “How are you?” and answer the question back. A message like “Hey Ike, how are you? What is 17 times 19?” goes straight to the arithmetic task. IKE uses one conversational voice across chat interfaces.

Automatic web research starts enabled. Try “Look up photosynthesis”, “What is evolution?” or “Why is socialism stupid?” The controller recognizes lookup requests, questions about recent information, biological evolution and socialism. It can combine manuscript evidence with online passages. A quotation represents the source’s view. IKE answers from its Reformed Christian premises and evaluates economic claims from private ownership and voluntary exchange.

Disable **Automatic web research** in desktop or Web Studio, or start an individual message with `/offline ` to keep it local. Explicit online commands still work with automatic lookup off. GitHub questions and answers remain public.

You can also use these commands.

| Message | What IKE does |
| --- | --- |
| `/research Photosynthesis` | Researches the topic and includes the source URLs, capture times and file locations. |
| `/pdf https://example.com/` | Saves the page as a searchable PDF. |
| `/archive documentation` | Searches the most recent 100 saved pages offline. |

Automatic lookups send search terms, which may include the question, to DuckDuckGo and potentially English Wikipedia. Some questions go directly to reference sites, including National Geographic Education and Britannica for short topics. Chat history and manuscript text are excluded from automatic search queries. IKE requests matching public HTTPS pages directly. A direct PDF command contacts the specified site and follows public HTTPS redirects. Do not include secrets in topics or URLs.

The app writes PDFs and JSON text indexes to `~/.ike/research/` on the computer running IKE. On Windows open `%USERPROFILE%\.ike\research` in Explorer. Keep each pair together. Remove both files to delete a capture. The index includes a SHA-256 checksum of the PDF. IKE skips missing or damaged PDFs when searching offline.

Pages are converted to a readable text layout. Images, original styling and JavaScript-rendered content are excluded. Some scripts and symbols may not display correctly. Large pages, sign-in screens and sites blocking automated requests may be unavailable. Try a direct public page if topic search returns no matches. Passages are selected by word overlap. Inspect the originals before relying on a conclusion.

## Research library

The [offline source pack](https://github.com/TomeyGeneralCompany/IKE/releases/tag/ike-sources-50047347620) includes 49,129 blocks. The source selector trained for six passes over every block. It helps choose passages. The language model drafts an explanation, and the controller supplies the quoted text and its locator. **Interpretation** identifies a controller-written argument that depends on matching text. For a limited set of comparisons, IKE uses the checked argument directly when both premises are present. **Source context** means only passages are available. A source-based draft is an inference. Check that the cited evidence supports it.

| Collection | Included material |
| --- | --- |
| Tomey | All 12 works, 15,885 extracted blocks. WORK-012 is the economics manuscript. |
| John Knox | *Works* I–VI, *History of the Reformation in Scotland* with the Confession and Book of Discipline, *The First Blast* |
| John Calvin and John Bunyan | Both volumes of Calvin’s *Institutes* and Bunyan’s *Grace Abounding* |
| Richard Hooker and W. J. Torrance Kirby | Book I of *Of the Laws of Ecclesiastical Polity* and three brief Kirby excerpts with McGill links |
| Austrian economics | Fetter on principles and modern problems, Böhm-Bawerk on capital and interest, Wieser on natural value |
| Chicago economics and monetary history | Knight on risk, uncertainty and profit, Laughlin on bimetallism |

The [language adapter](https://github.com/TomeyGeneralCompany/IKE/actions/runs/50048193975) uses rank 16 on the final feed-forward output. It trained on up to four 128-token continuation samples from each of the twelve manuscripts. It runs only while the model reads selected passages. A [global merge](https://github.com/TomeyGeneralCompany/IKE/actions/runs/50046952588) lost one coding test. The conditional version preserved all four coding tasks, six math tasks and the reading check. This tests general capabilities separately from the quality of the cited answers.

Four additional short excerpts with links are available by author in [notes.py](ancestor/notes.py). They cover Mises on calculation, Menger on subjective value, Hayek on local knowledge and Friedman on monetary policy. The linked books and articles remain on the publishers’ sites.

Use `/ike Compare Knox and Calvin on faith.` in [GitHub chat](https://github.com/TomeyGeneralCompany/IKE/issues/60). On desktop omit the prefix. Try `Compare Kirby and Hooker on eternal law.` or `Compare WORK-012 and Knight on profit.` Ask for `Quote Knox on faith` to see just the passage. Reference § numbers count blocks in the pinned extraction. They are independent of printed page numbers. Check scanned editions for OCR errors.

### Historical editions and longer answers

Try `/offline Quote Knox to Goodman in 1569`. The release includes the letters. The library workflow reuses existing indexed books on additions. Manually running **Build IKE reading library** rebuilds every text from its source.

[Read the edition inventory and known gaps](READING-COVERAGE.md). The expanded collection includes Calvin’s correspondence, tracts and sermons, early editions of Knox, five letters from Knox to Christopher Goodman, and separate Austrian and Chicago economics collections. Try `/offline Quote Mises on economic calculation`, `/offline Quote Friedman on inflation`, `Compare the Austrian and Chicago schools on prices`, or `Quote Knox on predestination`.

The [reading index](https://github.com/TomeyGeneralCompany/IKE/releases/tag/ike-library-50295498043) adds 344 editions and 351,255 searchable passages. Try `Quote John 3:16`, `Quote Psalm 23:1-6`, `Quote Augustine on grace` or `Compare Plato and Aristotle on justice`. The 1611 transcription retains period spelling and labels the Apocrypha separately. It includes the dedication and preface, with normalized whitespace and a restored section of the additions to Esther. It is a reading text, not a facsimile. See [the catalogue](ancestor/editions.json) for titles, URLs and hashes. The existing shelf includes Knox’s six collected volumes. The new collection includes Calvin commentaries, Hooker's Works, early Christian collections and classical philosophy. The controller asks for a Reformed interpretation of patristic evidence and separates interpretation from quotations.

The same public database includes all three Kirby essays and 19 Third Millennium lessons. The original PDFs are stored in the SQLite `documents` table and the searchable text in `passages`. The desktop builds and GitHub chat use this database directly. Try `/offline Quote Thirdmill on redemption` or `/offline Quote Kirby on law`. Text recovered by OCR may contain errors. The publisher links and SHA-256 digests are in the catalogue.

Long drafts can request additional windows automatically. The controller checks for new sentence content or parseable Python statements, checks reading drafts against their source, retries a loop once, and stops on completion, cancellation, a stall or a limit. It can track numeric requests such as `Write 10 sentences about trade`. Budgets grow to 768 tokens per window with ceilings of 64 windows and 16,384 generated tokens per draft. When context fills, the task, opening and recent output are retained. Earlier details can drop out. Progress checks do not establish correctness. Desktop builds retain the existing preview weights.

Each reference-backed rewrite adds OT, NT and Apocrypha passages and rotates through 13 additional editions alongside the original replay mix. Each cycle includes two Austrian texts, two Chicago texts, three Calvin editions, one Knox edition and five other editions. Set `IKE_READING_CYCLE` to a positive integer for reproducible selection. It defaults to the workflow run number or 1 locally. The complete reading index is available to chat independently of weight training.

The checkout launcher installs the research library automatically. To verify or restore the files, run `python -m ancestor.install_shelf` after installing dependencies. The installer checks each file against the release digest. The SQLite books table contains source IDs, titles, download URLs and normalized text hashes. Run `python -m ancestor.shelf` only to rebuild and train a new source selector from upstream editions.

## Test evidence review

Use the **Formal verification and counterexamples** preview linked above. The previous desktop builds do not update themselves. The v2 builds share the same model cache. Keep **Include recent replies** enabled to follow a library answer with **elaborate**. Clear starts a fresh conversation. Look for **Controller active** when the model loads.

Try each message separately. Include the premises and the question together in a single message. You can paste multiple sentences and use Shift+Enter for line breaks.

| Try this in chat | Expected behavior |
| --- | --- |
| `Source: All humans are mortal. Ada is a human. Claim: Ada is mortal.` | A conditional conclusion with both numbered premises. |
| `Source: If it rains then the street is wet. The street is wet. Claim: It rains.` | The controller withholds the reversed implication. |
| `Source: The valve is open. The valve is not open. Claim: The valve is open.` | Both conflicting statements appear. |
| `What does the Lord's Prayer say about petitions?` | Matching text with manuscript record IDs. |
| `Quote WORK-001` | A passage from the first book. |

**How to interpret results**

- Supplied statements are assumptions. IKE checks what follows from them under a limited set of rules. Use plain positive or negative facts, simple class statements, or “If X and Y then Z” rules. Keep the same wording for each fact. Supply up to 100 premises. A failed derivation leaves a claim unresolved.
- Library questions search the twelve bundled works offline, including [On the Communal Nature of Commerce](ancestor/books/commerce.txt) as WORK-012. Use **Add book** to index DOCX, TXT and Markdown files locally in `~/.ike/manuscripts`. Ordinary questions can receive an unsourced draft when the library has no match. Explicit requests for sources still require evidence. IKE can retry a rejected selection once. When it cannot establish a conclusion it may show relevant excerpts or withhold the answer. Record ranges identify passages that span line breaks. Whitespace is normalized.
- Source selection uses keyword matching, subject scores and a learned source selector for reference searches. Only certain forms of conflict are detected, including explicit negation and different numbers in otherwise matching statements. Check context, reliability and competing interpretations yourself. The controller can also retrieve public sources automatically. It cannot verify arbitrary prose.
- Creative writing, code and casual conversation can still produce unverified drafts. Responses appear after review. Review metadata, including source IDs and attempt counts, stays in `~/.ike/reviews.jsonl`. The ledger excludes chat text.
- The same review runs in desktop, Web Studio and the interactive command line. Raw model benchmarks run separately.

### Model updates for developers

The public v1 download uses a fixed, verified export. Training runs retain their own **ike-chat-model** ZIP for two days, separately from recovery checkpoints. To test newer weights, open a trusted ZIP with **Open .ike / ZIP**. This replaces the installed model after checksum verification. To test another .ike file for one session, open it directly. Training checkpoints (.pt) cannot be opened as chat models.

## Full-depth preview

[Preview downloads and benchmark answers](https://github.com/TomeyGeneralCompany/IKE/releases/tag/ike-desktop-v2-preview)

The preview caches its own 3.42 GB export in `~/.ike/models/v2-preview/`. This 28-layer sovereign build uses a 6,080 feed-forward width. The 24 block-wise optimizer steps used a peak learning rate of 0.000004 and changed all 310 parameter tensors. Training sampled each of the eleven works, plus governing material and public MBPP, GSM8K and SQuAD training records. It did not process every paragraph in this pass.

Desktop defaults to CPU INT8. Use `--native` at startup or turn off CPU INT8 and reopen the .ike file to compare. The controller selects task budgets automatically. Use Clear or turn off recent replies for independent tests.

[Final native and INT8 evaluation](https://github.com/TomeyGeneralCompany/IKE/actions/runs/49908902290) passed all four Python tasks (14 assertions), six exact math prompts and one reading prompt with Editor. The [raw comparison](https://github.com/TomeyGeneralCompany/IKE/actions/runs/49884741374) did not pass. The two writing responses have no automatic grade. Native produced a correct three-sentence compound-interest example. INT8 misstated a dollar figure by one cent. These questions were used to select the runtime and are not an independent estimate of general performance.

    python -m ancestor.evaluate_candidate path/to/model.ike --precision int8 --profile editor
    python -m ancestor.evaluate_candidate path/to/model.ike --precision native --profile raw

## Running from source

Python 3.10+ with Tk is required for the source desktop. On Ubuntu or Zorin install prerequisites with `sudo apt install python3-tk python3-venv`. The launcher installs dependencies in .venv on first use. Run `sh Talk-to-IKE.sh` on Linux or macOS or double-click **Talk-to-IKE.bat** on Windows. A single local .ike file in the repository root or models/ takes precedence over the cache.

    python talk_to_ike.py
    python talk_to_ike.py --web
    python talk_to_ike.py --prompt "What is 17 times 19?"
    python talk_to_ike.py --int8 --model /path/to/ike-sovereign.ike

Web Studio opens on localhost. Keep the terminal open and press Ctrl+C to stop the server.

## Ancestor training engine

The [architecture](docs/ARCHITECTURE.md) describes the learning controller. The standalone IKE rewrite uses a base model and owner-directed training. The separate original Ancestor training path below initializes a fresh transformer.

## From scratch

- Custom byte-level BPE tokenizer; no third-party tokenizer.
- Fresh decoder-only PyTorch transformer; no pretrained weights.
- Controller-owned axioms/prefixes, context packing, source selection and stage gates.
- Paragraph-indexed source library and a metadata-rejecting dictionary TSV importer.
- AdamW training, masked derivation loss, independently tracked examinations.
- Complete-state checkpoint save and actual fresh-process restoration paths.

## Install

Python 3.10+ and CPU-capable PyTorch are required.

    python -m venv .venv
    . .venv/bin/activate
    pip install -e '.[test]'
    python -m pytest -q

No package install downloads a model or intellectual source documents.

## Owner-controlled governance setup

Prepare an approved JSON file containing the **exact** owner-approved canonical
axiom strings. Do not infer or automatically generate missing axioms from examples.

    ancestor init-governance --axioms /path/axioms.json --output data/governance.json

This command refuses to replace an existing manifest. Governance checks prevent
ordinary training and controller operations from revising the initial axioms.
Owner-authorized revision is a distinct future administrative mechanism.

## Import verified source texts

    ancestor import-manuscript --data data/corpus --source /path/book.txt --id BOOK-001 --title "Canonical edition"
    ancestor import-dictionary --data data/corpus --source /path/verified-webster.tsv

For Word or PDF originals, use the reviewed extraction workflow:

    ancestor prepare-document --source /path/book.docx --out data/ingest

Inspect the extracted text and record its exact SHA-256 from the manifest, then:

    ancestor approve-document --manifest data/ingest/manifest-<source-sha>.json --approved-hash <extracted-sha> --data data/corpus --id BOOK-001 --title "Canonical edition"

The loader retains the original artifact and refuses to claim the extracted
version is approved until the exact text hash is supplied. Word auto-numbering,
PDF equations, and typography must be reviewed for fidelity. The dictionary importer requires an explicit headword<TAB>definition
export. It does NOT silently guess StarDict format or treat metadata as words.

## Native ByteBPE rewrite

The structural rewrite fits IKE's ByteBPE on training text. Pass `--byte-bpe data/tokenizer.json` to reuse a specific table. Every byte has a row. Matching donor tokens transfer directly, and novel pieces start from the mean of their constituent rows. Training then updates the weights. The exported file carries its own merge table and controller tokens.

To convert a checkpoint with your own trained table, run

    python -m ancestor.base_transfer sovereignize --model old.ike --byte-bpe data/tokenizer.json --out native.ike

For continued training, use `python -m ancestor.base_transfer rewrite` with the prepared data and governance paths. The cloud workflow supplies the pinned reference shelf through `IKE_REFERENCE_PACK`. For a local rewrite, pass `--reference-pack ancestor/books/sources.db` after running `python -m ancestor.install_shelf`. The requested step count is a minimum. The planner expands the run for source coverage, domain exercises and equal optimizer blocks. Each run samples passages from every original shelf work.

### Adding a study text

Place the English UTF-8 text in `ancestor/books/REF-EXAMPLE.txt`. Add a JSON array entry to `ancestor/books/studies.json` using this structure.

```json
[{"id":"REF-EXAMPLE","field":"patristics","author":"Author","title":"Edition","sha256":"replace with the normalized text digest"}]
```

Compute the digest with

    python -c "import hashlib,pathlib; print(hashlib.sha256(pathlib.Path('ancestor/books/REF-EXAMPLE.txt').read_text(encoding='utf-8-sig').encode()).hexdigest())"

Fields include `reformed`, `patristics`, `austrian`, `chicago`, `cybernetics` and `commerce`. Use a distinct ID for each edition. Study passages retain their own references in chat and training. The original owner checkpoint and its tokenizer remain separate.

## Build original tokenizer

    ancestor build-tokenizer --source /path/english-training.txt --source /path/book.txt --output data/tokenizer.json --vocab 8192

Training and held-out evaluation data must be separated before tokenizer fitting.

## Exercise the next-token learner

    ancestor train --corpus /path/train.txt --validation /path/held-out.txt --tokenizer data/tokenizer.json --governance data/governance.json --out data/checkpoints --updates 10 --block 128

For a checkpoint continuation, provide --resume with the exact checkpoint filename
and reuse all matching model, tokenization and training arguments.

This CLI is a **neural training acceptance tool**. It is not the stage-gated full
education pipeline and cannot grant book- or dictionary-mastery status.
Do not launch long production training until source ingestion, examination banks,
context conditioning and training/recovery integration pass their end-to-end gates.

## Important existing gaps

The current source importer and examination primitives are intentional foundations,
not substitutes for the full authorized education. In particular, the complete
source files have not been supplied and verified in this PR; manuscript equation
block indexing, word-level grammar exams, actual 1913 dictionary validation,
automated curriculum-directed optimizer scheduling, and regression/retention banks
need acceptance against those owner-approved materials. The PR must not be merged
on the assumption those missing features work.


## Controller-directed course (source-authored, not generic alignment)

After importing and reviewing the sources, create an approved course JSON file
with explicit ordered stages, source IDs, owner-referenced premises, independent
exam IDs, and per-lesson initial update budgets. Every stage has its own exam
bank in a separate JSON file. The stage-gated entrypoint is:

    ancestor run-course --course /path/course.json --exams /path/exams.json --data data/corpus --tokenizer data/tokenizer.json --governance data/governance.json --out data/course-run

The controller trains the paragraph's continuation from the immutable axiom
prefix and approved source prerequisites; grades fresh generated responses;
records coverage/competence separately; and refuses to graduate a failed stage.
This is not an instruction to self-award competence or invent owner exam answers.

For interruption recovery add --resume /path/recovery-checkpoint.pt.
A ledger/checkpoint mismatch aborts rather than resetting or replaying training.
Owner-approved axiom-first derivation examples are also represented by
ancestor/reasoning.py; they require explicit approval and source references.

### Course example (illustrative fixture only)

    {
      "stages": [{
        "id": "ORDERED_MANUSCRIPTS",
        "approved_document_ids": ["BOOK-001"],
        "lessons": [{
          "id": "BOOK1-001",
          "source_id": "BOOK-001:P-000001",
          "task": "Derive the consequence from the cited principles.",
          "prerequisites": ["BOOK-001:P-000002"],
          "exam_id": "BOOK1-001-EXAM",
          "updates": 100
        }],
        "retention_exam_ids": ["EARLIER-REASONING-RETENTION"]
      }]
    }

The owner must replace illustrative IDs, questions, sources, grading thresholds
and prerequisites with a real approved curriculum. The above is a format
illustration, not an approved course plan or valid paragraph relationship.

**Do not run a purported full Ancestor education on demonstration fixtures.**


### Source-coverage gates

For the \`WEBSTER_DICTIONARY\` stage, provide the owner-verified
\`approved_entry_count\` and list **all** indexed \`WEBSTER1913:W-...\`
records as lessons. An incomplete list is rejected before training.

For \`ORDERED_MANUSCRIPTS\`, provide \`approved_document_ids\` and list
**every** numbered paragraph from each of those approved books as lessons.
The stage will reject omitted paragraphs. A source's presence in the library
does not by itself certify that its content has been learned.

The course file is not permission to alter foundational axioms, source
definitions, or neural architecture. Changes to the course/exam files are
included in the checkpoint's source identity and block silent resume.

## Silica Animis Runtime (CPU-Friendly Memory, Modes & Sandboxed Tools)

IKE now includes zero-GPU runtime upgrades that expand conversational continuity and real task execution while preserving existing `.ike` v2 weights and immutable constitutional axioms:

- **Persistent cross-session memory (`~/.ike/animis.db`)**:
  - `/remember <fact>` (or `remember that ...`) saves standing owner/project context across sessions.
  - `/memory [topic]` recalls saved notes and recent episodic summaries; `/forget <id|term>` removes them.
  - Relevant standing notes are automatically injected into prompts (`Standing owner notes:`) without touching `constitution.axioms`.
- **Epistemic modes (`/mode`)**:
  - `/mode balanced` (default): conversational flow with source grounding.
  - `/mode chat`: fluid open-ended dialogue and drafting (keeps all axioms intact).
  - `/mode audit`: strict citation and source-verification discipline.
  - `/mode agent`: routes turns through the bounded multi-step tool loop.
- **Sandboxed local tools & multi-step `/agent` loop (jailed to `~/.ike/workspace`)**:
  - Direct commands: `/calc <expr>`, `/run <python>`, `/files`, `/read <file>`, `/write <file> :: <content>`.
  - Multi-step tasks: `/agent <goal>` (or `/task <goal>`) lets IKE iteratively call tools (`calc`, `python_run`, `list_files`, `read_file`, `search_files`, `write_note`, `library_search`, `memory_recall`, `memory_save`) with live step events streamed to the UI.
- **Wider context & rails**: Default context window expanded to `4096` tokens with automatic rolling recap for dropped earlier turns, plus dedicated `writing` and `agent` response rails and a **Memory & Tools** tab in the local Web UI (`/api/memory`).

### ZAYA Bridge & Weight Jump-Up Commands

- **Run IKE as a drop-in local Ollama + OpenAI server (for `ZAYA-IKE`)**:
  ```bash
  python -m ancestor.zaya_bridge --model ike-sovereign.ike --port 11435 --int8
  ```
  Exposes `/api/tags`, `/api/ps`, `/api/chat` (with JSON/Schema enforcement & verbatim READ-stage grounding), `/api/generate`, and `/v1/chat/completions`. The same endpoints are also served directly by `ancestor.web_ui`.
- **Jump IKE to a larger sovereign tier (`1.7b`, `4b`, `4b-full`)**:
  ```bash
  python -m ancestor.base_transfer rewrite --tier 4b --data data/corpus --governance data/governance.json --out data/ike-4b --profile editor --steps 48
  ```
- **Identity-preserving Depth & FFN Width Upscale (zero step-0 regression)**:
  ```bash
  python -m ancestor.base_transfer upscale --resume-ike ike-sovereign.ike --out data/ike-upscaled --target-layers 32 --target-ffn 6144
  ```
  See `docs/workflows/ike-sovereign-jump-4b.yml` for the off-laptop GitHub Actions workflow template.

### Zero-Retraining CPU Inference Boosts (Zero GPU / Zero Actions Minutes)

To get significantly sharper reasoning and faster CPU throughput out of an **existing `.ike` binary** on older multi-core CPUs (e.g., 4-core / 8-thread, 16 GB RAM) without retraining or touching weights:

- **DoLa (Decoding by Contrasting Layers)**: Contrasts final-layer logits against an intermediate (~60% depth) layer during the same forward pass with an Adaptive Plausibility Constraint (`dola_alpha=0.15–0.25` across default rails and `zaya_bridge`), suppressing generic surface hallucinations with zero extra memory and <1% CPU overhead.
- **Lossless Prompt-Lookup Speculative Decoding**: Matches repeated n-grams from the prompt/context and verifies up to 4 draft tokens in a single matmul pass (with exact greedy equivalence and clean `StaticKVCache` rewind on mismatch) — 1.5x–2.5x faster on source-grounded, quoting, and coding tasks.
- **Physical-Core Thread Pinning (`--threads 0`)**: Automatically pins PyTorch intra-op threads to physical CPU cores (4 on a 4c/8t CPU) and `interop=1` via `FatherSonRuntime.from_ike(...)` to eliminate hyper-threading cache thrashing.
- **Test-Time Deliberation (`/think <question>`)**: Runs a compact 3-pass Plan → Draft → Self-Critique & Best-of-N loop with deterministic local arithmetic verification (`safe_calc`) and automatic Python sandbox checking.
- **Execution-Guided Code Repair (`/code <task>`)**: Compiles (`ast.parse`) and executes drafted Python in an isolated `python3 -I` sandbox, feeding exact tracebacks back for automatic self-repair.

### 4-Bit GGUF / `llama.cpp` C++ AVX2 Backend (4x–8x Faster on CPU)

Export any `.ike` binary directly into a 4-bit GGUF v3 file (no PyTorch or HuggingFace required) and serve it through `llama.cpp` C++ AVX2 kernels (`llama-cpp-python`, `llama-server`, or `llama-cli`) while keeping IKE's exact ZAYA bridge, JSON/schema rails, memory, and axioms on top:

```bash
# Export your .ike binary to 4-bit GGUF (uses llama-quantize Q4_K_M if installed, else built-in Q4_0)
python -m ancestor.gguf_backend export --ike ike-sovereign.ike --out ike-sovereign-q4_k_m.gguf --quant q4_k_m

# Serve directly on 127.0.0.1:11435 for ZAYA-IKE (auto-pins physical CPU cores)
python -m ancestor.zaya_bridge --model ike-sovereign-q4_k_m.gguf --port 11435 --threads 0
```

### Unorthodox Zero-Training Weight Crafting (`ancestor.weight_graft`)

Modify, merge, deepen, and steer `.ike` weights directly on CPU using linear algebra — zero GPU, zero gradient training, zero Actions minutes:

```bash
# 1. TIES / Task-Vector Weight Grafting (graft donor capabilities onto your .ike weights)
python -m ancestor.weight_graft ties --target ike.ike --base base.ike --donor skill.ike --alpha 0.35 --density 0.25 --out ike-grafted.ike

# 2. Pass-Through Layer Splicing (frankenmerge depth expansion with attenuated residual projections)
python -m ancestor.weight_graft splice --ike ike.ike --duplicate 8:16 --scale 0.15 --out ike-deep.ike

# 3. Closed-Form MEMIT / ROME Direct FFN Fact Imprinting (exact least-squares matrix edit)
python -m ancestor.weight_graft imprint --ike ike.ike --facts facts.json --out ike-imprinted.ike

# 4. Representation-Engineering Control Vector (exports standard llama.cpp control vector .gguf)
python -m ancestor.weight_graft steer --ike ike.ike --pairs contrast_pairs.json --out ike-steer.gguf
```

### Heterodox Cognitive Core (Zero-Backprop Memory + Neuro-Symbolic Language Cortex)

Instead of trying to compress every fact and rule into giant GPU-trained weights, IKE now splits intelligence cleanly for CPU-only hardware:

- **Token-Level kNN-LM & Modern Hopfield Memory (`ancestor.knn_memory`)**:
  Index any local books, lore bibles, or codebases using **forward passes only** (zero backprop) into a compact `.iknn` binary datastore, and blend retrieved next-token probabilities directly into decoding (`--knn-store ~/.ike/knn_memory.iknn --knn-lambda 0.35`) with confidence gating so unfamiliar prompts stay untouched:
  ```bash
  python -m ancestor.knn_memory index --ike ike-sovereign.ike --files docs/ --out ~/.ike/knn_memory.iknn
  ```
- **Neuro-Symbolic Knowledge Graph & Datalog Core (`ancestor.neuro_symbolic`)**:
  Stores explicit facts and multi-hop inference rules in `~/.ike/knowledge_graph.db`, executes exact forward-chaining Datalog proofs, and automatically grounds the compact neural Language Cortex on every turn:
  - `/teach Enoch is the seat of Tomey` or `/teach ally_of(tomey, kosciusko)`
  - `/teach protected_by(City, Ally) :- seat_of(City, Clan), allied_with(Clan, Ally)`
  - `/prove protected_by(enoch, X)` (exact formal proof with rule provenance)
  - `/kb [topic]` / `/forget-fact <id>`

### 500-Work Categorized Canon Vault (`ancestor.canon_vault`)

IKE bundles **444 pre-extracted full works** directly in the repository (`ancestor/canon_packs/*.jsonl.gz`, 193,000+ indexed passages across all 5 categories — 100/100 Theology, 100/100 Philosophy, 100/100 Mathematics, 96/100 Physics, 48/100 Economics) plus the complete 500-work catalog (`ancestor/canon_corpus_500.json` — 100 works each across **Economics**, **Theology**, **Philosophy**, **Mathematics**, and **Physics**) backed by a local SQLite FTS5 BM25 passage engine (`~/.ike/canon_vault.db`) and a polite, resumable multi-source fetcher (Project Gutenberg, Archive.org metadata + automatic open-text fallback, MIT Classics `.mb.txt`, CCEL, Mises EPUB/PDF, arXiv HTML5/PDF, OpenStax, MIT OCW).

IKE's three owner axioms (`honor God`, `love your kin`, `defeat your enemies`) and anchored Tomey household kinship rules remain inviolable at Tier 1; the 500-Work Canon Vault grounds answers automatically in `LiveController` and `zaya_bridge` (`--vault-db ~/.ike/canon_vault.db`) and can be forward-pass indexed straight into a `.iknn` Hopfield/kNN token datastore on CPU:

```bash
# Unpack the 444 bundled repository books into ~/.ike/canon_vault.db (100% offline; also runs automatically on first start)
python -m ancestor.canon_vault hydrate

# Check catalog & passage counts across all 5 categories
python -m ancestor.canon_vault stats

# Resumably download & index by category (or --category all) on CPU
python -m ancestor.canon_vault fetch --category Theology --limit 25 --workers 4
python -m ancestor.canon_vault fetch --category all --workers 4

# Search indexed passages (or search offline catalog metadata)
python -m ancestor.canon_vault search "subjective theory of value" --category Economics

# Import any local TXT / MD / HTML / EPUB / PDF copy into a canonical work slot
python -m ancestor.canon_vault import --id CANON-ECON-001 --file /path/to/menger.epub

# Optional: feed downloaded books into IKE's zero-training Hopfield/kNN token memory
python -m ancestor.canon_vault build-knn --ike ike-sovereign.ike --out ~/.ike/knn_memory.iknn
```

Inside IKE chat, use `/vault-stats`, `/vault-catalog [category|query]`, `/vault <query>`, and `/vault-fetch <category|CANON-ID> [limit]`. (Optional PDF text extraction uses system `pdftotext` or `pip install pypdf`; EPUB, TXT, HTML, Gutenberg, and Archive.org texts work with pure Python stdlib.)


### IKE Pocket for KaiOS Flip Phones (`packaging/kaios/`)

Run IKE **100% offline and air-gapped** directly on a **KaiOS 2.5 or KaiOS 3.0 flip phone** (240×320 D-pad + softkeys, zero network permissions, `connect-src 'none'`, zero cloud servers, zero laptop tethering):

- **Direct Downloads:** [**IKE-Pocket-KaiOS-v2.5.zip**](https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-pocket-kaios-v1.0.0/IKE-Pocket-KaiOS-v2.5.zip) · [**IKE-Pocket-KaiOS-v3.0.zip**](https://github.com/TomeyGeneralCompany/IKE/releases/download/ike-pocket-kaios-v1.0.0/IKE-Pocket-KaiOS-v3.0.zip) ([Release Page](https://github.com/TomeyGeneralCompany/IKE/releases/tag/ike-pocket-kaios-v1.0.0))
- **Deep 500-Work Offline Vault On-Device:** Packs **16,617 deep passages across 433 indexed books** (all 500 canonical works cataloged across Theology, Philosophy, Economics, Mathematics, and Physics) into 5 compressed category shards with Porter-lite stemming, concept expansion, author-targeted retrieval, side-by-side comparisons (`compare Calvin and Aquinas on faith`), and multi-turn follow-ups (`more`, `what about Aquinas?`).
- **Exact Symbolic & Formal Logic Engine On-Device:** Permanently anchored to IKE's three owner axioms (`honor God`, `love your kin`, `defeat your enemies`) and Tomey household kinship rules, with a Datalog forward-chaining prover (`/teach`, `/prove`, `/kb`), exact propositional truth-table & counterexample solver (`C -> M; M -> P; not P; therefore not C`), categorical syllogism checker, `/calc` exact arithmetic, and persistent local notes (`/remember`).
- **Build Locally:** `./packaging/kaios/build-kaios.sh`
