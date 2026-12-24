/* IKE Pocket — 100% Offline Sovereign Flip-Phone Reasoning & Synthesis Engine
 * Zero network calls. Zero cloud servers. Zero laptop tethering.
 * Runs entirely on-device using Axioms + Kinship + Datalog/Propositional Prover +
 * 16,617 deep passages from the 500-Work Canon Vault + persistent Pocket Memory.
 */
(function (global) {
  "use strict";

  var MEMORY_KEY = "ike_pocket_mem_v1";

  var KNOWN_AUTHORS = [
    "menger", "mises", "rothbard", "bastiat", "smith", "ricardo", "hayek", "bohm", "hazlitt", "hoppe",
    "calvin", "augustine", "aquinas", "luther", "edwards", "spurgeon", "owen", "knox", "athanasius",
    "anselm", "bunyan", "bavinck", "berkhof", "macgregor", "hooker", "warfield", "hodge",
    "plato", "aristotle", "socrates", "locke", "kant", "hume", "descartes", "spinoza", "leibniz",
    "bacon", "mill", "marcus", "aurelius", "epictetus", "seneca", "cicero", "boethius", "pascal",
    "euclid", "euler", "gauss", "newton", "maxwell", "feynman", "heisenberg", "einstein", "dirac",
    "tong", "lagrange", "galileo", "faraday", "boyle", "planck", "boltzmann", "schrodinger"
  ];

  /* Pure-JS quantized & F32 tensor math primitives for compact local models */
  function rmsNorm(out, x, weight, size) {
    var ss = 0.0;
    var i;
    for (i = 0; i < size; i++) { ss += x[i] * x[i]; }
    ss = 1.0 / Math.sqrt(ss / size + 1e-5);
    for (i = 0; i < size; i++) { out[i] = weight[i] * (ss * x[i]); }
  }

  function softmax(x, size) {
    var maxVal = x[0];
    var i;
    for (i = 1; i < size; i++) { if (x[i] > maxVal) { maxVal = x[i]; } }
    var sum = 0.0;
    for (i = 0; i < size; i++) { x[i] = Math.exp(x[i] - maxVal); sum += x[i]; }
    for (i = 0; i < size; i++) { x[i] /= sum; }
  }

  function matmulF32(out, x, w, n, d) {
    var i, j, val, row;
    for (i = 0; i < d; i++) {
      val = 0.0;
      row = i * n;
      for (j = 0; j < n; j++) { val += w[row + j] * x[j]; }
      out[i] = val;
    }
  }

  function matmulQ8(out, x, qW, scales, groupSize, n, d) {
    var i, j, g, val, row, scale;
    for (i = 0; i < d; i++) {
      val = 0.0;
      row = i * n;
      for (j = 0; j < n; j += groupSize) {
        g = ((row + j) / groupSize) | 0;
        scale = scales[g];
        var end = j + groupSize < n ? j + groupSize : n;
        var acc = 0.0;
        for (var k = j; k < end; k++) { acc += qW[row + k] * x[k]; }
        val += acc * scale;
      }
      out[i] = val;
    }
  }

  function silu(v) { return v / (1.0 + Math.exp(-v)); }

  function PocketMemory(storage) {
    this.storage = storage || (typeof localStorage !== "undefined" ? localStorage : null);
    this.notes = [];
    this._load();
  }

  PocketMemory.prototype._load = function () {
    if (!this.storage) { return; }
    try {
      var raw = this.storage.getItem(MEMORY_KEY);
      if (raw) {
        var arr = JSON.parse(raw);
        if (Array.isArray(arr)) { this.notes = arr; }
      }
    } catch (e) {}
  };

  PocketMemory.prototype._save = function () {
    if (!this.storage) { return; }
    try {
      this.storage.setItem(MEMORY_KEY, JSON.stringify(this.notes.slice(-100)));
    } catch (e) {}
  };

  PocketMemory.prototype.remember = function (text) {
    var clean = String(text || "").trim();
    if (!clean) { return; }
    this.notes.push({ text: clean, ts: Date.now() });
    this._save();
  };

  PocketMemory.prototype.recall = function (query, limit) {
    var toks = String(query || "").toLowerCase().match(/[a-z0-9]{3,}/g) || [];
    if (!toks.length || !this.notes.length) { return []; }
    var scored = [];
    for (var i = 0; i < this.notes.length; i++) {
      var low = this.notes[i].text.toLowerCase();
      var hits = 0;
      for (var t = 0; t < toks.length; t++) {
        if (low.indexOf(toks[t]) !== -1) { hits += 1; }
      }
      if (hits > 0) { scored.push({ hits: hits, note: this.notes[i] }); }
    }
    scored.sort(function (a, b) { return b.hits - a.hits || b.note.ts - a.note.ts; });
    return scored.slice(0, limit || 3).map(function (s) { return s.note.text; });
  };

  function detectAuthorHint(input) {
    var low = String(input || "").toLowerCase();
    for (var i = 0; i < KNOWN_AUTHORS.length; i++) {
      var re = new RegExp("\\b" + KNOWN_AUTHORS[i] + "\\b", "i");
      if (re.test(low)) {
        return KNOWN_AUTHORS[i];
      }
    }
    return null;
  }

  function detectCategoryHint(input) {
    var low = String(input || "").toLowerCase();
    if (/\b(economics|economic|mises|menger|rothbard|inflation|market|money|price|capital|praxeology)\b/.test(low)) {
      return "Economics";
    }
    if (/\b(theology|scripture|bible|calvin|augustine|aquinas|luther|grace|faith|sin|gospel|trinity|god)\b/.test(low)) {
      return "Theology";
    }
    if (/\b(philosophy|plato|aristotle|kant|locke|virtue|ethics|metaphysics|epistemology|stoic)\b/.test(low)) {
      return "Philosophy";
    }
    if (/\b(mathematics|math|euclid|euler|gauss|algebra|calculus|theorem|matrix|eigenvalue|geometry|topology)\b/.test(low)) {
      return "Mathematics";
    }
    if (/\b(physics|quantum|relativity|newton|maxwell|feynman|heisenberg|thermodynamics|entropy|gravity|electromagnetism)\b/.test(low)) {
      return "Physics";
    }
    return null;
  }

  function PocketBrain(symbolic, vault, memory) {
    this.symbolic = symbolic;
    this.vault = vault;
    this.memory = memory || new PocketMemory();
    this.lastTopic = "";
    this.seenPassages = {};
  }

  PocketBrain.prototype._composeFromHits = function (query, hits, symHits, memHits, heading) {
    var lines = [];
    if (heading) { lines.push(heading); }

    if (symHits && symHits.length > 0) {
      lines.push("Verified Knowledge Graph:");
      for (var s = 0; s < symHits.length; s++) {
        lines.push("• " + symHits[s].text + " (" + symHits[s].via + ")");
      }
    }
    if (memHits && memHits.length > 0) {
      lines.push("Personal Notes:");
      for (var m = 0; m < memHits.length; m++) {
        lines.push("• " + memHits[m]);
      }
    }

    if (hits && hits.length > 0) {
      // Synthesize top non-redundant sentences first as a direct answer
      var synth = [];
      var citations = [];
      for (var i = 0; i < hits.length; i++) {
        var p = hits[i].passage;
        this.seenPassages[p.id + ":" + p.k] = 1;
        var best = this.vault.bestSentences(p.x, query, i === 0 ? 2 : 1);
        if (best) {
          synth.push(best);
          citations.push("[" + p.id + " | " + p.c + "] " + p.a + " — " + p.t);
        }
      }
      if (synth.length > 0) {
        lines.push(synth.join("\n\n"));
      }
      if (citations.length > 0) {
        lines.push("Sources:\n" + citations.join("\n"));
      }
    }
    return lines.join("\n\n");
  };

  PocketBrain.prototype.answer = function (rawInput) {
    var input = String(rawInput || "").trim();
    if (!input) {
      return { text: "Ask anything across Theology, Philosophy, Economics, Math, or Physics—or type /help.", source: "ike" };
    }
    var low = input.toLowerCase();

    // 1. Built-in commands
    if (low === "/help") {
      return {
        source: "ike",
        text: [
          "IKE Pocket (100% Offline Flip-Phone Brain):",
          "• Ask any question — searches 16,617 passages across 500 works",
          "• Ask 'more' — dig deeper on the current topic",
          "• Compare X and Y — side-by-side synthesis from the vault",
          "/axioms — Owner axioms & Tomey kinship",
          "/teach <fact or rule> — Add to Knowledge Graph",
          "/prove <goal or argument> — Datalog & formal logic prover",
          "/kb — View Knowledge Graph",
          "/forget <id> — Remove an owner entry",
          "/vault <query> — Direct Canon Vault search",
          "/calc <expr> — Exact arithmetic",
          "/remember <note> — Save personal note",
          "/stats — Library & KB totals"
        ].join("\n")
      };
    }

    if (low === "/axioms") {
      var kinStmt = global.IKESymbolic ? global.IKESymbolic.KINSHIP_STATEMENT : "";
      return {
        source: "foundations",
        text: "Owner Three Axioms:\n1. honor God\n2. love your kin\n3. defeat your enemies\n\n" + kinStmt
      };
    }

    if (low.indexOf("/teach ") === 0) {
      return { source: "symbolic", text: this.symbolic.teach(input.slice(7)).message };
    }

    if (low.indexOf("/prove ") === 0) {
      return { source: "logic", text: this.symbolic.prove(input.slice(7)).text };
    }

    if (low.indexOf("/forget ") === 0) {
      return { source: "symbolic", text: this.symbolic.forget(input.slice(8)).message };
    }

    if (low === "/kb") {
      var facts = this.symbolic.allFacts();
      var rules = this.symbolic.allRules();
      var lines = ["Knowledge Graph (" + facts.length + " facts, " + rules.length + " rules):"];
      for (var i = 0; i < facts.length; i++) {
        lines.push("#" + facts[i].id + " " + facts[i].pred + "(" + facts[i].args.join(", ") + ") [" + facts[i].source + "]");
      }
      for (var r = 0; r < rules.length; r++) {
        lines.push("R#" + rules[r].id + " " + rules[r].raw);
      }
      return { source: "symbolic", text: lines.join("\n") };
    }

    if (low.indexOf("/remember ") === 0) {
      var note = input.slice(10).trim();
      this.memory.remember(note);
      return { source: "memory", text: "Saved offline to Pocket Memory: \"" + note + "\"" };
    }

    if (low.indexOf("/calc ") === 0) {
      var calcVal = global.IKESymbolic ? global.IKESymbolic.evalMath(input.slice(6)) : null;
      return {
        source: "math",
        text: calcVal !== null ? input.slice(6).trim() + " = " + calcVal : "Could not evaluate expression."
      };
    }

    if (low === "/stats") {
      var st = this.vault.stats();
      var parts = [
        "IKE Pocket — 100% Offline Air-Gapped Brain",
        "Canon Vault: " + st.totalPassages + " deep passages across " + st.indexedWorks + "/" + st.totalWorks + " works",
        "Indexed Terms: " + st.vocabTerms,
        "Knowledge Graph: " + this.symbolic.allFacts().length + " facts, " + this.symbolic.allRules().length + " rules",
        "Personal Notes: " + this.memory.notes.length
      ];
      var c;
      for (c in st.byCategory) {
        if (Object.prototype.hasOwnProperty.call(st.byCategory, c)) {
          parts.push("  - " + c + ": " + st.byCategory[c].passages + " passages (" + st.byCategory[c].indexed + "/" + st.byCategory[c].total + " books)");
        }
      }
      return { source: "ike", text: parts.join("\n") };
    }

    if (low.indexOf("/vault") === 0) {
      var vq = input.slice(6).trim();
      if (!vq) { return this.answer("/stats"); }
      this.lastTopic = vq;
      this.seenPassages = {};
      var vhits = this.vault.search(vq, null, 4);
      if (!vhits.length) {
        return { source: "vault", text: "No offline passages matched \"" + vq + "\". Try broader keywords." };
      }
      return { source: "vault", text: this._composeFromHits(vq, vhits, [], [], null) };
    }

    // 2. Axioms, Kinship & Identity
    if (/(who are you|your name|your principles|your axioms|what is kin|who is your kin|mean by kin|tomey)/i.test(input)) {
      var kinProof = this.symbolic.prove("kin_of(ike, X)");
      var kinList = kinProof.matches.map(function (m) { return m.args[1]; }).join(", ");
      return {
        source: "foundations",
        text: (global.IKESymbolic ? global.IKESymbolic.KINSHIP_STATEMENT : "Honor God, love your kin, defeat your enemies.") +
          (kinList ? "\n\nVerified kin in Knowledge Graph: " + kinList + "." : "")
      };
    }

    // 3. Direct formal argument ("... therefore ...")
    if (/\btherefore\b/i.test(input) && global.IKESymbolic) {
      var argRes = global.IKESymbolic.solvePropositionalArgument(input);
      if (argRes) {
        return { source: "logic", text: argRes.text };
      }
    }

    // 4. Direct arithmetic
    var mathDirect = global.IKESymbolic ? global.IKESymbolic.evalMath(input.replace(/^(what is|calculate|compute|solve)\s+/i, "").replace(/\?$/, "")) : null;
    if (mathDirect !== null) {
      return { source: "math", text: "Exact result: " + mathDirect };
    }

    // 5. Conversational follow-up ("more", "go deeper", "continue", "what about X?")
    if (/^(more|tell me more|go deeper|continue|keep going|elaborate|next)\b/i.test(low) && this.lastTopic) {
      var deeperHits = this.vault.search(this.lastTopic, null, 3, null, this.seenPassages);
      if (deeperHits.length > 0) {
        return {
          source: "ike",
          text: this._composeFromHits(this.lastTopic, deeperHits, [], [], "Continuing on \"" + this.lastTopic + "\":")
        };
      }
      return { source: "ike", text: "You have reached the end of the top offline passages on \"" + this.lastTopic + "\". Ask a new question or refine the angle." };
    }

    var followAuthor = /^what about\s+([a-zA-Z\s]{2,25})[?]?$/i.exec(input);
    if (followAuthor && this.lastTopic) {
      var targetA = followAuthor[1].trim();
      var fHits = this.vault.search(this.lastTopic + " " + targetA, null, 3, targetA);
      if (!fHits.length) {
        fHits = this.vault.search(this.lastTopic + " " + targetA, null, 3);
      }
      if (fHits.length > 0) {
        return {
          source: "ike",
          text: this._composeFromHits(this.lastTopic, fHits, [], [], targetA + " on \"" + this.lastTopic + "\":")
        };
      }
    }

    // 6. Comparison queries ("compare X and Y" / "X vs Y")
    var cmp = /^(?:compare\s+)(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+?)[?]?$/i.exec(input) ||
              /^(.+?)\s+(?:vs\.?|versus)\s+(.+?)[?]?$/i.exec(input);
    if (cmp) {
      var leftT = cmp[1].trim();
      var rightT = cmp[2].trim();
      this.lastTopic = leftT + " " + rightT;
      this.seenPassages = {};
      var lHits = this.vault.search(leftT, null, 2);
      var rHits = this.vault.search(rightT, null, 2);
      if (lHits.length || rHits.length) {
        var cmpOut = ["Comparison: " + leftT + " vs. " + rightT];
        if (lHits.length) {
          var lp = lHits[0].passage;
          cmpOut.push("1) " + leftT + ":\n" + this.vault.bestSentences(lp.x, leftT, 2) + "\n[" + lp.id + "] " + lp.a + " — " + lp.t);
        }
        if (rHits.length) {
          var rp = rHits[0].passage;
          cmpOut.push("2) " + rightT + ":\n" + this.vault.bestSentences(rp.x, rightT, 2) + "\n[" + rp.id + "] " + rp.a + " — " + rp.t);
        }
        return { source: "ike", text: cmpOut.join("\n\n") };
      }
    }

    // 7. Full Offline Synthesis across Knowledge Graph + Personal Memory + 16,617 Canon Passages
    this.lastTopic = input;
    this.seenPassages = {};

    var symHits = this.symbolic.searchRelevant(input, 4);
    var memHits = this.memory.recall(input, 2);
    var authorHint = detectAuthorHint(input);
    var catHint = detectCategoryHint(input);

    var vaultHits = [];
    if (authorHint) {
      vaultHits = this.vault.search(input, null, 3, authorHint);
    }
    if (vaultHits.length < 2 && catHint) {
      var catHits = this.vault.search(input, catHint, 3);
      for (var ch = 0; ch < catHits.length; ch++) {
        vaultHits.push(catHits[ch]);
      }
    }
    if (vaultHits.length < 3) {
      var broadHits = this.vault.search(input, null, 3);
      var seenW = {};
      var merged = [];
      var combined = vaultHits.concat(broadHits);
      for (var ci = 0; ci < combined.length; ci++) {
        var wid = combined[ci].passage.id;
        if (!seenW[wid]) {
          seenW[wid] = 1;
          merged.push(combined[ci]);
          if (merged.length >= 3) { break; }
        }
      }
      vaultHits = merged;
    }

    if (symHits.length || memHits.length || vaultHits.length) {
      return {
        source: "ike",
        text: this._composeFromHits(input, vaultHits, symHits, memHits, null)
      };
    }

    // Fallback: search catalog titles/authors even if rare term wasn't in body passages
    var catMatches = this.vault.listWorks(null, input, 4);
    if (catMatches.length) {
      var cl = ["Matching works in your 500-Work Offline Catalog:"];
      for (var cm = 0; cm < catMatches.length; cm++) {
        cl.push("• [" + catMatches[cm].id + " | " + catMatches[cm].c + "] " + catMatches[cm].a + " — " + catMatches[cm].t);
      }
      return { source: "vault", text: cl.join("\n") };
    }

    return {
      source: "ike",
      text: "No direct passage matched those exact words in the 16,617-passage offline library. Try rephrasing with key terms, an author name (e.g. Mises, Calvin, Plato, Euclid, Feynman), or /teach to add new facts."
    };
  };

  var api = {
    PocketBrain: PocketBrain,
    PocketMemory: PocketMemory,
    kernel: {
      rmsNorm: rmsNorm,
      softmax: softmax,
      matmulF32: matmulF32,
      matmulQ8: matmulQ8,
      silu: silu
    }
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.IKEBrain = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
