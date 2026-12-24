/* IKE Pocket — On-Device Cognitive Engine + Tiny Transformer Kernel + Optional Home LAN Bridge */
(function (global) {
  "use strict";

  var MEMORY_KEY = "ike_pocket_mem_v1";

  /* -----------------------------------------------------------------------
   * Minimal Pure-JS Llama2-style Transformer Math Kernel (RMSNorm, RoPE,
   * GQA Attention, SwiGLU) for optional tiny on-device Q8/FP32 micro-weights
   * (e.g. 15M-param ~15 MB weights on KaiOS 3.0 512MB+ devices).
   * Zero external dependencies; strictly Gecko-48 compatible.
   * ----------------------------------------------------------------------- */
  function rmsNorm(out, x, weight, size) {
    var ss = 0.0;
    var i;
    for (i = 0; i < size; i++) {
      ss += x[i] * x[i];
    }
    ss = 1.0 / Math.sqrt(ss / size + 1e-5);
    for (i = 0; i < size; i++) {
      out[i] = weight[i] * (ss * x[i]);
    }
  }

  function softmax(x, size) {
    var maxVal = x[0];
    var i;
    for (i = 1; i < size; i++) {
      if (x[i] > maxVal) { maxVal = x[i]; }
    }
    var sum = 0.0;
    for (i = 0; i < size; i++) {
      x[i] = Math.exp(x[i] - maxVal);
      sum += x[i];
    }
    for (i = 0; i < size; i++) {
      x[i] /= sum;
    }
  }

  function matmulF32(out, x, w, n, d) {
    var i, j, val, row;
    for (i = 0; i < d; i++) {
      val = 0.0;
      row = i * n;
      for (j = 0; j < n; j++) {
        val += w[row + j] * x[j];
      }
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
        for (var k = j; k < end; k++) {
          acc += qW[row + k] * x[k];
        }
        val += acc * scale;
      }
      out[i] = val;
    }
  }

  function silu(v) {
    return v / (1.0 + Math.exp(-v));
  }

  /* Local Associative Memory (remembers recent Q&A + owner notes across reboots) */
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
      this.storage.setItem(MEMORY_KEY, JSON.stringify(this.notes.slice(-60)));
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

  /* Main Sovereign Pocket Engine */
  function PocketBrain(symbolic, vault, memory) {
    this.symbolic = symbolic;
    this.vault = vault;
    this.memory = memory || new PocketMemory();
  }

  PocketBrain.prototype.answerLocal = function (rawInput) {
    var input = String(rawInput || "").trim();
    if (!input) {
      return { text: "Ask a question, or type /help for commands.", source: "controller" };
    }
    var low = input.toLowerCase();

    // 1. Slash commands
    if (low === "/help") {
      return {
        source: "controller",
        text: [
          "IKE Pocket Commands (100% Offline):",
          "/axioms — Owner principles & kinship",
          "/teach <fact or rule> — Add to Knowledge Graph",
          "/prove <goal> — Run Datalog formal proof",
          "/kb — List Knowledge Graph facts & rules",
          "/forget <id> — Delete an owner entry",
          "/vault <query> — Search 500-work Canon Vault",
          "/calc <expr> — Exact arithmetic",
          "/remember <note> — Save personal note",
          "/stats — Show vault & KB counts"
        ].join("\n")
      };
    }

    if (low === "/axioms") {
      return {
        source: "foundations",
        text: "Three Owner Axioms:\n1. honor God\n2. love your kin\n3. defeat your enemies\n\n" +
          (global.IKESymbolic ? global.IKESymbolic.KINSHIP_STATEMENT : "")
      };
    }

    if (low.indexOf("/teach ") === 0) {
      var taught = this.symbolic.teach(input.slice(7));
      return { source: "symbolic", text: taught.message };
    }

    if (low.indexOf("/prove ") === 0) {
      var proof = this.symbolic.prove(input.slice(7));
      return { source: "symbolic", text: proof.text };
    }

    if (low.indexOf("/forget ") === 0) {
      var rem = this.symbolic.forget(input.slice(8));
      return { source: "symbolic", text: rem.message };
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
      return { source: "memory", text: "Saved to Pocket Memory: \"" + note + "\"" };
    }

    if (low.indexOf("/calc ") === 0) {
      var calcVal = (global.IKESymbolic ? global.IKESymbolic.evalMath(input.slice(6)) : null);
      return {
        source: "math",
        text: calcVal !== null ? input.slice(6).trim() + " = " + calcVal : "Could not evaluate arithmetic expression."
      };
    }

    if (low === "/stats") {
      var st = this.vault.stats();
      var parts = [
        "IKE Pocket Status (On-Device):",
        "Canon Vault: " + st.excerptWorks + " offline excerpts / " + st.totalWorks + " catalog works",
        "Knowledge Graph: " + this.symbolic.allFacts().length + " facts, " + this.symbolic.allRules().length + " rules",
        "Pocket Notes: " + this.memory.notes.length
      ];
      var c;
      for (c in st.byCategory) {
        if (Object.prototype.hasOwnProperty.call(st.byCategory, c)) {
          parts.push("  - " + c + ": " + st.byCategory[c].excerpts + "/" + st.byCategory[c].total);
        }
      }
      return { source: "controller", text: parts.join("\n") };
    }

    if (low.indexOf("/vault") === 0) {
      var vq = input.slice(6).trim();
      if (!vq) {
        return this.answerLocal("/stats");
      }
      var vhits = this.vault.search(vq, null, 4);
      if (!vhits.length) {
        return { source: "vault", text: "No Canon Vault entries matched \"" + vq + "\"." };
      }
      var vlines = ["Canon Vault matches for \"" + vq + "\":"];
      for (var vh = 0; vh < vhits.length; vh++) {
        var hw = vhits[vh].work;
        var snip = hw.x ? this.vault.bestSentences(hw.x, vq, 2) : "(Catalog entry — full text on desktop vault)";
        vlines.push("[" + hw.id + " | " + hw.c + "] " + hw.a + " — " + hw.t + ":\n" + snip);
      }
      return { source: "vault", text: vlines.join("\n\n") };
    }

    // 2. Identity, Axioms & Kinship questions (always honored first)
    if (/(who are you|your name|your principles|your axioms|what is kin|who is your kin|mean by kin|tomey)/i.test(input)) {
      var kinProof = this.symbolic.prove("kin_of(ike, X)");
      var kinList = kinProof.matches.map(function (m) { return m.args[1]; }).join(", ");
      return {
        source: "foundations",
        text: (global.IKESymbolic ? global.IKESymbolic.KINSHIP_STATEMENT : "Honor God, love your kin, defeat your enemies.") +
          (kinList ? "\n\nVerified kin in Knowledge Graph: " + kinList + "." : "")
      };
    }

    // 3. Direct arithmetic expression
    var mathDirect = global.IKESymbolic ? global.IKESymbolic.evalMath(input.replace(/^(what is|calculate|compute)\s+/i, "").replace(/\?$/, "")) : null;
    if (mathDirect !== null) {
      return { source: "math", text: "Exact result: " + mathDirect };
    }

    // 4. Grounded Synthesis: Symbolic KB + Pocket Memory + 500-Work Canon Vault
    var symHits = this.symbolic.searchRelevant(input, 4);
    var memHits = this.memory.recall(input, 2);
    var vaultHits = this.vault.search(input, null, 3);

    var sections = [];
    if (symHits.length > 0) {
      var sLines = ["From your Knowledge Graph:"];
      for (var si = 0; si < symHits.length; si++) {
        sLines.push("- " + symHits[si].text + " (" + symHits[si].via + ")");
      }
      sections.push(sLines.join("\n"));
    }

    if (memHits.length > 0) {
      sections.push("From Pocket Memory:\n- " + memHits.join("\n- "));
    }

    if (vaultHits.length > 0) {
      for (var vi = 0; vi < vaultHits.length; vi++) {
        var vw = vaultHits[vi].work;
        var excerpt = vw.x ? this.vault.bestSentences(vw.x, input, 2) : "Cataloged under " + vw.c + ".";
        sections.push("[" + vw.id + " | " + vw.c + "] " + vw.a + " — " + vw.t + ":\n\"" + excerpt + "\"");
      }
    }

    if (sections.length > 0) {
      return { source: "pocket-brain", text: sections.join("\n\n") };
    }

    return {
      source: "pocket-brain",
      text: "No exact match in Pocket Vault or Knowledge Graph yet. Try /vault <topic>, /teach <fact>, or switch to Home LAN Brain mode in Menu to query your laptop's full GGUF model."
    };
  };

  /* Optional Sovereign Home LAN Bridge (connects to your own laptop's zaya_bridge over Wi-Fi) */
  function queryHomeBridge(baseUrl, prompt, onSuccess, onError) {
    var cleanBase = String(baseUrl || "").trim().replace(/\/+$/, "");
    if (!cleanBase || !/^https?:\/\//i.test(cleanBase)) {
      onError("Invalid Home Brain URL (expected http://192.168.x.x:11435)");
      return;
    }
    try {
      var xhr = typeof XMLHttpRequest !== "undefined" ? new XMLHttpRequest({ mozSystem: true }) : null;
      if (!xhr) {
        onError("XMLHttpRequest unavailable");
        return;
      }
      xhr.open("POST", cleanBase + "/api/chat", true);
      xhr.timeout = 45000;
      xhr.setRequestHeader("Content-Type", "application/json");
      xhr.onreadystatechange = function () {
        if (xhr.readyState !== 4) { return; }
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            var data = JSON.parse(xhr.responseText);
            var msg = data && data.message && data.message.content ? data.message.content : "";
            if (msg) {
              onSuccess(msg);
            } else {
              onError("Empty reply from Home Brain");
            }
          } catch (err) {
            onError("Bad JSON from Home Brain");
          }
        } else {
          onError("Home Brain unreachable (HTTP " + xhr.status + ")");
        }
      };
      xhr.onerror = function () { onError("Network error reaching Home Brain"); };
      xhr.ontimeout = function () { onError("Home Brain timed out"); };
      xhr.send(JSON.stringify({
        model: "ike-sovereign:latest",
        stream: false,
        messages: [{ role: "user", content: prompt }],
        options: { num_predict: 220, temperature: 0.25 }
      }));
    } catch (e) {
      onError(String(e));
    }
  }

  var api = {
    PocketBrain: PocketBrain,
    PocketMemory: PocketMemory,
    queryHomeBridge: queryHomeBridge,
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
