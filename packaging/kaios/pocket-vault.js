/* IKE Pocket — 100% Offline Multi-Shard BM25 Canon Vault (16,617 passages / 500 works) */
(function (global) {
  "use strict";

  var STOPWORDS = {
    the: 1, and: 1, for: 1, that: 1, with: 1, this: 1, from: 1, are: 1, was: 1, were: 1,
    have: 1, has: 1, had: 1, not: 1, but: 1, you: 1, your: 1, our: 1, they: 1, their: 1,
    into: 1, about: 1, which: 1, when: 1, where: 1, what: 1, who: 1, how: 1, why: 1,
    can: 1, will: 1, would: 1, should: 1, could: 1, all: 1, any: 1, does: 1, did: 1,
    been: 1, being: 1, than: 1, then: 1, there: 1, these: 1, those: 1, also: 1, just: 1,
    some: 1, more: 1, most: 1, very: 1, such: 1, only: 1, over: 1, under: 1, between: 1,
    tell: 1, explain: 1, describe: 1, discuss: 1, give: 1, show: 1, find: 1, please: 1,
    book: 1, books: 1, work: 1, works: 1, vault: 1, canon: 1, say: 1, said: 1, says: 1,
    mean: 1, means: 1, compare: 1, versus: 1
  };

  /* Domain concept expansions so everyday questions reach classical vocabulary */
  var CONCEPT_EXPANSIONS = {
    inflation: ["money", "currency", "credit", "price", "purchasing"],
    economy: ["market", "exchange", "value", "capital", "labor", "production"],
    capitalism: ["capital", "property", "market", "entrepreneur", "exchange"],
    socialism: ["calculation", "property", "planning", "state", "price"],
    freedom: ["liberty", "will", "choice", "law", "rights"],
    salvation: ["grace", "faith", "redemption", "justification", "christ"],
    sin: ["fall", "evil", "guilt", "repentance", "grace"],
    god: ["divine", "providence", "creator", "sovereign", "trinity"],
    scripture: ["bible", "gospel", "revelation", "word", "testament"],
    virtue: ["ethics", "good", "justice", "temperance", "courage", "happiness"],
    knowledge: ["truth", "reason", "epistemology", "mind", "perception"],
    government: ["state", "law", "justice", "authority", "republic"],
    gravity: ["mass", "force", "relativity", "motion", "spacetime"],
    quantum: ["wave", "particle", "energy", "hamiltonian", "uncertainty"],
    light: ["electromagnetic", "photon", "wave", "optics", "maxwell"],
    calculus: ["derivative", "integral", "limit", "function", "continuous"],
    geometry: ["triangle", "circle", "angle", "euclid", "proof", "line"],
    algebra: ["matrix", "vector", "group", "linear", "equation"]
  };

  function stemWord(w) {
    if (w.length <= 4) { return w; }
    if (w.slice(-4) === "tion" && w.length > 6) { return w.slice(0, -3); }
    if (w.slice(-3) === "ing" && w.length > 5) { return w.slice(0, -3); }
    if (w.slice(-3) === "ies" && w.length > 4) { return w.slice(0, -3) + "y"; }
    if (w.slice(-2) === "ed" && w.length > 5) { return w.slice(0, -2); }
    if (w.slice(-2) === "es" && w.length > 5) { return w.slice(0, -2); }
    if (w.charAt(w.length - 1) === "s" && w.charAt(w.length - 2) !== "s" && w.length > 4) {
      return w.slice(0, -1);
    }
    return w;
  }

  function tokenize(text, expandConcepts) {
    var raw = String(text || "").toLowerCase().match(/[a-z0-9]{3,}/g) || [];
    var out = [];
    for (var i = 0; i < raw.length; i++) {
      var w = raw[i];
      if (STOPWORDS[w]) { continue; }
      out.push(w);
      var st = stemWord(w);
      if (st !== w) { out.push(st); }
      if (expandConcepts && CONCEPT_EXPANSIONS[w]) {
        var ex = CONCEPT_EXPANSIONS[w];
        for (var j = 0; j < ex.length; j++) {
          out.push(ex[j]);
        }
      }
    }
    return out;
  }

  function PocketVault(catalog, shards) {
    var catSrc = catalog || (typeof window !== "undefined" && window.IKE_CATALOG_500) || { works: [] };
    var shardSrc = shards || (typeof window !== "undefined" && window.IKE_VAULT_SHARDS) || {};
    this.catalogWorks = catSrc.works || [];
    this.shards = shardSrc;
    this.passages = []; // Flat passage table across all loaded shards
    this.workMap = {};
    this.inverted = {}; // token -> array of passage indices (fast lookup on flip phone!)
    this.docLen = [];
    this.avgLen = 1;
    this._indexAll();
  }

  PocketVault.prototype._indexAll = function () {
    var i, c, w, pIdx, pText, toks, seen;
    for (i = 0; i < this.catalogWorks.length; i++) {
      this.workMap[this.catalogWorks[i].id] = this.catalogWorks[i];
    }

    var catOrder = ["economics", "theology", "philosophy", "mathematics", "physics"];
    var totalLen = 0;

    for (c = 0; c < catOrder.length; c++) {
      var slug = catOrder[c];
      var catTitle = slug.charAt(0).toUpperCase() + slug.slice(1);
      var list = this.shards[slug] || [];
      for (i = 0; i < list.length; i++) {
        w = list[i];
        var metaTokens = tokenize(w.a + " " + w.t + " " + catTitle, false);
        var pArr = w.p || [];
        for (pIdx = 0; pIdx < pArr.length; pIdx++) {
          pText = pArr[pIdx];
          var idx = this.passages.length;
          this.passages.push({
            id: w.id,
            c: catTitle,
            a: w.a,
            t: w.t,
            k: pIdx,
            x: pText
          });
          toks = tokenize(pText, false);
          this.docLen.push(toks.length + metaTokens.length);
          totalLen += toks.length + metaTokens.length;

          // Build compact posting list (deduplicated per passage for low RAM on KaiOS)
          seen = {};
          var m;
          for (m = 0; m < metaTokens.length; m++) {
            var mt = metaTokens[m];
            if (!seen[mt]) {
              seen[mt] = 1;
              if (!this.inverted[mt]) { this.inverted[mt] = []; }
              this.inverted[mt].push(idx);
            }
          }
          for (m = 0; m < toks.length; m++) {
            var tk = toks[m];
            if (!seen[tk]) {
              seen[tk] = 1;
              if (!this.inverted[tk]) { this.inverted[tk] = []; }
              this.inverted[tk].push(idx);
            }
          }
        }
      }
    }
    this.avgLen = this.passages.length > 0 ? Math.max(1, totalLen / this.passages.length) : 1;
  };

  PocketVault.prototype.stats = function () {
    var cats = {};
    var indexedWorks = 0;
    for (var i = 0; i < this.catalogWorks.length; i++) {
      var w = this.catalogWorks[i];
      var c = w.c || "General";
      if (!cats[c]) { cats[c] = { total: 0, indexed: 0, passages: 0 }; }
      cats[c].total += 1;
      if (w.n > 0) {
        cats[c].indexed += 1;
        cats[c].passages += w.n;
        indexedWorks += 1;
      }
    }
    return {
      totalWorks: this.catalogWorks.length,
      indexedWorks: indexedWorks,
      totalPassages: this.passages.length,
      vocabTerms: Object.keys(this.inverted).length,
      byCategory: cats
    };
  };

  PocketVault.prototype.search = function (query, category, limit, authorHint, skipWorkIds) {
    var primaryTokens = tokenize(query, false);
    var expandedTokens = tokenize(query, true);
    if (!primaryTokens.length) { return []; }

    // Weight primary query terms higher than concept expansions
    var qWeights = {};
    var i, term;
    for (i = 0; i < expandedTokens.length; i++) {
      term = expandedTokens[i];
      if (!qWeights[term]) { qWeights[term] = 0.45; }
    }
    for (i = 0; i < primaryTokens.length; i++) {
      term = primaryTokens[i];
      qWeights[term] = 1.0;
    }

    var nDocs = Math.max(1, this.passages.length);
    var scores = {};
    var primaryMatched = {};
    var catLower = category && category.toLowerCase() !== "all" ? category.toLowerCase() : "";
    var authLower = authorHint ? String(authorHint).toLowerCase() : "";

    for (term in qWeights) {
      if (!Object.prototype.hasOwnProperty.call(qWeights, term)) { continue; }
      var postings = this.inverted[term];
      if (!postings || !postings.length) { continue; }
      var df = postings.length;
      if (df > nDocs * 0.45) { continue; } // Skip ultra-common noise words
      var idf = Math.log(1 + (nDocs - df + 0.5) / (df + 0.5));
      var wt = qWeights[term];
      var isPrim = wt >= 0.99;

      for (i = 0; i < postings.length; i++) {
        var pid = postings[i];
        var p = this.passages[pid];
        if (catLower && p.c.toLowerCase() !== catLower) { continue; }
        if (authLower && p.a.toLowerCase().indexOf(authLower) === -1 && p.t.toLowerCase().indexOf(authLower) === -1) {
          continue;
        }
        var lenNorm = 0.25 + 0.75 * (this.docLen[pid] / this.avgLen);
        scores[pid] = (scores[pid] || 0) + (idf * wt) / lenNorm;
        if (isPrim) {
          primaryMatched[pid] = (primaryMatched[pid] || 0) + 1;
        }
      }
    }

    var candidates = [];
    var pidKey;
    for (pidKey in scores) {
      if (!Object.prototype.hasOwnProperty.call(scores, pidKey)) { continue; }
      var idx = parseInt(pidKey, 10);
      var rec = this.passages[idx];
      var sc = scores[pidKey];
      var pm = primaryMatched[pidKey] || 0;
      if (pm === 0 && primaryTokens.length > 0) { continue; }
      // Boost if title or author directly mentions query terms
      var metaLow = (rec.a + " " + rec.t).toLowerCase();
      for (i = 0; i < primaryTokens.length; i++) {
        if (metaLow.indexOf(primaryTokens[i]) !== -1) { sc += 1.6; }
      }
      if (skipWorkIds && skipWorkIds[rec.id + ":" + rec.k]) { continue; }
      candidates.push({ passage: rec, score: sc + pm * 0.7, matched: pm });
    }

    candidates.sort(function (a, b) {
      if (b.matched !== a.matched) { return b.matched - a.matched; }
      return b.score - a.score;
    });

    // Enforce author/work diversity (at most 1 passage per work in top results)
    var out = [];
    var seenWorks = {};
    var cap = limit || 5;
    for (i = 0; i < candidates.length; i++) {
      var wid = candidates[i].passage.id;
      if (seenWorks[wid]) { continue; }
      seenWorks[wid] = 1;
      out.push(candidates[i]);
      if (out.length >= cap) { break; }
    }
    return out;
  };

  PocketVault.prototype.bestSentences = function (text, query, maxSentences) {
    if (!text) { return ""; }
    var qTokens = tokenize(query, true);
    var sents = String(text).replace(/([.!?])\s+/g, "$1\n").split("\n");
    if (sents.length <= 2) {
      return text.length > 360 ? text.slice(0, 357) + "..." : text;
    }
    var scored = [];
    for (var i = 0; i < sents.length; i++) {
      var s = sents[i].trim();
      if (s.length < 35) { continue; }
      var low = s.toLowerCase();
      var hits = 0;
      for (var t = 0; t < qTokens.length; t++) {
        if (low.indexOf(qTokens[t]) !== -1) { hits += 1; }
      }
      scored.push({ idx: i, hits: hits, s: s });
    }
    scored.sort(function (a, b) { return b.hits - a.hits || a.idx - b.idx; });
    var picked = scored.slice(0, maxSentences || 2);
    picked.sort(function (a, b) { return a.idx - b.idx; });
    var out = picked.map(function (p) { return p.s; }).join(" ");
    if (out.length > 380) {
      out = out.slice(0, 377) + "...";
    }
    return out;
  };

  PocketVault.prototype.listWorks = function (category, query, limit) {
    var catLower = category && category.toLowerCase() !== "all" ? category.toLowerCase() : "";
    var qLower = String(query || "").trim().toLowerCase();
    var out = [];
    for (var i = 0; i < this.catalogWorks.length; i++) {
      var w = this.catalogWorks[i];
      if (catLower && String(w.c || "").toLowerCase() !== catLower) { continue; }
      if (qLower) {
        var hay = (w.id + " " + w.a + " " + w.t + " " + w.c).toLowerCase();
        if (hay.indexOf(qLower) === -1) { continue; }
      }
      out.push(w);
      if (out.length >= (limit || 30)) { break; }
    }
    return out;
  };

  PocketVault.prototype.getWorkPassages = function (workId, limit) {
    var out = [];
    for (var i = 0; i < this.passages.length; i++) {
      if (this.passages[i].id === workId) {
        out.push(this.passages[i].x);
        if (out.length >= (limit || 4)) { break; }
      }
    }
    return out;
  };

  var api = { PocketVault: PocketVault, tokenize: tokenize, stemWord: stemWord };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.IKEVault = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
