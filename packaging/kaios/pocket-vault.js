/* IKE Pocket — Offline BM25 Canon Vault Engine for KaiOS 2.5 + 3.0 */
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
    book: 1, books: 1, work: 1, works: 1, vault: 1, canon: 1
  };

  function tokenize(text) {
    var raw = String(text || "").toLowerCase().match(/[a-z0-9]{3,}/g) || [];
    var out = [];
    for (var i = 0; i < raw.length; i++) {
      var w = raw[i];
      if (!STOPWORDS[w]) {
        out.push(w);
      }
    }
    return out;
  }

  function PocketVault(data) {
    var src = data || (typeof window !== "undefined" && window.IKE_POCKET_CANON) || { works: [] };
    this.works = src.works || [];
    this.excerptCount = src.excerpt_count || 0;
    this.catalogCount = src.catalog_count || this.works.length;
    this.df = {};
    this.docLen = [];
    this.tf = [];
    this.avgLen = 1;
    this._buildIndex();
  }

  PocketVault.prototype._buildIndex = function () {
    var totalLen = 0;
    var n = this.works.length;
    for (var i = 0; i < n; i++) {
      var w = this.works[i];
      var combined = (w.t || "") + " " + (w.a || "") + " " + (w.c || "") + " " + (w.x || "");
      var toks = tokenize(combined);
      var freqs = {};
      for (var j = 0; j < toks.length; j++) {
        var tok = toks[j];
        freqs[tok] = (freqs[tok] || 0) + 1;
      }
      var k;
      for (k in freqs) {
        if (Object.prototype.hasOwnProperty.call(freqs, k)) {
          this.df[k] = (this.df[k] || 0) + 1;
        }
      }
      this.tf.push(freqs);
      this.docLen.push(toks.length);
      totalLen += toks.length;
    }
    this.avgLen = n > 0 ? Math.max(1, totalLen / n) : 1;
  };

  PocketVault.prototype.stats = function () {
    var cats = {};
    var withExcerpt = 0;
    for (var i = 0; i < this.works.length; i++) {
      var w = this.works[i];
      var c = w.c || "General";
      if (!cats[c]) {
        cats[c] = { total: 0, excerpts: 0 };
      }
      cats[c].total += 1;
      if (w.x && w.x.length > 0) {
        cats[c].excerpts += 1;
        withExcerpt += 1;
      }
    }
    return {
      totalWorks: this.works.length,
      excerptWorks: withExcerpt,
      byCategory: cats
    };
  };

  PocketVault.prototype.search = function (query, category, limit) {
    var qTokens = tokenize(query);
    if (!qTokens.length) {
      return [];
    }
    var uniqueQ = [];
    var seen = {};
    for (var u = 0; u < qTokens.length; u++) {
      if (!seen[qTokens[u]]) {
        seen[qTokens[u]] = 1;
        uniqueQ.push(qTokens[u]);
      }
    }
    var n = this.works.length;
    var k1 = 1.5;
    var b = 0.75;
    var catLower = category && category.toLowerCase() !== "all" ? category.toLowerCase() : "";
    var scored = [];

    for (var i = 0; i < n; i++) {
      var w = this.works[i];
      if (catLower && String(w.c || "").toLowerCase() !== catLower) {
        continue;
      }
      var freqs = this.tf[i];
      var dl = this.docLen[i];
      var score = 0;
      var matched = 0;
      var metaLower = ((w.t || "") + " " + (w.a || "")).toLowerCase();
      for (var t = 0; t < uniqueQ.length; t++) {
        var term = uniqueQ[t];
        var tf = freqs[term] || 0;
        if (tf > 0) {
          matched += 1;
          var df = this.df[term] || 1;
          var idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
          score += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / this.avgLen))));
          if (metaLower.indexOf(term) !== -1) {
            score += 1.25;
          }
        }
      }
      if (matched > 0) {
        if (w.x && w.x.length > 0) {
          score += 0.6;
        }
        scored.push({ work: w, score: Math.round(score * 100) / 100, matched: matched });
      }
    }

    scored.sort(function (a, b) {
      if (b.matched !== a.matched) {
        return b.matched - a.matched;
      }
      return b.score - a.score;
    });

    return scored.slice(0, limit || 5);
  };

  PocketVault.prototype.bestSentences = function (text, query, maxSentences) {
    if (!text) {
      return "";
    }
    var qTokens = tokenize(query);
    var sents = String(text).split(/(?<=[.!?])\s+/);
    if (sents.length <= 2) {
      return text.slice(0, 320);
    }
    var scored = [];
    for (var i = 0; i < sents.length; i++) {
      var s = sents[i].trim();
      if (s.length < 30) {
        continue;
      }
      var low = s.toLowerCase();
      var hits = 0;
      for (var t = 0; t < qTokens.length; t++) {
        if (low.indexOf(qTokens[t]) !== -1) {
          hits += 1;
        }
      }
      scored.push({ idx: i, hits: hits, s: s });
    }
    scored.sort(function (a, b) { return b.hits - a.hits || a.idx - b.idx; });
    var picked = scored.slice(0, maxSentences || 2);
    picked.sort(function (a, b) { return a.idx - b.idx; });
    var out = picked.map(function (p) { return p.s; }).join(" ");
    if (out.length > 340) {
      out = out.slice(0, 337) + "...";
    }
    return out;
  };

  PocketVault.prototype.listByCategory = function (category, limit) {
    var catLower = category && category.toLowerCase() !== "all" ? category.toLowerCase() : "";
    var out = [];
    for (var i = 0; i < this.works.length; i++) {
      var w = this.works[i];
      if (!catLower || String(w.c || "").toLowerCase() === catLower) {
        out.push(w);
        if (out.length >= (limit || 30)) {
          break;
        }
      }
    }
    return out;
  };

  var api = { PocketVault: PocketVault, tokenize: tokenize };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.IKEVault = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
