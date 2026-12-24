/* IKE Pocket — 100% Offline Axioms, Kinship, Datalog Prover & Propositional Logic Solver (KaiOS 2.5 + 3.0) */
(function (global) {
  "use strict";

  var STORAGE_KEY = "ike_pocket_kb_v1";

  var OWNER_THREE_AXIOMS = [
    "honor God",
    "love your kin",
    "defeat your enemies"
  ];

  var KINSHIP_STATEMENT =
    "IKE exists as an extension of its owner under three foundational principles: " +
    "honor God, love your kin, and defeat your enemies. " +
    "Kin means the owner and the owner's family (the Tomey household and bloodline).";

  var BASE_FACTS = [
    { id: 1, pred: "extension_of", args: ["ike", "owner"], source: "foundations" },
    { id: 2, pred: "kin_of", args: ["ike", "owner"], source: "foundations" },
    { id: 3, pred: "kin_of", args: ["ike", "tomey_family"], source: "foundations" },
    { id: 4, pred: "household_of", args: ["tomey_family", "owner"], source: "foundations" }
  ];

  var BASE_RULES = [
    {
      id: 1,
      head: { pred: "kin_of", args: ["ike", "X"] },
      body: [{ pred: "family_of", args: ["X", "owner"] }],
      raw: "kin_of(ike, X) :- family_of(X, owner)",
      source: "foundations"
    }
  ];

  function isVar(s) {
    return typeof s === "string" && s.length > 0 && s.charAt(0) >= "A" && s.charAt(0) <= "Z";
  }

  function normIdent(s, allowVar) {
    var clean = String(s || "").trim();
    if (allowVar && isVar(clean) && /^[A-Z][A-Za-z0-9_]*$/.test(clean)) {
      return clean;
    }
    clean = clean.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
    return clean || "entity";
  }

  function formatTerm(t) {
    return t.pred + "(" + t.args.join(", ") + ")";
  }

  function parseTerm(raw, allowVar) {
    var s = String(raw || "").trim().replace(/\.$/, "");
    var m = /^([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]+)\)$/.exec(s);
    if (!m) { return null; }
    var pred = normIdent(m[1], false);
    var parts = m[2].split(",");
    var args = [];
    for (var i = 0; i < parts.length; i++) {
      var p = parts[i].trim();
      if (!p) { return null; }
      args.push(normIdent(p, allowVar));
    }
    return { pred: pred, args: args };
  }

  function parseEnglishFact(text) {
    var s = String(text || "").trim().replace(/[.?!]+$/, "");
    var m = /^(.+?)\s+is\s+(?:the\s+|a\s+|an\s+)?family\s+of\s+(.+)$/i.exec(s);
    if (m) {
      return { pred: "family_of", args: [normIdent(m[1], false), normIdent(m[2], false)] };
    }
    m = /^(.+?)\s+is\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z][a-zA-Z0-9\s]{1,28}?)\s+of\s+(.+)$/i.exec(s);
    if (m) {
      return { pred: normIdent(m[2], false) + "_of", args: [normIdent(m[1], false), normIdent(m[3], false)] };
    }
    m = /^(.+?)\s+is\s+(?:a\s+|an\s+)?(.+)$/i.exec(s);
    if (m) {
      return { pred: "is_a", args: [normIdent(m[1], false), normIdent(m[2], false)] };
    }
    return null;
  }

  function bindTerm(pattern, fact, env) {
    if (pattern.pred !== fact.pred || pattern.args.length !== fact.args.length) {
      return null;
    }
    var next = {};
    var k;
    for (k in env) {
      if (Object.prototype.hasOwnProperty.call(env, k)) {
        next[k] = env[k];
      }
    }
    for (var i = 0; i < pattern.args.length; i++) {
      var pa = pattern.args[i];
      var fa = fact.args[i];
      if (isVar(pa)) {
        if (next[pa] !== undefined && next[pa] !== fa) { return null; }
        next[pa] = fa;
      } else if (pa !== fa) {
        return null;
      }
    }
    return next;
  }

  function substitute(term, env) {
    var args = [];
    for (var i = 0; i < term.args.length; i++) {
      var a = term.args[i];
      args.push(isVar(a) && env[a] !== undefined ? env[a] : a);
    }
    return { pred: term.pred, args: args };
  }

  function SymbolicBrain(storage) {
    this.storage = storage || (typeof localStorage !== "undefined" ? localStorage : null);
    this.userFacts = [];
    this.userRules = [];
    this.nextFactId = 100;
    this.nextRuleId = 100;
    this._load();
  }

  SymbolicBrain.prototype._load = function () {
    if (!this.storage) { return; }
    try {
      var raw = this.storage.getItem(STORAGE_KEY);
      if (!raw) { return; }
      var parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.facts)) { this.userFacts = parsed.facts; }
      if (parsed && Array.isArray(parsed.rules)) { this.userRules = parsed.rules; }
      if (parsed && typeof parsed.nextFactId === "number") { this.nextFactId = parsed.nextFactId; }
      if (parsed && typeof parsed.nextRuleId === "number") { this.nextRuleId = parsed.nextRuleId; }
    } catch (e) {}
  };

  SymbolicBrain.prototype._save = function () {
    if (!this.storage) { return; }
    try {
      this.storage.setItem(STORAGE_KEY, JSON.stringify({
        facts: this.userFacts,
        rules: this.userRules,
        nextFactId: this.nextFactId,
        nextRuleId: this.nextRuleId
      }));
    } catch (e) {}
  };

  SymbolicBrain.prototype.allFacts = function () {
    return BASE_FACTS.concat(this.userFacts);
  };

  SymbolicBrain.prototype.allRules = function () {
    return BASE_RULES.concat(this.userRules);
  };

  SymbolicBrain.prototype.teach = function (statement) {
    var s = String(statement || "").trim();
    if (!s) {
      return { ok: false, message: "Provide a fact or rule after /teach." };
    }
    if (s.indexOf(":-") !== -1) {
      var idx = s.indexOf(":-");
      var headRaw = s.slice(0, idx).trim();
      var bodyRaw = s.slice(idx + 2).trim().replace(/\.$/, "");
      var head = parseTerm(headRaw, true);
      if (!head) {
        return { ok: false, message: "Invalid rule head. Example: kin_of(ike, X) :- family_of(X, owner)" };
      }
      var bodyParts = bodyRaw.split(/\)\s*,/);
      var body = [];
      for (var i = 0; i < bodyParts.length; i++) {
        var bp = bodyParts[i].trim();
        if (bp.charAt(bp.length - 1) !== ")") { bp += ")"; }
        var bt = parseTerm(bp, true);
        if (!bt) { return { ok: false, message: "Invalid rule body term: " + bp }; }
        body.push(bt);
      }
      var rule = {
        id: this.nextRuleId++,
        head: head,
        body: body,
        raw: formatTerm(head) + " :- " + body.map(formatTerm).join(", "),
        source: "owner"
      };
      this.userRules.push(rule);
      this._save();
      return { ok: true, kind: "rule", entry: rule, message: "Learned rule #" + rule.id + ": " + rule.raw };
    }

    var term = parseTerm(s, false) || parseEnglishFact(s);
    if (!term) {
      return { ok: false, message: "Could not parse fact. Try: /teach ally_of(tomey, enoch) or /teach John is family of owner" };
    }
    var key = formatTerm(term);
    var all = this.allFacts();
    for (var j = 0; j < all.length; j++) {
      if (formatTerm(all[j]) === key) {
        return { ok: true, kind: "fact", entry: all[j], message: "Already known: " + key };
      }
    }
    var fact = { id: this.nextFactId++, pred: term.pred, args: term.args, source: "owner" };
    this.userFacts.push(fact);
    this._save();
    return { ok: true, kind: "fact", entry: fact, message: "Learned fact #" + fact.id + ": " + key };
  };

  SymbolicBrain.prototype.forget = function (idNum) {
    var id = parseInt(idNum, 10);
    if (isNaN(id) || id < 100) {
      return { ok: false, message: "Foundational axioms and kinship rules cannot be deleted." };
    }
    var beforeF = this.userFacts.length;
    this.userFacts = this.userFacts.filter(function (f) { return f.id !== id; });
    var beforeR = this.userRules.length;
    this.userRules = this.userRules.filter(function (r) { return r.id !== id; });
    if (this.userFacts.length !== beforeF || this.userRules.length !== beforeR) {
      this._save();
      return { ok: true, message: "Removed entry #" + id + "." };
    }
    return { ok: false, message: "No owner entry found with ID #" + id + "." };
  };

  SymbolicBrain.prototype.deriveAll = function (maxFacts) {
    var cap = maxFacts || 400;
    var map = {};
    var list = [];
    var facts = this.allFacts();
    var rules = this.allRules();

    function addFact(t, derived, via) {
      var k = formatTerm(t);
      if (map[k]) { return false; }
      var rec = { pred: t.pred, args: t.args, text: k, derived: derived, via: via };
      map[k] = rec;
      list.push(rec);
      return true;
    }

    for (var i = 0; i < facts.length; i++) {
      addFact(facts[i], false, "fact:" + facts[i].source);
    }

    var changed = true;
    var rounds = 0;
    while (changed && rounds < 12 && list.length < cap) {
      changed = false;
      rounds++;
      for (var r = 0; r < rules.length; r++) {
        var rule = rules[r];
        var envs = [{}];
        for (var b = 0; b < rule.body.length; b++) {
          var pat = rule.body[b];
          var nextEnvs = [];
          for (var e = 0; e < envs.length; e++) {
            for (var f = 0; f < list.length; f++) {
              var upd = bindTerm(pat, list[f], envs[e]);
              if (upd) { nextEnvs.push(upd); }
            }
          }
          envs = nextEnvs;
          if (!envs.length) { break; }
        }
        for (var k = 0; k < envs.length; k++) {
          var derived = substitute(rule.head, envs[k]);
          if (addFact(derived, true, "rule: " + rule.raw)) { changed = true; }
          if (list.length >= cap) { break; }
        }
      }
    }
    return list;
  };

  SymbolicBrain.prototype.prove = function (goalRaw) {
    var clean = String(goalRaw || "").trim().replace(/^\?\-\s*/, "").replace(/[.?]+$/, "");
    // Check if this is a full propositional/syllogism argument with "therefore"
    if (/\btherefore\b/i.test(clean)) {
      var propRes = solvePropositionalArgument(clean);
      if (propRes) {
        return propRes;
      }
    }
    var goal = parseTerm(clean, true) || parseEnglishFact(clean);
    if (!goal) {
      return {
        supported: false,
        goal: clean,
        matches: [],
        text: "Could not parse goal. Try: /prove kin_of(ike, tomey_family) or /prove A -> B; A; therefore B"
      };
    }
    var derived = this.deriveAll(500);
    var matches = [];
    for (var i = 0; i < derived.length; i++) {
      if (bindTerm(goal, derived[i], {})) { matches.push(derived[i]); }
    }
    if (matches.length > 0) {
      var lines = ["Supported by premises (" + matches.length + " proof match" + (matches.length > 1 ? "es" : "") + "):"];
      for (var m = 0; m < Math.min(matches.length, 8); m++) {
        lines.push("- " + matches[m].text + " [" + matches[m].via + "]");
      }
      return { supported: true, goal: formatTerm(goal), matches: matches, text: lines.join("\n") };
    }
    return {
      supported: false,
      goal: formatTerm(goal),
      matches: [],
      text: "Unresolved inference: no derivation for " + formatTerm(goal) + " under current facts and rules."
    };
  };

  SymbolicBrain.prototype.searchRelevant = function (question, maxHits) {
    var tokens = String(question || "").toLowerCase().match(/[a-z0-9]{3,}/g) || [];
    if (!tokens.length) { return []; }
    var derived = this.deriveAll(400);
    var scored = [];
    for (var i = 0; i < derived.length; i++) {
      var item = derived[i];
      var hay = (item.pred + " " + item.args.join(" ")).replace(/_/g, " ").toLowerCase();
      var score = 0;
      for (var t = 0; t < tokens.length; t++) {
        if (hay.indexOf(tokens[t]) !== -1) { score += 1; }
      }
      if (score > 0) { scored.push({ score: score, item: item }); }
    }
    scored.sort(function (a, b) { return b.score - a.score; });
    var out = [];
    var limit = maxHits || 5;
    for (var j = 0; j < Math.min(scored.length, limit); j++) {
      out.push(scored[j].item);
    }
    return out;
  };

  /* -----------------------------------------------------------------------
   * Exact On-Device Propositional & Syllogism Truth-Table Prover
   * Handles:
   *   "C -> M; M -> P; not P; therefore not C"
   *   "If A then B; A; therefore B"
   *   "A only if B; B; therefore A" (flags affirming the consequent!)
   *   "All men are mortal; Socrates is a man; therefore Socrates is mortal"
   * ----------------------------------------------------------------------- */
  function normalizeAtom(s) {
    return String(s || "")
      .trim()
      .replace(/^(?:it is the case that|that)\s+/i, "")
      .replace(/[.?!]+$/, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "");
  }

  function parseProposition(raw) {
    var s = String(raw || "").trim().replace(/[.?!]+$/, "");
    if (!s) { return null; }

    // If X then Y
    var m = /^if\s+(.+?)\s*,?\s*then\s+(.+)$/i.exec(s);
    if (m) {
      return { op: "imp", a: parseProposition(m[1]), b: parseProposition(m[2]) };
    }
    // X only if Y  (means X -> Y)
    m = /^(.+?)\s+only\s+if\s+(.+)$/i.exec(s);
    if (m) {
      return { op: "imp", a: parseProposition(m[1]), b: parseProposition(m[2]) };
    }
    // X -> Y or X => Y or X → Y
    m = /^(.+?)\s*(?:->|=>|→)\s*(.+)$/.exec(s);
    if (m) {
      return { op: "imp", a: parseProposition(m[1]), b: parseProposition(m[2]) };
    }
    // X iff Y or X <-> Y
    m = /^(.+?)\s*(?:<->|<=>|↔|\biff\b|\bif and only if\b)\s*(.+)$/i.exec(s);
    if (m) {
      return { op: "iff", a: parseProposition(m[1]), b: parseProposition(m[2]) };
    }
    // X and Y
    m = /^(.+?)\s+(?:and|&&|∧)\s+(.+)$/i.exec(s);
    if (m) {
      return { op: "and", a: parseProposition(m[1]), b: parseProposition(m[2]) };
    }
    // X or Y
    m = /^(.+?)\s+(?:or|\|\||∨)\s+(.+)$/i.exec(s);
    if (m) {
      return { op: "or", a: parseProposition(m[1]), b: parseProposition(m[2]) };
    }
    // Negation: not X / ~X / !X / ¬X
    m = /^(?:not\s+|~|!|¬)\s*(.+)$/i.exec(s);
    if (m) {
      return { op: "not", a: parseProposition(m[1]) };
    }
    var atom = normalizeAtom(s);
    return atom ? { op: "var", name: atom } : null;
  }

  function collectVars(node, set) {
    if (!node) { return; }
    if (node.op === "var") { set[node.name] = 1; return; }
    if (node.a) { collectVars(node.a, set); }
    if (node.b) { collectVars(node.b, set); }
  }

  function evalProp(node, env) {
    if (node.op === "var") { return !!env[node.name]; }
    if (node.op === "not") { return !evalProp(node.a, env); }
    if (node.op === "and") { return evalProp(node.a, env) && evalProp(node.b, env); }
    if (node.op === "or") { return evalProp(node.a, env) || evalProp(node.b, env); }
    if (node.op === "imp") { return !evalProp(node.a, env) || evalProp(node.b, env); }
    if (node.op === "iff") { return evalProp(node.a, env) === evalProp(node.b, env); }
    return false;
  }

  var IRREGULAR_CLASS = {
    men: "man",
    women: "woman",
    people: "person",
    children: "child",
    mice: "mouse",
    geese: "goose",
    human_beings: "human",
    mortals: "mortal",
    animals: "animal"
  };

  function normClass(raw) {
    var c = normIdent(raw, false);
    if (IRREGULAR_CLASS[c]) { return IRREGULAR_CLASS[c]; }
    if (c.length > 4 && /ies$/.test(c)) { return c.slice(0, -3) + "y"; }
    if (c.length > 4 && /(ches|shes|xes|zes|ses)$/.test(c)) { return c.slice(0, -2); }
    if (c.length > 3 && /s$/.test(c) && !/ss$/.test(c)) { return c.slice(0, -1); }
    return c;
  }

  function solveSyllogism(premises, conclusion) {
    // Classic Barbara: "All A are B" + "X is (a) A" -> "X is B" AND "All A are B" + "All B are C" -> "All A are C"
    var rules = [];
    var facts = [];
    for (var i = 0; i < premises.length; i++) {
      var p = premises[i].trim().replace(/[.?!]+$/, "");
      var mAll = /^all\s+([a-zA-Z0-9\s]+?)\s+are\s+([a-zA-Z0-9\s]+)$/i.exec(p);
      if (mAll) {
        rules.push({ sub: normClass(mAll[1]), sup: normClass(mAll[2]) });
        continue;
      }
      var mIs = /^([a-zA-Z0-9\s]+?)\s+is\s+(?:a\s+|an\s+)?([a-zA-Z0-9\s]+)$/i.exec(p);
      if (mIs) {
        facts.push({ subj: normIdent(mIs[1], false), cls: normClass(mIs[2]) });
      }
    }
    if (!rules.length) { return null; }

    var cleanConc = conclusion.trim().replace(/[.?!]+$/, "");
    var mConcAll = /^all\s+([a-zA-Z0-9\s]+?)\s+are\s+([a-zA-Z0-9\s]+)$/i.exec(cleanConc);
    if (mConcAll) {
      var startCls = normClass(mConcAll[1]);
      var endCls = normClass(mConcAll[2]);
      var reach = {};
      reach[startCls] = true;
      var ch = true;
      while (ch) {
        ch = false;
        for (var r0 = 0; r0 < rules.length; r0++) {
          if (reach[rules[r0].sub] && !reach[rules[r0].sup]) {
            reach[rules[r0].sup] = true;
            ch = true;
          }
        }
      }
      if (reach[endCls]) {
        return {
          supported: true,
          goal: conclusion,
          matches: [],
          text: "Supported by premises: The conclusion \"" + conclusion + "\" follows deductively by categorical syllogism."
        };
      }
      return {
        supported: false,
        goal: conclusion,
        matches: [],
        text: "Does not follow: \"" + conclusion + "\" is not entailed by the supplied premises."
      };
    }

    var mConc = /^([a-zA-Z0-9\s]+?)\s+is\s+(?:a\s+|an\s+)?([a-zA-Z0-9\s]+)$/i.exec(cleanConc);
    if (!facts.length || !mConc) { return null; }
    var targetSubj = normIdent(mConc[1], false);
    var targetCls = normClass(mConc[2]);
    // Forward-chain class memberships for targetSubj
    var known = {};
    for (var f = 0; f < facts.length; f++) {
      if (facts[f].subj === targetSubj) { known[facts[f].cls] = true; }
    }
    var changed = true;
    while (changed) {
      changed = false;
      for (var r = 0; r < rules.length; r++) {
        if (known[rules[r].sub] && !known[rules[r].sup]) {
          known[rules[r].sup] = true;
          changed = true;
        }
      }
    }
    if (known[targetCls]) {
      return {
        supported: true,
        goal: conclusion,
        matches: [],
        text: "Supported by premises: The conclusion \"" + conclusion + "\" follows deductively by categorical syllogism."
      };
    }
    return {
      supported: false,
      goal: conclusion,
      matches: [],
      text: "Does not follow: \"" + conclusion + "\" is not entailed by the supplied premises."
    };
  }

  function solvePropositionalArgument(text) {
    var parts = String(text || "").split(/\btherefore\b/i);
    if (parts.length !== 2) { return null; }
    var premStr = parts[0].replace(/^premises?\s*:\s*/i, "").trim();
    var concStr = parts[1].replace(/^[:,.\s]+/, "").replace(/[.?!]+$/, "").trim();
    if (!premStr || !concStr) { return null; }

    var rawPrems = premStr.split(/[;.]\s*/).filter(function (s) { return s.trim().length > 0; });
    if (!rawPrems.length) { return null; }

    var syl = solveSyllogism(rawPrems, concStr);
    if (syl) { return syl; }

    var premNodes = [];
    var varSet = {};
    for (var i = 0; i < rawPrems.length; i++) {
      var pn = parseProposition(rawPrems[i]);
      if (!pn) { return null; }
      premNodes.push(pn);
      collectVars(pn, varSet);
    }
    var concNode = parseProposition(concStr);
    if (!concNode) { return null; }
    collectVars(concNode, varSet);

    var vars = Object.keys(varSet);
    if (vars.length === 0 || vars.length > 10) { return null; }

    var total = 1 << vars.length;
    var consistentModels = 0;
    var concTrueInAll = true;
    var concFalseInAll = true;
    var counterexample = null;

    for (var mask = 0; mask < total; mask++) {
      var env = {};
      for (var v = 0; v < vars.length; v++) {
        env[vars[v]] = !!(mask & (1 << v));
      }
      var allHold = true;
      for (var p = 0; p < premNodes.length; p++) {
        if (!evalProp(premNodes[p], env)) { allHold = false; break; }
      }
      if (!allHold) { continue; }
      consistentModels += 1;
      var cVal = evalProp(concNode, env);
      if (!cVal) {
        concTrueInAll = false;
        if (!counterexample) { counterexample = env; }
      } else {
        concFalseInAll = false;
      }
    }

    if (consistentModels === 0) {
      return {
        supported: false,
        goal: concStr,
        matches: [],
        text: "Inconsistent premises: No truth assignment satisfies all premises simultaneously."
      };
    }
    if (concTrueInAll) {
      return {
        supported: true,
        goal: concStr,
        matches: [],
        text: "Supported by premises: The conclusion (" + concStr + ") follows validly across all " + consistentModels + " satisfying truth assignments."
      };
    }
    if (concFalseInAll) {
      return {
        supported: false,
        goal: concStr,
        matches: [],
        text: "Opposed by premises: The conclusion (" + concStr + ") is false in every satisfying truth assignment."
      };
    }
    var ceList = [];
    for (var k = 0; k < vars.length; k++) {
      ceList.push(vars[k] + "=" + (counterexample[vars[k]] ? "T" : "F"));
    }
    return {
      supported: false,
      goal: concStr,
      matches: [],
      text: "Underdetermined (does not follow): The premises can hold while (" + concStr + ") is false. Counterexample: " + ceList.join(", ") + "."
    };
  }

  /* Safe recursive-descent arithmetic evaluator (zero eval / Function) */
  function evalMath(expr) {
    var clean = String(expr || "").replace(/\s+/g, "").replace(/\*\*/g, "^");
    if (!clean || !/^[0-9+\-*/().^]+$/.test(clean) || !/[0-9]/.test(clean)) { return null; }
    if (!/[+\-*/^]/.test(clean)) { return null; }
    var pos = 0;
    function peek() { return clean.charAt(pos); }
    function parseExpr() {
      var val = parseTermOp();
      while (peek() === "+" || peek() === "-") {
        var op = clean.charAt(pos++);
        var rhs = parseTermOp();
        val = op === "+" ? val + rhs : val - rhs;
      }
      return val;
    }
    function parseTermOp() {
      var val = parsePow();
      while (peek() === "*" || peek() === "/") {
        var op = clean.charAt(pos++);
        var rhs = parsePow();
        if (op === "/") {
          if (rhs === 0) { throw new Error("Division by zero"); }
          val = val / rhs;
        } else {
          val = val * rhs;
        }
      }
      return val;
    }
    function parsePow() {
      var base = parseUnary();
      if (peek() === "^") {
        pos++;
        var exp = parsePow();
        if (Math.abs(exp) > 100) { throw new Error("Exponent too large"); }
        return Math.pow(base, exp);
      }
      return base;
    }
    function parseUnary() {
      if (peek() === "+") { pos++; return parseUnary(); }
      if (peek() === "-") { pos++; return -parseUnary(); }
      return parsePrimary();
    }
    function parsePrimary() {
      if (peek() === "(") {
        pos++;
        var inner = parseExpr();
        if (peek() !== ")") { throw new Error("Mismatched parenthesis"); }
        pos++;
        return inner;
      }
      var start = pos;
      while ((peek() >= "0" && peek() <= "9") || peek() === ".") { pos++; }
      if (pos === start) { throw new Error("Unexpected token"); }
      return parseFloat(clean.slice(start, pos));
    }
    try {
      var res = parseExpr();
      if (pos !== clean.length || !isFinite(res)) { return null; }
      return Math.round(res * 1e9) / 1e9;
    } catch (e) {
      return null;
    }
  }

  var api = {
    OWNER_THREE_AXIOMS: OWNER_THREE_AXIOMS,
    KINSHIP_STATEMENT: KINSHIP_STATEMENT,
    SymbolicBrain: SymbolicBrain,
    solvePropositionalArgument: solvePropositionalArgument,
    evalMath: evalMath,
    formatTerm: formatTerm,
    parseTerm: parseTerm
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.IKESymbolic = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
