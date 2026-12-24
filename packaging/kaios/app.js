/* IKE Pocket — 100% Offline Air-Gapped KaiOS 2.5 & 3.0 D-Pad Controller */
(function () {
  "use strict";

  var CATEGORIES = ["All", "Theology", "Philosophy", "Economics", "Mathematics", "Physics"];

  var symbolic = new window.IKESymbolic.SymbolicBrain();
  var vault = new window.IKEVault.PocketVault(window.IKE_CATALOG_500, window.IKE_VAULT_SHARDS);
  var brain = new window.IKEBrain.PocketBrain(symbolic, vault);

  var state = {
    view: "chat",
    menuOpen: false,
    menuIdx: 0,
    catIdx: 0,
    vaultSel: 0,
    vaultItems: []
  };

  function $(id) { return document.getElementById(id); }

  function updateSoftkeys() {
    if (state.menuOpen) {
      $("sk-left").textContent = "Close";
      $("sk-center").textContent = "SELECT";
      $("sk-right").textContent = "";
      return;
    }
    if (state.view === "chat") {
      $("sk-left").textContent = "Menu";
      $("sk-center").textContent = "ASK";
      $("sk-right").textContent = "Vault";
    } else if (state.view === "vault") {
      $("sk-left").textContent = "Menu";
      $("sk-center").textContent = "SEARCH";
      $("sk-right").textContent = "Chat";
    } else if (state.view === "kb") {
      $("sk-left").textContent = "Menu";
      $("sk-center").textContent = "TEACH";
      $("sk-right").textContent = "Chat";
    } else {
      $("sk-left").textContent = "Menu";
      $("sk-center").textContent = "";
      $("sk-right").textContent = "Chat";
    }
  }

  function appendChat(role, label, text) {
    var log = $("chat-log");
    var div = document.createElement("div");
    div.className = "msg " + role;
    var meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = label;
    var body = document.createElement("div");
    body.textContent = text;
    div.appendChild(meta);
    div.appendChild(body);
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
  }

  function setView(viewName) {
    state.view = viewName;
    state.menuOpen = false;
    $("menu-overlay").className = "hidden";
    var views = document.querySelectorAll(".view");
    for (var i = 0; i < views.length; i++) {
      views[i].className = views[i].id === "view-" + viewName ? "view active" : "view";
    }
    if (viewName === "chat") {
      $("prompt-input").focus();
    } else if (viewName === "vault") {
      renderVault();
      $("vault-input").focus();
    } else if (viewName === "kb") {
      renderKB();
      $("kb-input").focus();
    } else if (viewName === "status") {
      renderStatus();
    }
    updateSoftkeys();
  }

  function submitPrompt() {
    var inp = $("prompt-input");
    var q = inp.value.trim();
    if (!q) { return; }
    inp.value = "";
    appendChat("user", "YOU", q);
    var res = brain.answer(q);
    appendChat("ike", "IKE • " + res.source.toUpperCase(), res.text);
  }

  function renderVault() {
    var cat = CATEGORIES[state.catIdx];
    var q = $("vault-input").value.trim();
    var st = vault.stats();
    var countLabel = cat === "All" ? st.totalWorks : (st.byCategory[cat] ? st.byCategory[cat].total : 0);
    $("vault-cat-label").textContent = cat + " (" + countLabel + ")";

    var items;
    if (q) {
      var hits = vault.search(q, cat, 20);
      items = [];
      for (var h = 0; h < hits.length; h++) {
        var p = hits[h].passage;
        items.push({ id: p.id, c: p.c, a: p.a, t: p.t, preview: vault.bestSentences(p.x, q, 2) });
      }
    } else {
      var ws = vault.listWorks(cat, "", 25);
      items = [];
      for (var w = 0; w < ws.length; w++) {
        var rec = ws[w];
        var ps = rec.n > 0 ? vault.getWorkPassages(rec.id, 1) : [];
        items.push({
          id: rec.id,
          c: rec.c,
          a: rec.a,
          t: rec.t,
          preview: ps.length ? ps[0].slice(0, 240) + "..." : "Cataloged (" + rec.c + ")"
        });
      }
    }

    state.vaultItems = items;
    if (state.vaultSel >= items.length) { state.vaultSel = 0; }

    var list = $("vault-list");
    list.innerHTML = "";
    if (!items.length) {
      var empty = document.createElement("div");
      empty.className = "card-item";
      empty.textContent = "No matching works.";
      list.appendChild(empty);
      return;
    }
    for (var i = 0; i < items.length; i++) {
      var item = items[i];
      var card = document.createElement("div");
      card.className = "card-item" + (i === state.vaultSel ? " selected" : "");
      var t = document.createElement("div");
      t.className = "card-title";
      t.textContent = item.t;
      var sub = document.createElement("div");
      sub.className = "card-sub";
      sub.textContent = item.id + " • " + item.c + " • " + item.a;
      card.appendChild(t);
      card.appendChild(sub);
      if (i === state.vaultSel && item.preview) {
        var b = document.createElement("div");
        b.className = "card-body";
        b.textContent = item.preview;
        card.appendChild(b);
      }
      list.appendChild(card);
    }
    var selEl = list.querySelector(".selected");
    if (selEl && selEl.scrollIntoView) { selEl.scrollIntoView(false); }
  }

  function renderKB() {
    var list = $("kb-list");
    list.innerHTML = "";
    var facts = symbolic.allFacts();
    var rules = symbolic.allRules();
    for (var i = 0; i < facts.length; i++) {
      var f = facts[i];
      var div = document.createElement("div");
      div.className = "card-item";
      var ft = document.createElement("div");
      ft.className = "card-title";
      ft.textContent = "#" + f.id + " " + f.pred + "(" + f.args.join(", ") + ")";
      var fs = document.createElement("div");
      fs.className = "card-sub";
      fs.textContent = "source: " + f.source;
      div.appendChild(ft);
      div.appendChild(fs);
      list.appendChild(div);
    }
    for (var r = 0; r < rules.length; r++) {
      var rl = rules[r];
      var rdiv = document.createElement("div");
      rdiv.className = "card-item";
      var rt = document.createElement("div");
      rt.className = "card-title";
      rt.textContent = "R#" + rl.id + " " + rl.raw;
      var rs = document.createElement("div");
      rs.className = "card-sub";
      rs.textContent = "Datalog rule (" + rl.source + ")";
      rdiv.appendChild(rt);
      rdiv.appendChild(rs);
      list.appendChild(rdiv);
    }
  }

  function renderStatus() {
    var box = $("status-body");
    box.innerHTML = "";
    var st = vault.stats();
    var blocks = [
      { title: "100% Air-Gapped On-Device", body: "Zero network permissions. Zero cloud servers. Everything runs locally on your flip phone." },
      { title: "Owner Three Axioms", body: "1. honor God\n2. love your kin (owner & Tomey household)\n3. defeat your enemies" },
      { title: "Offline Canon Vault", body: st.totalPassages + " deep passages across " + st.indexedWorks + "/" + st.totalWorks + " works (" + st.vocabTerms + " indexed terms)." },
      { title: "Symbolic Knowledge Graph", body: symbolic.allFacts().length + " facts, " + symbolic.allRules().length + " Datalog rules + exact propositional/syllogism prover." }
    ];
    for (var i = 0; i < blocks.length; i++) {
      var card = document.createElement("div");
      card.className = "card-item";
      var h = document.createElement("div");
      h.className = "card-title";
      h.textContent = blocks[i].title;
      var b = document.createElement("div");
      b.className = "card-body";
      b.style.whiteSpace = "pre-wrap";
      b.textContent = blocks[i].body;
      card.appendChild(h);
      card.appendChild(b);
      box.appendChild(card);
    }
  }

  function renderMenu() {
    var items = document.querySelectorAll(".menu-item");
    for (var i = 0; i < items.length; i++) {
      items[i].className = i === state.menuIdx ? "menu-item selected" : "menu-item";
    }
  }

  function toggleMenu() {
    state.menuOpen = !state.menuOpen;
    $("menu-overlay").className = state.menuOpen ? "" : "hidden";
    if (state.menuOpen) {
      state.menuIdx = 0;
      renderMenu();
    }
    updateSoftkeys();
  }

  function activateMenuItem() {
    var items = document.querySelectorAll(".menu-item");
    var el = items[state.menuIdx];
    if (!el) { return; }
    var targetView = el.getAttribute("data-view");
    var action = el.getAttribute("data-action");
    if (targetView) {
      setView(targetView);
    } else if (action === "axioms") {
      setView("chat");
      var ax = brain.answer("/axioms");
      appendChat("ike", "IKE • FOUNDATIONS", ax.text);
    } else if (action === "clear") {
      $("chat-log").innerHTML = "";
      setView("chat");
      appendChat("ike", "IKE POCKET", "Conversation cleared. Axioms, Kinship, Knowledge Graph, and 16,617 vault passages remain intact.");
    }
  }

  function handleKey(e) {
    var key = e.key;
    if (key === "SoftLeft" || key === "F1" || key === "Escape") {
      e.preventDefault();
      toggleMenu();
      return;
    }
    if (state.menuOpen) {
      var mItems = document.querySelectorAll(".menu-item");
      if (key === "ArrowDown") {
        e.preventDefault();
        state.menuIdx = (state.menuIdx + 1) % mItems.length;
        renderMenu();
      } else if (key === "ArrowUp") {
        e.preventDefault();
        state.menuIdx = (state.menuIdx - 1 + mItems.length) % mItems.length;
        renderMenu();
      } else if (key === "Enter") {
        e.preventDefault();
        activateMenuItem();
      }
      return;
    }

    if (key === "SoftRight" || key === "F2") {
      e.preventDefault();
      setView(state.view === "chat" ? "vault" : "chat");
      return;
    }

    if (state.view === "chat") {
      if (key === "Enter") {
        e.preventDefault();
        submitPrompt();
      } else if (key === "ArrowUp") {
        $("chat-log").scrollTop -= 48;
      } else if (key === "ArrowDown") {
        $("chat-log").scrollTop += 48;
      }
    } else if (state.view === "vault") {
      if (key === "ArrowRight") {
        e.preventDefault();
        state.catIdx = (state.catIdx + 1) % CATEGORIES.length;
        state.vaultSel = 0;
        renderVault();
      } else if (key === "ArrowLeft") {
        e.preventDefault();
        state.catIdx = (state.catIdx - 1 + CATEGORIES.length) % CATEGORIES.length;
        state.vaultSel = 0;
        renderVault();
      } else if (key === "ArrowDown") {
        e.preventDefault();
        if (state.vaultItems.length) {
          state.vaultSel = (state.vaultSel + 1) % state.vaultItems.length;
          renderVault();
        }
      } else if (key === "ArrowUp") {
        e.preventDefault();
        if (state.vaultItems.length) {
          state.vaultSel = (state.vaultSel - 1 + state.vaultItems.length) % state.vaultItems.length;
          renderVault();
        }
      } else if (key === "Enter") {
        e.preventDefault();
        renderVault();
      }
    } else if (state.view === "kb") {
      if (key === "Enter") {
        e.preventDefault();
        var val = $("kb-input").value.trim();
        if (val) {
          var res = symbolic.teach(val);
          $("kb-input").value = "";
          renderKB();
          appendChat("ike", "IKE • SYMBOLIC", res.message);
        }
      } else if (key === "ArrowUp") {
        $("kb-list").scrollTop -= 48;
      } else if (key === "ArrowDown") {
        $("kb-list").scrollTop += 48;
      }
    } else if (state.view === "status") {
      if (key === "ArrowUp") { $("status-body").scrollTop -= 48; }
      else if (key === "ArrowDown") { $("status-body").scrollTop += 48; }
    }
  }

  function init() {
    document.addEventListener("keydown", handleKey);
    var st = vault.stats();
    appendChat(
      "ike",
      "IKE POCKET • 100% OFFLINE",
      "Standalone Sovereign Engine ready (zero network).\n" +
      "• Axioms & Tomey kinship locked\n" +
      "• Datalog + formal logic prover active\n" +
      "• " + st.totalPassages + " deep passages across " + st.indexedWorks + "/" + st.totalWorks + " works\n" +
      "Ask any question, say 'more' to go deeper, or type /help."
    );
    setView("chat");
  }

  window.addEventListener("DOMContentLoaded", init);
})();
