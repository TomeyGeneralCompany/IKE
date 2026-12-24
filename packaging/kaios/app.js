/* IKE Pocket — KaiOS 2.5 & 3.0 D-Pad Controller */
(function () {
  "use strict";

  var SETTINGS_KEY = "ike_pocket_settings_v1";
  var CATEGORIES = ["All", "Theology", "Philosophy", "Economics", "Mathematics", "Physics"];

  var symbolic = new window.IKESymbolic.SymbolicBrain();
  var vault = new window.IKEVault.PocketVault(window.IKE_POCKET_CANON);
  var brain = new window.IKEBrain.PocketBrain(symbolic, vault);

  var state = {
    view: "chat",
    menuOpen: false,
    menuIdx: 0,
    catIdx: 0,
    vaultSel: 0,
    vaultItems: [],
    mode: "offline", // "offline" | "lan"
    lanUrl: ""
  };

  function $(id) { return document.getElementById(id); }

  function loadSettings() {
    try {
      var raw = localStorage.getItem(SETTINGS_KEY);
      if (raw) {
        var s = JSON.parse(raw);
        if (s && s.mode) { state.mode = s.mode; }
        if (s && s.lanUrl) { state.lanUrl = s.lanUrl; }
      }
    } catch (e) {}
  }

  function saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify({
        mode: state.mode,
        lanUrl: state.lanUrl
      }));
    } catch (e) {}
  }

  function updateHeaderAndSoftkeys() {
    $("mode-badge").textContent = state.mode === "lan" ? "HOME LAN" : "OFFLINE";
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
      $("sk-center").textContent = "SAVE";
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
    } else if (viewName === "settings") {
      $("lan-url").value = state.lanUrl;
      $("mode-val").textContent = state.mode === "lan" ? "Home LAN (auto-fallback Offline)" : "On-Device Offline";
      $("lan-url").focus();
    }
    updateHeaderAndSoftkeys();
  }

  function submitPrompt() {
    var inp = $("prompt-input");
    var q = inp.value.trim();
    if (!q) { return; }
    inp.value = "";
    appendChat("user", "YOU", q);

    // Local commands & foundations always execute instantaneously on-device
    if (q.charAt(0) === "/" || state.mode !== "lan" || !state.lanUrl) {
      var res = brain.answerLocal(q);
      appendChat("ike", "IKE • " + res.source.toUpperCase(), res.text);
      return;
    }

    appendChat("ike", "IKE • HOME LAN", "Contacting Home Brain...");
    var log = $("chat-log");
    var placeholder = log.lastChild;
    window.IKEBrain.queryHomeBridge(
      state.lanUrl,
      q,
      function (reply) {
        if (placeholder && placeholder.lastChild) {
          placeholder.lastChild.textContent = reply;
        }
        log.scrollTop = log.scrollHeight;
      },
      function (err) {
        var fallback = brain.answerLocal(q);
        if (placeholder && placeholder.firstChild && placeholder.lastChild) {
          placeholder.firstChild.textContent = "IKE • OFFLINE FALLBACK";
          placeholder.lastChild.textContent = fallback.text + "\n\n(" + err + ")";
        }
        log.scrollTop = log.scrollHeight;
      }
    );
  }

  function renderVault() {
    var cat = CATEGORIES[state.catIdx];
    var q = $("vault-input").value.trim();
    var st = vault.stats();
    var countLabel = cat === "All" ? st.totalWorks : (st.byCategory[cat] ? st.byCategory[cat].total : 0);
    $("vault-cat-label").textContent = cat + " (" + countLabel + ")";

    var items;
    if (q) {
      items = vault.search(q, cat, 20).map(function (h) { return h.work; });
    } else {
      items = vault.listByCategory(cat, 25);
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
      var w = items[i];
      var card = document.createElement("div");
      card.className = "card-item" + (i === state.vaultSel ? " selected" : "");
      var t = document.createElement("div");
      t.className = "card-title";
      t.textContent = w.t;
      var sub = document.createElement("div");
      sub.className = "card-sub";
      sub.textContent = w.id + " • " + w.c + " • " + w.a;
      card.appendChild(t);
      card.appendChild(sub);
      if (i === state.vaultSel && w.x) {
        var b = document.createElement("div");
        b.className = "card-body";
        b.textContent = q ? vault.bestSentences(w.x, q, 2) : w.x.slice(0, 240) + "...";
        card.appendChild(b);
      }
      list.appendChild(card);
    }
    var selEl = list.querySelector(".selected");
    if (selEl && selEl.scrollIntoView) {
      selEl.scrollIntoView(false);
    }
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
    updateHeaderAndSoftkeys();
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
      var ax = brain.answerLocal("/axioms");
      appendChat("ike", "IKE • FOUNDATIONS", ax.text);
    } else if (action === "clear") {
      $("chat-log").innerHTML = "";
      setView("chat");
      appendChat("ike", "IKE POCKET", "Conversation cleared. Axioms, Kinship, and Knowledge Graph remain intact.");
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
    } else if (state.view === "settings") {
      if (key === "ArrowDown" || key === "ArrowUp") {
        e.preventDefault();
        var fields = [$("lan-url"), $("mode-toggle-row"), $("save-settings-btn")];
        var cur = fields.indexOf(document.activeElement);
        var next = key === "ArrowDown" ? (cur + 1) % fields.length : (cur - 1 + fields.length) % fields.length;
        fields[next].focus();
      } else if (key === "Enter") {
        e.preventDefault();
        if (document.activeElement === $("mode-toggle-row")) {
          state.mode = state.mode === "offline" ? "lan" : "offline";
          $("mode-val").textContent = state.mode === "lan" ? "Home LAN (auto-fallback Offline)" : "On-Device Offline";
        } else {
          state.lanUrl = $("lan-url").value.trim();
          saveSettings();
          setView("chat");
          appendChat("ike", "IKE POCKET", "Saved brain mode: " + (state.mode === "lan" ? "Home LAN (" + (state.lanUrl || "no URL set") + ")" : "100% On-Device Offline"));
        }
      }
    }
  }

  function init() {
    loadSettings();
    document.addEventListener("keydown", handleKey);
    $("mode-toggle-row").addEventListener("click", function () {
      state.mode = state.mode === "offline" ? "lan" : "offline";
      $("mode-val").textContent = state.mode === "lan" ? "Home LAN (auto-fallback Offline)" : "On-Device Offline";
    });
    $("save-settings-btn").addEventListener("click", function () {
      state.lanUrl = $("lan-url").value.trim();
      saveSettings();
      setView("chat");
    });

    var st = vault.stats();
    appendChat(
      "ike",
      "IKE POCKET • READY",
      "Sovereign Flip-Phone Engine active (100% Offline).\n" +
      "• Axioms & Tomey kinship locked\n" +
      "• Datalog formal prover ready\n" +
      "• " + st.excerptWorks + " offline Canon Vault excerpts (" + st.totalWorks + " cataloged)\n" +
      "Type a question, /help, or press Menu."
    );
    setView("chat");
  }

  window.addEventListener("DOMContentLoaded", init);
})();
