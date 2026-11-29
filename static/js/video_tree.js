/* Tree preview on /videos?view=tree.
 * Watched ticks use the same localStorage list as the lanes view.
 * Node links work without this file; it only opens the card in place.
 */
(function () {
  const root = document.getElementById("video-tree");
  const dataEl = document.getElementById("video-tree-data");
  if (!root || !dataEl) return;

  const WATCHED_KEY = "firstbook.watched";
  let payload = { nodes: {}, motifs: {} };
  try {
    payload = JSON.parse(dataEl.textContent || "{}");
  } catch (e) {
    payload = { nodes: {}, motifs: {} };
  }
  const nodes = payload.nodes || {};
  const motifs = payload.motifs || {};

  function readWatched() {
    try {
      const raw = JSON.parse(localStorage.getItem(WATCHED_KEY) || "[]");
      return new Set(Array.isArray(raw) ? raw.map(String) : []);
    } catch (e) {
      return new Set();
    }
  }

  function paintWatched() {
    const set = readWatched();
    root.querySelectorAll(".vt-node[data-watch-id]").forEach(function (el) {
      const id = el.getAttribute("data-watch-id");
      el.classList.toggle("is-watched", !!(id && set.has(id)));
    });
    const panel = document.getElementById("vt-panel");
    if (!panel) return;
    const badge = panel.querySelector(".vt-watched");
    if (!badge) return;
    const watchId = panel.getAttribute("data-watch-id") || "";
    badge.hidden = !(watchId && set.has(watchId));
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function stepLink(id, label) {
    if (!id || !nodes[id]) return el("span", "vt-step is-disabled", label);
    const link = document.createElement("a");
    link.className = "vt-step";
    link.href = nodes[id].href;
    link.setAttribute("data-id", id);
    link.textContent = label + " · " + nodes[id].short;
    return link;
  }

  function fillPanel(id, push) {
    const node = nodes[id];
    const panel = document.getElementById("vt-panel");
    const layout = document.getElementById("vt-layout");
    if (!node || !panel) return;
    panel.hidden = false;
    panel.setAttribute("data-watch-id", node.watch_id || "");
    if (layout) layout.classList.add("has-panel");
    root.setAttribute("data-open", id);
    root.querySelectorAll(".vt-node").forEach(function (link) {
      const on = link.getAttribute("data-id") === id;
      link.classList.toggle("is-open", on);
      if (on) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    });

    panel.textContent = "";
    const top = el("div", "vt-panel-top");
    top.appendChild(el("p", "vt-kicker", node.kicker));
    const close = document.createElement("a");
    close.className = "vt-close";
    close.href = root.getAttribute("data-close") || "/videos?view=tree";
    close.textContent = "Close";
    top.appendChild(close);
    panel.appendChild(top);

    const thumb = el("div", "vt-thumb");
    thumb.innerHTML = motifs[node.motif] || motifs.salvage || "";
    panel.appendChild(thumb);

    const title = el("h3", null, node.title);
    title.id = "vt-panel-title";
    panel.appendChild(title);
    if (node.duration_label) panel.appendChild(el("p", "vt-panel-meta", node.duration_label));

    const state = el("p", "vt-panel-state");
    const badgeClass = "ep-badge" + (node.downloaded ? "" : " off");
    state.appendChild(el("span", badgeClass, node.state_label));
    const watched = el("span", "ep-badge watched vt-watched", "Watched");
    const set = readWatched();
    watched.hidden = !(node.watch_id && set.has(node.watch_id));
    state.appendChild(watched);
    panel.appendChild(state);

    if (node.summary) panel.appendChild(el("p", "vt-panel-summary", node.summary));

    const partsWrap = el("div", "vt-panel-parts");
    partsWrap.appendChild(el("h4", null, "Sourcing"));
    if (node.parts && node.parts.length) {
      const list = document.createElement("ul");
      node.parts.forEach(function (part) {
        const item = document.createElement("li");
        item.textContent = part.line;
        if (part.detail) item.title = part.detail;
        list.appendChild(item);
      });
      partsWrap.appendChild(list);
    } else if (node.sourcing_blurb) {
      partsWrap.appendChild(el("p", null, node.sourcing_blurb));
    } else {
      partsWrap.appendChild(el("p", null, "No salvage list on this episode."));
    }
    panel.appendChild(partsWrap);

    if (root.getAttribute("data-skills") === "1" && node.skill_labels && node.skill_labels.length) {
      const chips = el("p", "vt-panel-chips");
      node.skill_labels.forEach(function (label) {
        chips.appendChild(el("span", "vt-chip", label));
      });
      panel.appendChild(chips);
    }

    const steps = el("p", "vt-steps");
    steps.appendChild(stepLink(node.prev_id, "Previous"));
    steps.appendChild(stepLink(node.next_id, "Next"));
    panel.appendChild(steps);

    if (node.watch_url && !node.locked) {
      const watch = document.createElement("a");
      watch.className = "vt-watch";
      watch.href = node.watch_url;
      watch.textContent = "Watch";
      panel.appendChild(watch);
    }

    if (push && node.href) {
      history.pushState({ open: id }, "", node.href);
    }
    if (window.matchMedia("(max-width: 860px)").matches) {
      panel.scrollIntoView({ block: "start" });
    }
  }

  function hidePanel(push) {
    const panel = document.getElementById("vt-panel");
    const layout = document.getElementById("vt-layout");
    if (panel) {
      panel.hidden = true;
      panel.removeAttribute("data-watch-id");
    }
    if (layout) layout.classList.remove("has-panel");
    root.setAttribute("data-open", "");
    root.querySelectorAll(".vt-node.is-open").forEach(function (link) {
      link.classList.remove("is-open");
      link.removeAttribute("aria-current");
    });
    if (push) {
      const close = root.getAttribute("data-close") || "/videos?view=tree";
      history.pushState({}, "", close);
    }
  }

  root.addEventListener("click", function (ev) {
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey || ev.button !== 0) return;
    const opener = ev.target.closest("a.vt-node, a.vt-step");
    if (opener && root.contains(opener)) {
      const id = opener.getAttribute("data-id");
      if (!id || !nodes[id]) return;
      ev.preventDefault();
      fillPanel(id, true);
      return;
    }
    if (ev.target.closest("a.vt-close")) {
      ev.preventDefault();
      hidePanel(true);
    }
  });

  window.addEventListener("popstate", function () {
    const open = new URLSearchParams(window.location.search).get("open") || "";
    if (open && nodes[open]) fillPanel(open, false);
    else hidePanel(false);
  });

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && root.getAttribute("data-open")) hidePanel(true);
  });

  window.addEventListener("storage", function (ev) {
    if (!ev.key || ev.key === WATCHED_KEY) paintWatched();
  });

  paintWatched();
})();
