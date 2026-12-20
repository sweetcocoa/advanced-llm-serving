const MAP_CONTEXT_KEYS = ["mapView", "mapScope", "mapNode"];

// Carry the map entry point through chapter-to-chapter navigation, including search.
export function withMapContext(href) {
  const url = new URL(href, location.href);
  if (url.origin !== location.origin) return url;
  const params = new URLSearchParams(location.search);
  const map = document.querySelector("[data-knowledge-map]");
  if (map) {
    const scope = params.get("scope") || map.dataset.scope;
    url.searchParams.set("mapView", params.get("view") === "tree" ? "tree" : "mindmap");
    url.searchParams.set("mapScope", scope);
    url.searchParams.set("mapNode", params.get("node") || scope);
  } else if (document.body.dataset.pageKind === "chapter" && params.has("mapScope")) {
    for (const key of MAP_CONTEXT_KEYS) {
      if (params.has(key)) url.searchParams.set(key, params.get(key));
    }
  }
  return url;
}

function initMapReturn() {
  const params = new URLSearchParams(location.search);
  const view = params.get("mapView");
  const scope = params.get("mapScope");
  const node = params.get("mapNode");
  for (const link of document.querySelectorAll("[data-map-return]")) {
    if (!scope) continue;
    const url = new URL(link.href);
    url.searchParams.set("scope", scope);
    if (view === "tree") url.searchParams.set("view", view);
    if (node) url.searchParams.set("node", node);
    link.href = url;
  }
  for (const link of document.querySelectorAll("[data-map-focus]")) {
    if (view !== "tree") continue;
    const url = new URL(link.href);
    url.searchParams.set("view", view);
    link.href = url;
  }
  for (const link of document.querySelectorAll("[data-chapter-link]")) {
    link.href = withMapContext(link.href);
  }
}

function initChapterTabs() {
  const tablist = document.querySelector("[data-chapter-tabs]");
  if (!tablist) return;
  const tabs = [...tablist.querySelectorAll('[role="tab"]')];
  function select(tab, focus = false) {
    for (const item of tabs) {
      const active = item === tab;
      item.setAttribute("aria-selected", String(active));
      item.tabIndex = active ? 0 : -1;
      document.getElementById(item.getAttribute("aria-controls")).hidden = !active;
    }
    if (focus) tab.focus();
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", event => {
      const offsets = { ArrowLeft: -1, ArrowRight: 1 };
      let next = index;
      if (event.key in offsets) next = (index + offsets[event.key] + tabs.length) % tabs.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = tabs.length - 1;
      else return;
      event.preventDefault();
      select(tabs[next], true);
    });
  });
  select(tabs[0]);
}

function nextStatus(link, state, currentId) {
  const missing = JSON.parse(link.dataset.required).filter(id => !state[id]);
  if (!missing.length) return { text: "학습 가능", priority: 0 };
  if (missing.length === 1 && missing[0] === currentId) {
    return { text: "이 챕터 완료 후 학습 가능", priority: 1 };
  }
  return { text: `선수 챕터 ${missing.length}개 남음`, priority: 2 };
}

function initChapterProgress(readProgress) {
  const currentId = document.body.dataset.pageId;
  const links = [...document.querySelectorAll("[data-chapter-node]")];
  const groups = [...document.querySelectorAll("[data-recommendation-group]")];

  function render(state = readProgress()) {
    for (const status of document.querySelectorAll("[data-chapter-status]")) {
      const complete = Boolean(state[status.dataset.chapterStatus]);
      status.textContent = complete ? "✓ 완료" : "미완료";
      status.classList.toggle("status-complete", complete);
    }
    for (const link of links) {
      const complete = Boolean(state[link.dataset.chapterNode]);
      const status = link.querySelector("[data-chapter-status]");
      link.classList.toggle("node-complete", complete);
      if (link.dataset.relationGroup === "next" && !complete) {
        const next = nextStatus(link, state, currentId);
        status.textContent = next.text;
        link.dataset.priority = next.priority;
      } else {
        link.dataset.priority = complete ? 3 : 0;
      }
    }
    for (const group of groups) {
      const list = group.querySelector("ul");
      const items = [...list.children];
      items.sort((a, b) => Number(a.firstElementChild.dataset.priority) - Number(b.firstElementChild.dataset.priority));
      for (const item of items) {
        item.hidden = item.firstElementChild.classList.contains("node-complete");
        list.append(item);
      }
      group.querySelector(".chapter-recommendation-empty").hidden = items.some(item => !item.hidden);
    }
  }
  render();
  window.addEventListener("atlas-progress-change", event => render(event.detail));
  window.addEventListener("storage", () => render());
  window.addEventListener("pageshow", () => render());
}

function initConceptPreviews() {
  const links = [...document.querySelectorAll("[data-concept-title]")];
  if (!links.length || !HTMLElement.prototype.showPopover) return;

  const popover = document.createElement("div");
  popover.className = "concept-preview";
  popover.id = "concept-preview";
  popover.setAttribute("popover", "auto");
  popover.setAttribute("role", "dialog");
  popover.setAttribute("aria-labelledby", "concept-preview-title");
  const title = document.createElement("h3");
  title.id = "concept-preview-title";
  const relation = document.createElement("p");
  relation.className = "concept-preview-relation";
  const description = document.createElement("p");
  const openLink = document.createElement("a");
  openLink.className = "concept-preview-open";
  openLink.textContent = "챕터 읽기 →";
  const dismiss = document.createElement("button");
  dismiss.type = "button";
  dismiss.className = "concept-preview-close";
  dismiss.setAttribute("aria-label", "개념 설명 닫기");
  dismiss.textContent = "×";
  dismiss.addEventListener("click", () => popover.hidePopover());
  popover.append(relation, title, description, openLink, dismiss);
  document.body.append(popover);

  let trigger;
  function position() {
    if (!trigger || !popover.matches(":popover-open")) return;
    const anchor = trigger.getBoundingClientRect();
    if (anchor.bottom < 0 || anchor.top > innerHeight) {
      popover.hidePopover();
      return;
    }
    const left = Math.max(12, Math.min(anchor.left, innerWidth - popover.offsetWidth - 12));
    const top = anchor.bottom + 8 + popover.offsetHeight <= innerHeight - 12
      ? anchor.bottom + 8 : Math.max(12, anchor.top - popover.offsetHeight - 8);
    popover.style.left = `${left}px`;
    popover.style.top = `${top}px`;
  }

  for (const link of links) {
    link.setAttribute("aria-haspopup", "dialog");
    link.setAttribute("aria-controls", popover.id);
    link.setAttribute("aria-expanded", "false");
    link.addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
      event.preventDefault();
      if (trigger === link && popover.matches(":popover-open")) {
        popover.hidePopover();
        return;
      }
      trigger?.setAttribute("aria-expanded", "false");
      trigger = link;
      title.textContent = link.dataset.conceptTitle;
      relation.textContent = link.dataset.conceptRelation;
      description.textContent = link.dataset.conceptSummary;
      openLink.href = link.href;
      link.setAttribute("aria-expanded", "true");
      if (!popover.matches(":popover-open")) popover.showPopover();
      position();
      openLink.focus({ preventScroll: true });
    });
  }
  popover.addEventListener("beforetoggle", event => {
    if (event.newState !== "closed") return;
    trigger?.setAttribute("aria-expanded", "false");
  });
  window.addEventListener("scroll", position, { passive: true });
  window.addEventListener("resize", position);
}

export function initChapterNavigation(readProgress) {
  if (document.body.dataset.pageKind !== "chapter") return;
  initMapReturn();
  initChapterTabs();
  initChapterProgress(readProgress);
  initConceptPreviews();
  const history = document.getElementById("edit-history");
  if (history) {
    const revealHistory = () => {
      if (location.hash === "#edit-history") history.open = true;
    };
    document.querySelector("[data-history-link]")?.addEventListener("click", () => { history.open = true; });
    window.addEventListener("hashchange", revealHistory);
    revealHistory();
  }

  const localMap = document.querySelector(".chapter-local-map");
  if (localMap && matchMedia("(max-width: 720px)").matches) localMap.open = false;
}
