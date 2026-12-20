const SVG_NS = "http://www.w3.org/2000/svg";
const NODE_WIDTH = 172;
const NODE_HEIGHT = 68;
const TRACK_COLORS = {
  "track:01-llm-models": "model",
  "track:02-serving-systems": "serving",
  "track:03-system-design": "design",
};

const shortTitles = {
  "chapter:transformer-and-autoregressive-lm": "Transformer · AR LM",
  "chapter:attention-heads-and-kv-representations": "MHA · MQA · GQA · MLA",
  "chapter:long-context-sparse-attention": "DSA · Indexer · KPool",
  "chapter:linear-and-hybrid-attention": "Linear · Hybrid Attention",
  "chapter:moe-architecture-and-conditional-computation": "MoE Architecture",
  "chapter:diffusion-llm-lineage-and-principles": "Diffusion LLM",
  "chapter:looped-transformers-and-recurrent-depth": "Looped Transformer",
  "chapter:convergence-as-iterative-refinement": "반복 정제와 수렴",
  "chapter:attention-kernels-and-backends": "FlashAttention · FlashInfer",
  "chapter:kv-cache-and-paged-attention": "KV Cache · PagedAttention",
  "chapter:long-context-serving-and-kv-memory": "Long-Context Serving",
  "chapter:iterative-generation-serving": "반복 생성 서빙",
  "chapter:vllm-tensorrt-llm-neuron-comparison": "vLLM · TensorRT · Neuron",
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function svgElement(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

function groupOf(node) {
  return TRACK_COLORS[node.track] || "neutral";
}

export async function initKnowledgeMap(readProgress) {
  const app = document.querySelector("[data-knowledge-map]");
  if (!app) return;
  const prefix = document.body.dataset.rootPrefix || "./";
  let graph;
  try {
    const response = await fetch(new URL(prefix + "knowledge-map.json", location.href));
    if (!response.ok) throw new Error("Graph unavailable");
    graph = await response.json();
  } catch {
    app.classList.add("map-unavailable");
    return;
  }

  const nodes = new Map(graph.nodes.map(node => [node.id, node]));
  const children = new Map(graph.nodes.map(node => [node.id, []]));
  for (const node of graph.nodes) if (node.parent) children.get(node.parent).push(node);
  const links = graph.edges.filter(edge => edge.kind !== "contains");
  const chapters = graph.nodes.filter(node => node.kind === "chapter");
  const viewport = app.querySelector("[data-map-viewport]");
  const world = app.querySelector("[data-map-world]");
  const inspector = app.querySelector("[data-map-inspector]");
  const scopeSelect = app.querySelector("[data-map-scope]");
  const breadcrumb = app.querySelector("[data-map-breadcrumb]");
  const scaleOutput = app.querySelector("[data-map-scale]");
  const params = new URLSearchParams(location.search);
  let view = params.get("view") === "tree" ? "tree" : "mindmap";
  let scope = nodes.has(params.get("scope")) ? params.get("scope") : app.dataset.scope;
  if (!nodes.has(scope) || nodes.get(scope).kind === "chapter") scope = "root";
  let selected = nodes.has(params.get("node")) ? params.get("node") : scope;
  const visiblePrerequisite = view === "tree" && links.some(edge =>
    edge.kind === "requires" && edge.source === selected && isDescendant(edge.target, scope)
  );
  if (nodes.get(selected).kind === "chapter" && !isDescendant(selected, scope) && !visiblePrerequisite) {
    scope = nodes.get(selected).parent;
  } else if (nodes.get(selected).kind === "chapter" && view === "mindmap" && scope === "root") {
    scope = nodes.get(selected).parent;
  }
  let scale = 1, layout, positions = new Map(), buttonMap = new Map(), edgeElements = [];
  let lastMobile = viewport.clientWidth < 600;

  function isDescendant(id, ancestor) {
    for (let current = nodes.get(id); current; current = nodes.get(current.parent)) {
      if (current.id === ancestor) return true;
    }
    return false;
  }

  function descendants(id) {
    return chapters.filter(chapter => isDescendant(chapter.id, id));
  }

  function completion(node) {
    const list = node.kind === "chapter" ? [node] : descendants(node.id);
    const state = readProgress();
    return { total: list.length, done: list.filter(chapter => state[chapter.progressId]).length };
  }

  function chapterHref(node) {
    const url = new URL(prefix + node.href, location.href);
    url.searchParams.set("mapView", view);
    url.searchParams.set("mapScope", scope);
    url.searchParams.set("mapNode", node.id);
    return url;
  }

  function saveLocation() {
    const url = new URL(location.href);
    if (view === "mindmap") url.searchParams.delete("view");
    else url.searchParams.set("view", view);
    url.searchParams.set("scope", scope);
    if (selected === scope) url.searchParams.delete("node");
    else url.searchParams.set("node", selected);
    history.replaceState(null, "", url);
  }

  function focusScope(id) {
    if (!nodes.has(id)) return;
    const node = nodes.get(id);
    scope = node.kind === "chapter" ? node.parent : id;
    selected = id;
    render(true);
    saveLocation();
    if (lastMobile) viewport.scrollIntoView({ block: "start", behavior: "instant" });
  }

  function selectNode(id) {
    if (!positions.has(id)) {
      focusScope(id);
      return;
    }
    selected = id;
    updateSelection();
    renderInspector();
    saveLocation();
    if (lastMobile) inspector.scrollIntoView({ block: "start", behavior: "instant" });
  }

  function drawMindmap(mobile) {
    const result = new Map();
    const put = (id, x, y) => result.set(id, { x, y });
    const parent = nodes.get(scope);
    if (mobile) {
      const width = Math.max(viewport.clientWidth - 12, 340);
      const column = width / 2;
      let row = 1;
      put(scope, width / 2, 58);
      if (parent.kind === "root") {
        for (const track of children.get(scope)) {
          put(track.id, width / 2, 55 + row++ * 92);
          const sections = children.get(track.id);
          sections.forEach((section, i) => put(section.id, (i % 2 + .5) * column, 55 + (row + Math.floor(i / 2)) * 92));
          row += Math.ceil(sections.length / 2);
        }
      } else if (parent.kind === "track") {
        for (const section of children.get(scope)) {
          put(section.id, width / 2, 55 + row++ * 92);
          children.get(section.id).forEach((chapter, i) => put(chapter.id, (i % 2 + .5) * column, 55 + (row + Math.floor(i / 2)) * 92));
          row += Math.ceil(children.get(section.id).length / 2);
        }
      } else {
        children.get(scope).forEach((chapter, i) => put(chapter.id, (i % 2 + .5) * column, 55 + (row + Math.floor(i / 2)) * 92));
        row += Math.ceil(children.get(scope).length / 2);
      }
      return { positions: result, width, height: Math.max(row * 92 + 30, 440), nodeWidth: Math.min(NODE_WIDTH, column - 12) };
    }
    if (parent.kind === "root") {
      const width = 1080, height = 565;
      put(scope, 540, 234);
      const tracks = children.get(scope);
      tracks.forEach((track, index) => {
        const sections = children.get(track.id);
        const placement = index === 0 ? [340, 234] : index === 1 ? [740, 234] : [540, 394];
        put(track.id, ...placement);
        sections.forEach((section, i) => {
          if (index === 2) {
            put(section.id, 540 + (i - (sections.length - 1) / 2) * 235, 518);
          } else {
            put(section.id, index === 0 ? 110 : 970, 48 + i * (378 / Math.max(1, sections.length - 1)));
          }
        });
      });
      return { positions: result, width, height, nodeWidth: NODE_WIDTH };
    }
    if (parent.kind === "track") {
      const sections = children.get(scope);
      const width = Math.max(760, sections.length * 206 + 56);
      const maxRows = Math.max(1, ...sections.map(section => children.get(section.id).length));
      put(scope, width / 2, 60);
      sections.forEach((section, index) => {
        const x = (index + .5) * width / sections.length;
        put(section.id, x, 158);
        children.get(section.id).forEach((chapter, i) => put(chapter.id, x, 264 + i * 88));
      });
      return { positions: result, width, height: 310 + maxRows * 88, nodeWidth: NODE_WIDTH };
    }
    const list = children.get(scope);
    const width = 820, height = Math.max(420, (Math.ceil(list.length / 2) + 1) * 94);
    put(scope, width / 2, height / 2);
    list.forEach((chapter, i) => {
      const side = i % 2, index = Math.floor(i / 2);
      const count = Math.ceil((list.length - side) / 2);
      put(chapter.id, side ? 680 : 140, height / 2 + (index - (count - 1) / 2) * 94);
    });
    return { positions: result, width, height, nodeWidth: NODE_WIDTH };
  }

  function drawTechTree(mobile) {
    const ids = new Set(descendants(scope).map(node => node.id));
    // Include immediate prerequisites outside the selected branch.
    for (const edge of links) {
      if (edge.kind === "requires" && ids.has(edge.target) && isDescendant(edge.target, scope)) ids.add(edge.source);
    }
    const levels = new Map();
    for (const chapter of chapters) {
      if (!ids.has(chapter.id)) continue;
      if (!levels.has(chapter.level)) levels.set(chapter.level, []);
      levels.get(chapter.level).push(chapter);
    }
    const sorted = [...levels.entries()].sort((a, b) => a[0] - b[0]);
    const result = new Map();
    const width = mobile ? Math.max(340, viewport.clientWidth - 12) : Math.max(820, sorted.length * 220 + 56);
    const nodeWidth = mobile ? Math.min(NODE_WIDTH, width / 2 - 12) : NODE_WIDTH;
    const headings = [];
    let height = 0;
    if (mobile) {
      let y = 48;
      sorted.forEach(([level, group]) => {
        headings.push({ text: "단계 " + (level + 1), x: width / 2, y });
        group.forEach((node, i) => result.set(node.id, { x: (i % 2 + .5) * width / 2, y: y + 64 + Math.floor(i / 2) * 90 }));
        y += Math.ceil(group.length / 2) * 90 + 54;
      });
      height = y;
    } else {
      let max = 0;
      sorted.forEach(([level, group], index) => {
        const x = 28 + (index + .5) * (width - 56) / sorted.length;
        headings.push({ text: "단계 " + (level + 1), x, y: 34 });
        group.forEach((node, i) => result.set(node.id, { x, y: 100 + i * 92 }));
        max = Math.max(max, group.length);
      });
      height = Math.max(500, 100 + max * 92);
    }
    return { positions: result, width, height, headings, nodeWidth };
  }

  function representative(id) {
    for (let node = nodes.get(id); node; node = nodes.get(node.parent)) {
      if (positions.has(node.id)) return node.id;
    }
    return null;
  }

  function visibleEdges() {
    if (view === "tree") return links.filter(edge => positions.has(edge.source) && positions.has(edge.target));
    const result = new Map();
    for (const edge of graph.edges) {
      if (edge.kind === "contains") {
        if (positions.has(edge.source) && positions.has(edge.target)) result.set(edge.source + "|" + edge.target + "|contains", edge);
        continue;
      }
      const source = representative(edge.source), target = representative(edge.target);
      if (!source || !target || source === target || source === scope || target === scope) continue;
      const key = source + "|" + target + "|" + edge.kind;
      if (!result.has(key)) result.set(key, { ...edge, source, target, count: 0 });
      result.get(key).count++;
    }
    return [...result.values()];
  }

  function edgePath(edge) {
    const a = positions.get(edge.source), b = positions.get(edge.target);
    const dx = b.x - a.x, dy = b.y - a.y;
    const radius = Math.min((layout.nodeWidth / 2 + 3) / Math.max(Math.abs(dx), 1), (NODE_HEIGHT / 2 + 3) / Math.max(Math.abs(dy), 1));
    const x1 = a.x + dx * radius, y1 = a.y + dy * radius;
    const x2 = b.x - dx * radius, y2 = b.y - dy * radius;
    if (edge.kind === "contains" && scope !== "root" && nodes.get(scope).kind === "track") {
      return "M" + x1 + " " + y1 + " C" + x1 + " " + (y1 + y2) / 2 + " " + x2 + " " + (y1 + y2) / 2 + " " + x2 + " " + y2;
    }
    if (view === "tree" && !lastMobile) {
      const middle = (x1 + x2) / 2;
      return "M" + x1 + " " + y1 + " C" + middle + " " + y1 + " " + middle + " " + y2 + " " + x2 + " " + y2;
    }
    if (edge.kind === "contains" && Math.abs(dx) > 100 && Math.abs(dy) > 20) {
      return "M" + x1 + " " + y1 + " C" + (x1 + x2) / 2 + " " + y1 + " " + (x1 + x2) / 2 + " " + y2 + " " + x2 + " " + y2;
    }
    return "M" + x1 + " " + y1 + " L" + x2 + " " + y2;
  }

  function drawWorld() {
    world.replaceChildren();
    buttonMap.clear();
    edgeElements = [];
    world.style.setProperty("--world-width", layout.width + "px");
    world.style.setProperty("--world-height", layout.height + "px");
    const plane = element("div", "map-plane");
    world.append(plane);
    const svg = svgElement("svg", { viewBox: "0 0 " + layout.width + " " + layout.height, "aria-hidden": "true", class: "map-edges" });
    const defs = svgElement("defs", {});
    const marker = svgElement("marker", { id: "map-arrow", viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "6", markerHeight: "6", orient: "auto" });
    marker.append(svgElement("path", { d: "M0 0L10 5L0 10Z", fill: "currentColor" }));
    defs.append(marker); svg.append(defs); plane.append(svg);
    for (const edge of visibleEdges()) {
      const path = svgElement("path", {
      d: edgePath(edge), class: "map-edge edge-" + edge.kind,
        ...(edge.kind === "requires" ? { "marker-end": "url(#map-arrow)" } : {}),
      });
      svg.append(path);
      edgeElements.push({ edge, path });
    }
    for (const heading of layout.headings || []) {
      const label = element("span", "map-level", heading.text);
      label.style.left = heading.x + "px"; label.style.top = heading.y + "px";
      plane.append(label);
    }
    for (const [id, pos] of positions) {
      const node = nodes.get(id);
      const button = element("button", "map-node " + groupOf(node) + " node-" + node.kind);
      button.type = "button";
      button.dataset.nodeId = id;
      button.style.left = pos.x + "px"; button.style.top = pos.y + "px";
      button.style.width = layout.nodeWidth + "px";
      button.title = node.title;
      button.setAttribute("aria-label", node.title);
      const progress = completion(node);
      button.append(element("span", "map-node-title", shortTitles[id] || node.title));
      const status = node.kind === "chapter" ? (progress.done ? "✓ 완료" : node.readingTime || "학습") : progress.done + "/" + progress.total + " 완료";
      button.append(element("span", "map-node-status", status));
      if (progress.total && progress.done === progress.total) button.classList.add("node-complete");
      button.addEventListener("click", () => selectNode(id));
      button.addEventListener("dblclick", () => node.kind === "chapter" ? location.assign(chapterHref(node)) : focusScope(id));
      plane.append(button);
      buttonMap.set(id, button);
    }
  }

  function updateSelection() {
    const connected = new Set([selected]);
    for (const { edge } of edgeElements) {
      if (edge.source === selected) connected.add(edge.target);
      if (edge.target === selected) connected.add(edge.source);
    }
    const active = selected !== scope && positions.has(selected);
    for (const [id, button] of buttonMap) {
      button.setAttribute("aria-pressed", String(id === selected));
      button.classList.toggle("node-dim", active && !connected.has(id));
    }
    for (const { edge, path } of edgeElements) {
      const highlight = active && (edge.source === selected || edge.target === selected);
      path.classList.toggle("edge-highlight", highlight);
      path.classList.toggle("edge-dim", active && !highlight);
    }
  }

  function relationList(title, items) {
    if (!items.length) return;
    inspector.append(element("h3", "map-detail-label", title));
    const list = element("ul", "map-detail-links");
    for (const { node, label } of items) {
      const li = element("li");
      const button = element("button", groupOf(node), node.title);
      button.type = "button";
      if (label) button.append(element("span", "map-relation-label", label));
      button.addEventListener("click", () => selectNode(node.id));
      li.append(button); list.append(li);
    }
    inspector.append(list);
  }

  function renderInspector() {
    const node = nodes.get(selected);
    const progress = completion(node);
    inspector.replaceChildren();
    const kicker = element("p", "map-detail-kicker " + groupOf(node), node.kind === "chapter" ? nodes.get(node.parent).title : node.kind === "root" ? "전체 학습" : nodes.get(node.track).title);
    const title = element("h2", "map-detail-title", node.title);
    const summary = element("p", "map-detail-summary", node.summary.replace(/\s*\[S\d+\]/g, ""));
    inspector.append(kicker, title, summary);
    const actions = element("div", "map-detail-actions");
    if (node.kind === "chapter") {
      const link = element("a", "map-open-chapter", "챕터 읽기 →");
      link.href = chapterHref(node);
      actions.append(link);
      inspector.append(element("p", "map-meta", [node.readingTime, node.updatedAt, progress.done ? "학습 완료" : "미완료"].filter(Boolean).join(" · ")));
    } else {
      const button = element("button", "map-open-chapter", node.id === scope ? "전체 지도" : "하위 주제 펼치기 →");
      button.type = "button";
      button.addEventListener("click", () => focusScope(node.id === scope ? "root" : node.id));
      if (node.id !== "root" || scope !== "root") actions.append(button);
      inspector.append(element("p", "map-meta", progress.done + " / " + progress.total + " 챕터 완료"));
    }
    inspector.append(actions);
    if (node.kind !== "chapter") {
      relationList("하위 주제", children.get(node.id).map(child => ({ node: child, label: "" })));
      const aggregates = edgeElements
        .map(item => item.edge)
        .filter(edge => edge.kind !== "contains" && (edge.source === node.id || edge.target === node.id))
        .map(edge => ({
          node: nodes.get(edge.source === node.id ? edge.target : edge.source),
          label: (edge.kind === "related" ? "연관" : edge.target === node.id ? "선수 학습 포함" : "후속 학습 포함") + " · " + (edge.count || 1) + "개 연결",
        }));
      relationList("영역 간 연결", aggregates);
    } else {
      const relation = (kind, incoming) => links.filter(edge => edge.kind === kind && (incoming ? edge.target === selected : edge.source === selected))
        .map(edge => ({ node: nodes.get(incoming ? edge.source : edge.target), label: kind === "related" ? edge.label : "" }));
      relationList("선수 학습", relation("requires", true));
      if (node.externalPrerequisites.length) {
        inspector.append(element("p", "map-meta", "외부 기초 지식: " + node.externalPrerequisites.join(", ")));
      }
      relationList("이어지는 학습", relation("requires", false));
      relationList("연관 개념", [...relation("related", true), ...relation("related", false)]);
    }
  }

  function applyScale(value, center = false) {
    const old = scale;
    const x = viewport.scrollLeft + viewport.clientWidth / 2, y = viewport.scrollTop + viewport.clientHeight / 2;
    scale = Math.max(.30, Math.min(1.6, value));
    world.style.setProperty("--map-scale", scale);
    scaleOutput.textContent = Math.round(scale * 100) + "%";
    if (center) {
      viewport.scrollLeft = x * scale / old - viewport.clientWidth / 2;
      viewport.scrollTop = y * scale / old - viewport.clientHeight / 2;
    }
  }

  function fit() {
    const ratio = Math.min(viewport.clientWidth / layout.width, viewport.clientHeight / layout.height);
    applyScale(Math.min(1, ratio));
    viewport.scrollLeft = 0; viewport.scrollTop = 0;
  }

  function reveal(id) {
    const pos = positions.get(id);
    if (!pos) return;
    viewport.scrollLeft = Math.max(0, pos.x * scale - viewport.clientWidth / 2);
    viewport.scrollTop = Math.max(0, pos.y * scale - viewport.clientHeight / 2);
  }

  function render(resetZoom) {
    lastMobile = viewport.clientWidth < 600;
    layout = view === "mindmap" ? drawMindmap(lastMobile) : drawTechTree(lastMobile);
    positions = layout.positions;
    app.dataset.view = view;
    drawWorld();
    updateSelection();
    renderInspector();
    scopeSelect.value = scope;
    breadcrumb.replaceChildren();
    const ancestors = [];
    for (let node = nodes.get(scope); node; node = nodes.get(node.parent)) ancestors.unshift(node);
    ancestors.forEach(node => {
      const button = element("button", "", node.kind === "root" ? "전체 지도" : node.title);
      button.type = "button";
      button.disabled = node.id === scope;
      button.addEventListener("click", () => focusScope(node.id));
      breadcrumb.append(button);
    });
    for (const button of app.querySelectorAll("[data-map-view]")) button.setAttribute("aria-pressed", String(button.dataset.mapView === view));
    app.querySelector("[data-map-primary-legend]").textContent = view === "mindmap" ? "분류" : "학습 단계";
    app.querySelector("[data-map-primary-legend]").parentElement.hidden = view === "tree";
    const progress = completion(nodes.get("root"));
    app.querySelector("[data-map-progress]").textContent = progress.done + " / " + progress.total + " 완료";
    if (resetZoom) {
      if (!lastMobile && view === "mindmap" && scope === "root") fit();
      else {
        applyScale(lastMobile ? 1 : Math.min(1, viewport.clientWidth / Math.min(layout.width, 1080)));
        viewport.scrollLeft = 0; viewport.scrollTop = 0;
        if (selected !== scope) reveal(selected);
      }
    } else applyScale(scale);
  }

  for (const node of graph.nodes.filter(node => node.kind !== "chapter")) {
    const option = element("option", "", (node.kind === "section" ? "　" : "") + (node.kind === "root" ? "전체 지도" : node.title));
    option.value = node.id; scopeSelect.append(option);
  }
  scopeSelect.addEventListener("change", () => focusScope(scopeSelect.value));
  for (const button of app.querySelectorAll("[data-map-view]")) {
    button.addEventListener("click", () => {
      view = button.dataset.mapView; render(true); saveLocation();
    });
  }
  for (const button of app.querySelectorAll("[data-map-zoom]")) {
    button.addEventListener("click", () => {
      if (button.dataset.mapZoom === "fit") fit();
      else applyScale(scale * (button.dataset.mapZoom === "in" ? 1.2 : 1 / 1.2), true);
    });
  }
  // Native scrolling handles touch and keyboard; desktop users can drag empty canvas.
  let drag = null;
  viewport.addEventListener("pointerdown", event => {
    if (event.pointerType !== "mouse" || event.button !== 0 || event.target.closest("button")) return;
    drag = { x: event.clientX, y: event.clientY, left: viewport.scrollLeft, top: viewport.scrollTop };
    viewport.setPointerCapture(event.pointerId);
    viewport.classList.add("is-dragging");
  });
  viewport.addEventListener("pointermove", event => {
    if (!drag) return;
    viewport.scrollLeft = drag.left - event.clientX + drag.x;
    viewport.scrollTop = drag.top - event.clientY + drag.y;
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) viewport.addEventListener(type, () => { drag = null; viewport.classList.remove("is-dragging"); });
  app.classList.add("map-ready");
  render(true);
  let resizeTimer;
  new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      const mobile = viewport.clientWidth < 600;
      render(mobile !== lastMobile || (view === "mindmap" && scope === "root"));
    }, 140);
  }).observe(viewport);
  window.addEventListener("pageshow", () => render(false));
  window.addEventListener("storage", () => render(false));
}
