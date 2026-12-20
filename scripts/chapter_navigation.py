"""Build a chapter's local view of the shared knowledge graph."""

import html
import json
import posixpath
import re
from urllib.parse import urlsplit


TRACK_CLASSES = {
    "track:01-llm-models": "model",
    "track:02-serving-systems": "serving",
    "track:03-system-design": "design",
}

# Terms that unambiguously refer to a chapter in the surrounding graph.
# Only terms for directly connected chapters are eligible for automatic links.
CONCEPT_TERMS = {
    "transformer-and-autoregressive-lm": ("autoregressive transformer", "autoregressive LM", "Transformer"),
    "attention-heads-and-kv-representations": ("KV head", "MHA", "MQA", "GQA", "MLA"),
    "long-context-sparse-attention": ("sparse attention", "DSA", "Lightning Indexer", "KPool"),
    "linear-and-hybrid-attention": ("linear attention", "hybrid attention", "DeltaNet", "Kimi Linear"),
    "moe-architecture-and-conditional-computation": ("mixture of experts", "MoE"),
    "diffusion-llm-lineage-and-principles": ("diffusion LLM", "dLLM", "diffusion language model"),
    "looped-transformers-and-recurrent-depth": ("looped transformer", "recurrent depth"),
    "convergence-as-iterative-refinement": ("iterative refinement", "반복 정제", "수렴"),
    "transformer-inference": ("Transformer inference", "Transformer 추론"),
    "memory-bandwidth-latency": ("memory bandwidth", "메모리 대역폭", "HBM bandwidth", "Roofline"),
    "prefill-vs-decode": ("prefill/decode", "prefill vs decode", "prefill과 decode"),
    "llm-inference-metrics": ("TTFT", "TPOT", "goodput"),
    "serving-stack-overview": ("serving stack", "서빙 스택"),
    "kv-cache-and-paged-attention": ("PagedAttention", "KV cache", "KV 캐시"),
    "continuous-batching": ("continuous batching", "연속 배칭"),
    "prefix-caching": ("prefix caching", "prefix reuse", "prefix cache"),
    "speculative-decoding": ("speculative decoding", "draft model"),
    "structured-outputs-and-tool-calling": ("structured output", "tool calling", "grammar constrained decoding"),
    "long-context-serving-and-kv-memory": ("long-context serving", "KV memory", "memory pressure"),
    "iterative-generation-serving": ("iterative generation serving", "반복 생성 서빙"),
    "attention-kernels-and-backends": ("FlashAttention", "FlashInfer", "FlexAttention", "attention backend"),
    "disaggregated-prefill-decode": ("disaggregated serving", "disaggregated prefill", "prefill/decode 분리"),
    "moe-serving-and-expert-parallelism": ("expert parallelism", "expert parallel"),
    "scheduling-and-admission-control": ("admission control", "scheduler"),
    "model-parallelism-tp-pp-ep": ("tensor parallelism", "pipeline parallelism", "model parallelism"),
    "rack-scale-hardware-and-networking": ("rack-scale", "NVLink", "InfiniBand"),
    "quantization-basics": ("quantization", "양자화"),
    "gpu-vs-npu-mental-model": ("GPU vs NPU",),
    "npu-architecture-basics": ("NPU architecture", "NPU 아키텍처"),
    "npu-friendly-quantization": ("NPU quantization", "NPU 양자화"),
    "onnx-graph-and-lowering": ("ONNX graph", "graph lowering"),
    "runtime-and-execution-provider": ("execution provider", "execution providers", "vendor runtime", "runtime graph", "runtime 경로"),
    "onnx-runtime-qnn": ("ONNX Runtime QNN", "QNN EP", "QNN"),
    "windows-ml": ("Windows ML",),
    "ryzen-ai-oga": ("Ryzen AI", "OGA"),
    "openvino-npu": ("OpenVINO",),
    "mlir-stablehlo-iree": ("MLIR", "StableHLO", "IREE"),
    "vllm-tensorrt-llm-neuron-comparison": ("TensorRT-LLM", "Neuron", "vLLM"),
    "server-npu-serving": ("server NPU", "Ascend"),
    "benchmarking-and-observability": ("benchmarking", "benchmark", "observability", "벤치마크", "관측 가능성", "관측 도구", "관측"),
    "profiling-debugging-and-bottlenecks": ("profiling", "프로파일링", "디버깅", "관측 도구"),
    "cloud-vs-edge-inference-tradeoffs": ("cloud vs edge", "edge inference", "엣지 추론", "클라우드 서비스", "on-device AI"),
}

GROUP_TITLES = {
    "prerequisites": "선수 학습",
    "next": "이어지는 학습",
    "related": "연관 개념",
}


def concept_summary(node):
    summary = re.sub(r"\s*\[(?:S|I)\d+\]", "", node["summary"]).strip()
    if len(summary) <= 180:
        return summary
    return summary[:177].rsplit(" ", 1)[0] + "…"


class ChapterNavigation:
    def __init__(self, graph, progress_id, root):
        self.root = root
        self.nodes = {node["id"]: node for node in graph["nodes"]}
        self.current = self.nodes[f"chapter:{progress_id}"]
        self.groups = {key: [] for key in GROUP_TITLES}
        self.required = {node["id"]: [] for node in self.nodes.values() if node["kind"] == "chapter"}
        for edge in graph["edges"]:
            source, target = edge["source"], edge["target"]
            if edge["kind"] == "requires":
                self.required[target].append(self.nodes[source]["progressId"])
                if target == self.current["id"]:
                    self.groups["prerequisites"].append((self.nodes[source], ""))
                if source == self.current["id"]:
                    self.groups["next"].append((self.nodes[target], ""))
            elif edge["kind"] == "related" and self.current["id"] in (source, target):
                other = target if source == self.current["id"] else source
                self.groups["related"].append((self.nodes[other], edge["label"]))

        # Cross-track reading is particularly useful in the related group.
        self.groups["related"].sort(key=lambda item: item[0]["track"] == self.current["track"])
        self.by_path = {node["href"].rstrip("/"): node for node in self.nodes.values() if node["kind"] == "chapter"}
        self.concepts = {}
        self.relation_labels = {}
        for group, items in self.groups.items():
            for node, label in items:
                self.relation_labels[node["id"]] = label or GROUP_TITLES[group]
                for term in (node["title"], *CONCEPT_TERMS.get(node["progressId"], ())):
                    self.concepts.setdefault(term.casefold(), node)
        terms = sorted(self.concepts, key=len, reverse=True)
        self.term_pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(html.escape(term)) for term in terms) + r")(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ) if terms else None
        self.seen_concepts = set()

    def node_class(self, node):
        return TRACK_CLASSES.get(node["track"], "neutral")

    def map_href(self):
        return f'{self.root}?node={html.escape(self.current["id"])}'

    def href(self, node):
        return self.root + html.escape(node["href"])

    def chapter_node(self, href):
        url = urlsplit(html.unescape(href))
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            return None
        path = posixpath.normpath(posixpath.join(self.current["href"], url.path))
        if path.endswith("/index.html"):
            path = path[:-len("/index.html")]
        node = self.by_path.get(path)
        return node if node and node["id"] != self.current["id"] else None

    def concept_link(self, node, label, href=None):
        self.seen_concepts.add(node["id"])
        relation = self.relation_labels.get(node["id"], self.nodes[node["track"]]["title"])
        return (
            f'<a class="concept-link {self.node_class(node)}" href="{href or self.href(node)}" data-chapter-link '
            f'data-concept-title="{html.escape(node["title"])}" data-concept-summary="{html.escape(concept_summary(node))}" '
            f'data-concept-relation="{html.escape(relation)}">{label}</a>'
        )

    def link_terms(self, text, reserve):
        if not self.term_pattern:
            return text

        def replace(match):
            node = self.concepts[html.unescape(match[0]).casefold()]
            if node["id"] in self.seen_concepts:
                return match[0]
            return reserve(self.concept_link(node, match[0]))

        return self.term_pattern.sub(replace, text)

    def status(self, node):
        return f'<span class="chapter-node-status" data-chapter-status="{html.escape(node["progressId"])}">미완료</span>'

    def node_link(self, node, label="", group=""):
        required = html.escape(json.dumps(self.required[node["id"]], ensure_ascii=False))
        track_name = html.escape(self.nodes[node["track"]]["title"])
        return (
            f'<a class="chapter-node {self.node_class(node)}" href="{self.href(node)}" data-chapter-link '
            f'data-chapter-node="{html.escape(node["progressId"])}" data-required="{required}" '
            f'data-relation-group="{group}">'
            f'<strong>{html.escape(node["title"])}</strong>'
            + (f'<span class="chapter-node-label">{html.escape(label)}</span>' if label else "")
            + f'<span class="chapter-node-meta"><span class="chapter-node-track">{track_name}</span>{self.status(node)}</span></a>'
        )

    def external_items(self):
        return "".join(
            f'<li class="chapter-external"><span>{html.escape(item)}</span><small>외부 기초 지식</small></li>'
            for item in self.current["externalPrerequisites"]
        )

    def items(self, group, include_external=True):
        links = "".join(
            f'<li>{self.node_link(node, label, group)}</li>'
            for node, label in self.groups[group]
        )
        if group == "prerequisites" and include_external:
            links += self.external_items()
        return links

    def local_map(self):
        branches = []
        for group in ("prerequisites", "next"):
            items = self.items(group)
            branches.append(
                f'<div class="chapter-map-branch {group}{"" if items else " no-nodes"}">'
                f'<h3>{GROUP_TITLES[group]}</h3>'
                + (f'<ul>{items}</ul>' if items else '<p>연결된 챕터 없음</p>')
                + '</div>'
            )
        related = self.items("related")
        current = self.current
        count = sum(len(items) for items in self.groups.values())
        return f'''
    <details class="chapter-local-map" data-chapter-navigation open>
      <summary><span class="chapter-map-title">주변 지식 지도</span><span class="chapter-map-count">{count}개 챕터 연결</span></summary>
      <div class="chapter-map-body">
        <div class="chapter-map-flow">
          {branches[0]}
          <div class="chapter-map-center">
            <div class="chapter-map-current {self.node_class(current)}">
              <span>현재 챕터</span><strong>{html.escape(current["title"])}</strong>{self.status(current)}
            </div>
          </div>
          {branches[1]}
        </div>
        {f'<div class="chapter-map-related"><h3>연관 개념</h3><ul>{related}</ul></div>' if related else ''}
      </div>
      <div class="chapter-map-footer"><div class="map-legend"><span><i class="map-line prerequisite"></i>선수·후속 학습</span><span><i class="map-line related"></i>연관 개념</span></div>
        <a href="{self.map_href()}" data-map-focus>전체 지도에서 보기 ↗</a></div>
    </details>'''

    def relation_lists(self, recommendations=False):
        titles = {"prerequisites": "먼저 복습할 지식", "next": "다음 학습 후보", "related": "함께 읽을 개념"} if recommendations else GROUP_TITLES
        sections = []
        for group, title in titles.items():
            items = self.items(group, include_external=not recommendations)
            if not items:
                continue
            attributes = f' data-recommendation-group="{group}"' if recommendations else ""
            sections.append(
                f'<section class="chapter-relation-group"{attributes}><h3>{title}</h3><ul>{items}</ul>'
                + ('<p class="chapter-recommendation-empty" hidden>이미 모두 학습했어요.</p>' if recommendations else '')
                + '</section>'
            )
        return "".join(sections) or '<p class="chapter-no-relations">연결된 챕터가 없습니다.</p>'

    def recommendations(self):
        return f'''
    <section class="chapter-recommendations surface" data-chapter-navigation id="next-learning">
      <div class="chapter-recommendation-heading"><div><h2>이어서 학습하기</h2><p>선수 지식과 학습 완료 상태에 따라 다음에 읽을 내용을 확인하세요.</p></div>
        <button class="progress-toggle" type="button" data-progress-toggle data-progress-id="{html.escape(self.current["progressId"])}">학습 완료로 표시</button></div>
      <div class="chapter-recommendation-grid">{self.relation_lists(recommendations=True)}</div>
    </section>'''
