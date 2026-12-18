"""Build the shared curriculum graph from the published chapter metadata."""

from collections import defaultdict
import json


PREREQUISITE_ALIASES = {
    "Transformer 모델 구조": "transformer-and-autoregressive-lm",
    "Feed-Forward Network": "transformer-and-autoregressive-lm",
    "Diffusion LLM 계보와 원리": "diffusion-llm-lineage-and-principles",
    "Looped Transformer와 recurrent depth": "looped-transformers-and-recurrent-depth",
    "반복 정제와 수렴": "convergence-as-iterative-refinement",
    "Windows ML": "windows-ml",
}

EXTERNAL_PREREQUISITES = {
    "확률의 조건부 분해",
    "벡터와 행렬 곱의 기초",
    "분산 추론과 Collective Communication",
}


def build_graph(modules, docs_root, relationships_path):
    nodes = []
    edges = []
    chapters = [chapter for module in modules for chapter in module.chapters]
    titles = {chapter.title: chapter.progress_id for chapter in chapters}
    chapter_ids = {chapter.progress_id for chapter in chapters}

    def add_node(id_, kind, title, summary, parent=None, track=None, **extra):
        nodes.append({
            "id": id_, "kind": kind, "title": title, "summary": summary,
            "parent": parent, "track": track, **extra,
        })
        if parent:
            edges.append({"source": parent, "target": id_, "kind": "contains", "label": "하위 주제"})

    def href(item):
        return item.output_dir.relative_to(docs_root).as_posix() + "/"

    add_node("root", "root", "LLM Knowledge Atlas", "모델 이론, 서빙 시스템과 종합 설계의 학습 지도")
    for module in modules:
        track = f"track:{module.slug}"
        add_node(track, "track", module.title, module.summary, "root", track, href=href(module))
        for section in module.sections:
            section_id = f"section:{module.slug}/{section.slug}"
            add_node(section_id, "section", section.title, section.summary, track, track, href=href(section))
            for chapter in section.chapters:
                id_ = f"chapter:{chapter.progress_id}"
                external = []
                prerequisites = set()
                for prerequisite in chapter.prerequisites:
                    resolved = titles.get(prerequisite) or PREREQUISITE_ALIASES.get(prerequisite)
                    if resolved:
                        if resolved not in chapter_ids:
                            raise ValueError(f"Unknown prerequisite ID: {resolved}")
                        prerequisites.add(resolved)
                    elif prerequisite in EXTERNAL_PREREQUISITES:
                        external.append(prerequisite)
                    else:
                        raise ValueError(f"Unresolved prerequisite for {chapter.title}: {prerequisite}")
                add_node(
                    id_, "chapter", chapter.title, chapter.summary, section_id, track,
                    href=href(chapter), progressId=chapter.progress_id,
                    readingTime=chapter.reading_time, updatedAt=chapter.updated_at,
                    externalPrerequisites=external,
                )
                for prerequisite in sorted(prerequisites):
                    edges.append({
                        "source": f"chapter:{prerequisite}", "target": id_,
                        "kind": "requires", "label": "선수 학습",
                    })

    for relation in json.loads(relationships_path.read_text(encoding="utf-8")):
        if relation["source"] not in chapter_ids or relation["target"] not in chapter_ids:
            raise ValueError(f"Unknown related chapter: {relation}")
        edges.append({
            "source": f"chapter:{relation['source']}", "target": f"chapter:{relation['target']}",
            "kind": "related", "label": relation["label"],
        })

    # Reject cyclic prerequisites before rendering a topological learning path.
    incoming = defaultdict(list)
    for edge in edges:
        if edge["kind"] == "requires":
            incoming[edge["target"]].append(edge["source"])
    depths = {}
    visiting = set()

    def depth(id_):
        if id_ in visiting:
            raise ValueError(f"Cyclic prerequisite: {id_}")
        if id_ not in depths:
            visiting.add(id_)
            depths[id_] = max((depth(parent) + 1 for parent in incoming[id_]), default=0)
            visiting.remove(id_)
        return depths[id_]

    for node in nodes:
        if node["kind"] == "chapter":
            node["level"] = depth(node["id"])
    return {"nodes": nodes, "edges": edges}
