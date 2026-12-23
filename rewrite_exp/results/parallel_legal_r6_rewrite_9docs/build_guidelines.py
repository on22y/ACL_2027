"""Validate the human-authored r6 edit directions against the frozen evidence."""
from collections import Counter
import json
from pathlib import Path
import re

RUN = Path(__file__).resolve().parent
PROJECT = RUN.parents[2]
SOURCE = PROJECT / "retrieval_input_query/input_query.json"
HANDOFF = PROJECT / "rewrite_exp/rewrite_Guideline/REWRITE_GUIDELINE_FORMAT_HANDOFF.md"
RETRIEVAL = PROJECT / "retrieval_exp/results/dynamic_v2_parallel_legal_r6_r1"

import run_legal_only_9docs as legal

load, sha, read_rows, write_rows = legal.load, legal.sha, legal.read_rows, legal.write_rows
save = legal.prior_runner.save


def ensure(cond, detail):
    if not cond:
        raise ValueError(detail)


def checks():
    gate = load(RUN / "evidence_validation.json")
    ensure(gate["status"] == "passed" and gate["legal_lookup_success_ids"] == 21
           and gate["legal_lookup_success_pairs"] == 90 and gate["linguistic_lookup_success_links"] == 115,
           "Evidence gate not passed")
    for name, checksum in gate["output_hashes"].items():
        ensure(sha(RUN / name) == checksum, f"Evidence output changed: {name}")
    for path, h in gate["input_and_artifact_sha256"].items():
        ensure(sha(Path(path)) == h, f"Evidence input changed: {path}")
    return gate


def build():
    gate = checks()
    references = {f.name: {"path": str(f), "sha256": sha(f)} for f in (HANDOFF,) if f.is_file()}
    format_file = HANDOFF.with_name("REWRITE_GUIDELINE_FORMAT.md")
    if format_file.is_file():
        references[format_file.name] = {"path": str(format_file), "sha256": sha(format_file)}
    ensure(len(references) >= 1, "No common guideline format available")
    plan = load(RUN / "editorial_plan.json")
    data = load(SOURCE)
    docs = {row["doc_id"]: row for row in data["documents"]}
    queries = {row["query_id"]: row for row in data["queries"]}
    originals = {q["query_id"]: q for q in read_rows(RETRIEVAL / "dynamic_outputs.jsonl")}
    evidence = {(x["doc_id"], x["query_id"], x["knowledge_id"]): x for x in read_rows(RUN / "evidence_links.jsonl")}
    ensure(len(evidence) == 205, "Evidence mapping duplicate")
    directions, map_rows, linked_intent = [], [], {}
    expected = {}
    for qid, q in originals.items():
        for item in q["selected_knowledge"]:
            expected[(q["doc_id"], qid, item["knowledge_id"])] = ("selected_knowledge", item["rank"], item["reason"])
        for key in q["activated_bindings"]:
            expected[(q["doc_id"], qid, key)] = ("activated_binding", None, None)
    ensure(expected.keys() == evidence.keys(), "Unexpected joined evidence IDs")
    for doc_id, doc in docs.items():
        rows = []
        ensure(legal.prior_runner.digest(doc["text"]) == doc["text_sha256"], f"Source text hash {doc_id}")
        for domain, target, change, preserve, check, refs, pattern in plan["plan"]:
            if f"REAL-{domain}" != doc_id:
                continue
            guide_id = f"G{len(rows)+1:02d}"
            rule = {"guideline_id": guide_id, "target": target, "change": change, "preserve": preserve,
                    "check": check, "basis": ["retrieved_evidence", "source_fidelity"] if refs else ["source_fidelity"]}
            rows.append(rule)
            re.compile(pattern)
            for ref in refs.split():
                code, item = ref.split("/")
                ns = {"L": "legal", "N": "ling"}[code[0]]
                qid = f"{doc_id}-{ns}-I{code[1:]}"
                key = (doc_id, qid, f"{ns}:{item}")
                ensure(key in evidence, f"Reviewed linkage not selected: {guide_id}/{key}")
                linked_intent.setdefault(key, {})[guide_id] = rule
        ensure(bool(rows), f"No guidelines: {doc_id}")
        patterns = {r["guideline_id"]: p[-1] for r,p in zip(rows, (p for p in plan["plan"] if p[0] == doc_id.removeprefix("REAL-")),strict=True)}
        directions.append({"doc_id": doc_id, "guidelines": rows, "source_sha256": doc["text_sha256"],
                           "verification_patterns": patterns})
    for key, (kind, rank, reason) in expected.items():
        doc_id, qid, kid = key
        e = evidence[key]
        ensure(e["item_type"] == kind and e["rank"] == rank and e["lookup_status"] == "lookup_success", f"Evidence changed {key}")
        span_ids = [s["span_id"] for s in queries[qid]["retrieval_input"]["source_spans"]]
        ensure(e["source_span_ids"] == span_ids, f"Source linkage {key}")
        original_spans = queries[qid]["retrieval_input"]["source_spans"]
        linked = linked_intent.get(key)
        short = kid.split(":",1)[1]
        if linked:
            actions = {}
            for gid, directive in linked.items():
                if e["namespace"] == "legal":
                    ensure(not e["limitations"] and e["verification_tier"] == "primary_file_verified", f"Restricted basis {key}")
                    principle = plan["reasons"][short]
                    claim_ids = [c["claim_id"] for c in e["evidence"]["claims"]]
                elif kind == "activated_binding":
                    hub = next(b for b in e["evidence"]["bindings"] if b["id"] == kid)
                    principle, claim_ids = hub["response"], []
                else:
                    principle, claim_ids = reason, []
                actions[gid] = {"principle": principle, "source_span_ids": span_ids,
                                "source_relation": directive["preserve"], "edit_action": directive["change"],
                                **({"claim_ids": claim_ids} if claim_ids else {})}
            disposition = {"status": "linked", "guideline_ids": list(actions), "evidence_to_action": actions}
        elif e["namespace"] == "legal":
            disposition = {"status": "excluded", "guideline_ids": [],
                           "reason": plan["reasons"][short] + " It supplies no additional edit for this query: " +
                               queries[qid]["retrieval_input"]["retrieval_goal"]}
        else:
            if kind == "activated_binding":
                hub = next(b for b in e["evidence"]["bindings"] if b["id"] == kid)
                criterion = hub["trigger"]
            else:
                criterion = reason
            disposition = {"status": "excluded", "guideline_ids": [], "reason": (
                f"This item adds no separate action beyond the source-specific instructions for "
                f"{queries[qid]['retrieval_input']['retrieval_goal']} Retrieved scope: {criterion}")}
        map_rows.append({"doc_id": doc_id, "query_id": qid, "knowledge_id": kid, "namespace": e["namespace"],
                         "item_type": kind, "source_span_ids": span_ids, "rank": rank,
                         "evidence_status": {"lookup_status": e["lookup_status"], "verification_tier": e.get("verification_tier"),
                                             "limitations": e["limitations"], "review_status": e.get("review_status")},
                         **disposition})
    ensure(len(directions) == 9 and len(map_rows) == 205, "Output totals")
    guide_ids = {row["doc_id"]: {x["guideline_id"] for x in row["guidelines"]} for row in directions}
    ensure(all(set(r["guideline_ids"]) <= guide_ids[r["doc_id"]] for r in map_rows), "Guideline ID mismatch")
    ensure(Counter((r["namespace"], r["item_type"]) for r in map_rows) ==
           {("legal", "selected_knowledge"): 90, ("ling", "selected_knowledge"): 97, ("ling", "activated_binding"): 18}, "Coverage totals")
    for name, rows in (("rewrite_guidelines.jsonl", directions), ("knowledge_to_guideline.jsonl", map_rows)):
        write_rows(RUN / name, rows)
        ensure(read_rows(RUN / name) == rows, f"Readback {name}")
    summary = {"status": "complete", "documents": 9, "verified_documents": [r["doc_id"] for r in directions],
               "legal_selected": 90, "linguistic_selected": 97, "activated_bindings": 18,
               "guideline_sections": sum(len(r["guidelines"]) for r in directions), "mapped_rows": len(map_rows),
               "dispositions": dict(Counter(r["status"] for r in map_rows)), "format_references": references,
               "format_source_available": format_file.is_file(), "evidence_validation_sha256": sha(RUN / "evidence_validation.json"),
               "output_hashes": {name: sha(RUN / name) for name in ("rewrite_guidelines.jsonl", "knowledge_to_guideline.jsonl")}}
    save(RUN / "guideline_validation.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    build()
