"""Run frozen Dynamic v2 in baseline batches with only the Legal ontology replaced."""
from collections import Counter
import fcntl
import os
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import run_dynamic_v2_parallel as parallel
from experiments.hybrid_ontology_retrieval import ontology_tools
from experiments.hybrid_ontology_retrieval.build_retrieval_view import resolve
from experiments.hybrid_ontology_retrieval.hybrid.legal_no_originality_r6.session import ComparisonSession, OUTSIDE

core, v2, baseline = parallel.core, parallel.v2, parallel.baseline
REFERENCE_RUN = parallel.RUN
RUN = REFERENCE_RUN.with_name("dynamic_v2_parallel_legal_r6_r1")
R6 = core.VIEW / "legal_no_originality_r6"
LING = core.VIEW
VARIANT = "legal-no-originality-r6"
BASE_ROWS = v2.result_rows
FILES = parallel.FILES


class ScopedQuery(v2.Query):
    def next_tool(self):
        if self.session.outside_scope and self.session.search_rounds:
            return None
        return super().next_tool()


def scoped_rows(query, nodes):
    ranked, dynamic, trace = BASE_ROWS(query, nodes)
    session = query.session
    scope = OUTSIDE if session.outside_scope else "in_scope"
    for record in (ranked, dynamic, trace):
        record.update(ontology_variant=VARIANT, scope_status=scope)
    trace["scope_blocked_searches"] = session.scope_blocked_searches
    if session.outside_scope:
        assert not ranked["selected_knowledge"] and not dynamic["selected_knowledge"]
        trace["model_final_output_status"] = ranked["execution_status"]
        ranked["execution_status"] = dynamic["status"] = trace["final_output_status"] = "scope_blocked"
        trace["stopping_reason"] = OUTSIDE
    return ranked, dynamic, trace


def load_configuration():
    dataset, documents, groups = parallel.prepare()
    reference_manifest = core.load(REFERENCE_RUN / "run_manifest.json")
    assert reference_manifest["dataset_id"] == dataset
    assert reference_manifest["input_sha256"] == core.digest(parallel.INPUT)
    assert reference_manifest["documents"] == documents
    assert reference_manifest["batches"] == [[r["query_id"] for r in group] for group in groups]
    assert len(groups) == 13 and max(map(len, groups)) == reference_manifest["max_batch_size"] == 4
    v2.bind_runtime()
    protocol = v2.protocol()
    assert protocol == reference_manifest["protocol"] == core.load(v2.FROZEN)
    assert protocol["model"]["revision"] == "40c069824f4251a91eefaf281ebe4c544efd3e18"
    assert protocol["budget"] == {"legal": 8, "ling": 10}
    assert protocol["repair_limit"] == 1
    assert core.validate() == core.load(LING / "integrity_validation.json")

    validation_path = R6 / "validation.json"
    validation = core.load(validation_path)
    assert validation["variant_id"] == VARIANT
    assets = {}
    for name in ("legal_hybrid_view.json", "legal_selection_catalogue.json", "legal_evidence_store.json", "session.py"):
        path = R6 / name
        expected = (validation["additional_source_sha256"][str(path.relative_to(core.ROOT))]
                    if name == "session.py" else validation["artifact_sha256"][name])
        assert core.digest(path) == expected, f"r6 artifact changed: {path}"
        assets[name] = {"path": str(path), "sha256": expected}
    with patch.object(ontology_tools, "VIEW", R6):
        legal = v2.Index("legal")
    catalogue = core.load(R6 / "legal_selection_catalogue.json")
    assert legal.view["variant_id"] == legal.evidence["variant_id"] == catalogue["variant_id"] == VARIANT
    catalogued = {row["knowledge_id"]: row for row in catalogue["knowledge_records"]}
    assert len(catalogued) == len(catalogue["knowledge_records"]) == 41
    assert catalogued.keys() == legal.cards.keys() == legal.evidence["judgments"].keys()
    for key, item in legal.evidence["judgments"].items():
        assert item["resolved_catalogue"] == resolve(catalogued[key], catalogued[key])
        assert item["record"]["revision"] == legal.cards[key]["revision"] == catalogued[key]["revision"]
    assert all({edge["source"], edge["target"]} <= legal.cards.keys() for edge in legal.view["semantic_graph"]["edges"])

    ling = v2.Index("ling")
    ling_assets = {}
    for name in ("ling_hybrid_view.json", "ling_evidence_store.json"):
        path = LING / name
        checksum = core.digest(path)
        assert checksum == protocol["sha256"][str(path.relative_to(core.ROOT))]
        ling_assets[name] = {"path": str(path), "sha256": checksum}
    ontologies = {
        "legal": {
            "variant": VARIANT, "root": str(R6), "validation_sha256": core.digest(validation_path),
            "assets": assets, "cards_loaded": len(legal.cards), "catalogue_snapshot": catalogue["snapshot"],
            "translation_revision": catalogue["translation_revision"],
            "archive_provenance": "Validated server deployment. The requested ZIP was not available in checked locations.",
        },
        "ling": {
            "variant": "unchanged baseline Dynamic v2 hybrid view",
            "canonical_snapshot": "ontology-full-r1", "assets": ling_assets, "cards_loaded": len(ling.cards),
        },
    }
    nodes = {key: item["record"] for key, item in legal.evidence["judgments"].items()}
    nodes.update(ling.evidence["criteria"])
    print(f"{parallel.timestamp()} Loaded and verified {VARIANT}: {len(legal.cards)} Legal cards; "
          f"{len(ling.cards)} unchanged Linguistic cards.", flush=True)
    return reference_manifest, documents, groups, ontologies, {"legal": legal, "ling": ling}, nodes


def summary(documents, groups, status, started, model_ready, **extra):
    ranked = baseline.read_rows(RUN / "ret_a_ranked.jsonl")
    traces = baseline.read_rows(RUN / "tool_traces.jsonl")
    good = Counter(r["namespace"] for r in ranked if r["execution_status"] in v2.VALID)
    empty = [r["query_id"] for r in ranked if r["execution_status"] == "empty"]
    blocked = [r["query_id"] for r in ranked if r["execution_status"] == "scope_blocked"]
    partial = [r["query_id"] for r in traces if r.get("scope_blocked_searches") and r["query_id"] not in blocked]
    failures = [r["query_id"] for r in ranked if r["execution_status"] not in v2.VALID | {"scope_blocked"}]
    kwargs = {
        "normal_queries_by_namespace": dict.fromkeys(parallel.NAMESPACES, 0) | dict(good),
        "empty_query_ids": empty, "scope_blocked_query_ids": blocked, "scope_blocked_subgoal_query_ids": partial,
        "scope_blocked_search_count": sum(len(r.get("scope_blocked_searches", ())) for r in traces),
        "execution_error_query_ids": failures, "tool_errors_recorded": sum(r["tool_error_count"] for r in traces),
        **extra,
    }
    with patch.object(v2, "VALID", v2.VALID | {"scope_blocked"}):
        return parallel.report(documents, groups, status, started, model_ready, **kwargs)


def run(started):
    ref, docs, groups, ontologies, indexes, nodes = load_configuration()
    assert os.environ["CUDA_VISIBLE_DEVICES"] in ("2", "3")
    physical = os.environ["CUDA_VISIBLE_DEVICES"]
    model_ready = None
    try:
        reference = Path(ref["reference_arm"])
        config = core.load(reference / "run_manifest.json")["frozen_configuration"]
        while True:
            try:
                gpu = core.check_environment(config)
                break
            except core.GpuUnavailable as exc:
                summary(docs, groups, "waiting_for_gpu", started, model_ready, gpu_wait_reason=str(exc))
                print(f"{parallel.timestamp()} {exc}; waiting on GPU {physical}", flush=True)
                sleep(60)
        assert gpu["physical_indices"] == [physical]
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(baseline.MODEL, local_files_only=True,
                                                  trust_remote_code=False, padding_side="left")
        assert tokenizer.chat_template == (reference / "prompts/chat_template.jinja").read_text()
        assert tokenizer.convert_tokens_to_ids("</think>") == baseline.THINK_END
        manifest = ref | {
            "baseline_run": str(REFERENCE_RUN), "baseline_manifest_sha256": core.digest(REFERENCE_RUN / "run_manifest.json"),
            "gpu": gpu, "gpu_assignment_reason": os.environ.get("R6_GPU_REASON", "Preferred physical GPU 2"),
            "python": sys.executable, "runner_sha256": core.digest(Path(__file__)),
            "baseline_adapter_sha256": core.digest(Path(parallel.__file__)), "ontologies": ontologies,
            "notes": [
                "Baseline protocol fingerprints the v2 implementation; ontologies records the actual Legal r6 assets and unchanged Linguistic assets.",
                "Same v2 prompt, tools, budgets, decoding, seed derivation and batches. Only the Legal view, evidence, and its r6 scope policy are switched.",
                "scope_blocked denotes an intentional query-level refusal; blocked reformulations of an in-scope query are recorded separately.",
            ],
        }
        assert manifest["baseline_adapter_sha256"] == ref["runner_sha256"]
        path = RUN / "run_manifest.json"
        if path.exists():
            assert core.load(path) == manifest, "Resume manifest mismatch"
        else:
            core.save(path, manifest)
        current, done = summary(docs, groups, "loading_model", started, model_ready)
        if len(done) < 48:
            print(f"{parallel.timestamp()} Loading Qwen3-14B on physical GPU {physical}.", flush=True)
            model = core.Engine(tokenizer, gpu["device_map"])
            model_ready = perf_counter()
            summary(docs, groups, "running", started, model_ready)
            print(f"{parallel.timestamp()} Model ready. 13 baseline batches on physical GPU {physical}.", flush=True)
            prompt = v2.PROMPT.read_text(encoding="utf-8")
            for number, group in enumerate(groups, 1):
                group_ids = {row["query_id"] for row in group}
                if group_ids <= done:
                    continue
                assert not group_ids & done, "A partially committed batch cannot preserve its seed"
                namespace = group[0]["namespace"]
                print(f"{parallel.timestamp()} Batch {number}/{len(groups)} {namespace}", flush=True)
                if namespace == "legal":
                    with patch.multiple(v2, Query=ScopedQuery, Session=ComparisonSession, result_rows=scoped_rows):
                        with patch.object(core, "VIEW", R6):
                            parallel.generate_group(model, group, indexes, nodes, prompt)
                else:
                    parallel.generate_group(model, group, indexes, nodes, prompt)
                current, done = summary(docs, groups, "running", started, model_ready, last_batch=number)
                most_recent = current["execution_status_counts"]
                print(f"{parallel.timestamp()} Saved {len(done)}/48 queries; "
                      f"{len(current['completed_document_ids'])}/9 complete documents; {most_recent}.", flush=True)
        assert len(done) == 48
        status = "complete" if not current["execution_error_query_ids"] else "completed_with_errors"
        summary(docs, groups, status, started, model_ready, last_batch=len(groups),
                result_sha256={name: core.digest(RUN / name) for name in FILES})
    except Exception as exc:
        summary(docs, groups, "failed", started, model_ready, fatal_error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        load_configuration()
    else:
        assert not sys.argv[1:]
        started = perf_counter()
        RUN.mkdir(parents=True, exist_ok=True)
        parallel.RUN = RUN
        print(f"{parallel.timestamp()} PID {os.getpid()} Python {sys.executable}", flush=True)
        lock = os.open(RUN, os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(started)
        finally:
            os.close(lock)
