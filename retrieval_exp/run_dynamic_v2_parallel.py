"""Run independent frozen Dynamic v2 sessions in document-priority batches."""
from collections import Counter
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
import sys
from time import perf_counter, sleep

from experiments.hybrid_ontology_retrieval.v2 import run_dynamic_retrieval as v2

core = v2.old
baseline = core.baseline
PROJECT = Path(__file__).resolve().parents[1]
INPUT = PROJECT / "retrieval_input_query/input_query.json"
RUN = Path(__file__).resolve().parent / "results/dynamic_v2_parallel_r1"
FILES = ("dynamic_outputs.jsonl", "tool_traces.jsonl", "ret_a_ranked.jsonl")
NAMESPACES = ("legal", "ling")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    data = core.load(INPUT)
    docs = {doc["doc_id"]: doc for doc in data["documents"]}
    assert data["language"] == "en" and len(data["documents"]) == len(docs) == 9
    assert len(data["queries"]) == len({row["query_id"] for row in data["queries"]}) == 48
    assert Counter(row["namespace"] for row in data["queries"]) == {"legal": 18, "ling": 30}
    assert data["canonical_kb_snapshot"] == "ontology-full-r1"
    for key, name in (("legal", "legal"), ("linguistic", "linguistic")):
        assert core.digest(core.ROOT / f"runtime_kb/full/{name}.json") == data["canonical_kb_artifact_sha256"][key]
    expected = {doc_id: {ns: [] for ns in NAMESPACES} for doc_id in docs}
    rows = {}
    for row in data["queries"]:
        doc = docs[row["doc_id"]]
        payload = row["retrieval_input"]
        assert set(payload) == core.a4.INPUT_FIELDS and payload["namespace"] == row["namespace"]
        assert doc["language"] == "en" and baseline.digest(doc["text"].encode()) == doc["text_sha256"]
        for span in payload["source_spans"]:
            offsets = re.fullmatch(re.escape(doc["doc_id"]) + r":S(\d+)-(\d+)", span["span_id"])
            assert offsets is not None, span["span_id"]
            start, end = map(int, offsets.groups())
            assert 0 <= start < end <= len(doc["text"]) and doc["text"][start:end] == span["text"], span["span_id"]
        rows[row["query_id"]] = row | {"split": doc["split"]}
        expected[row["doc_id"]][row["namespace"]].append(row["query_id"])

    assert all(all(namespaces.values()) for namespaces in expected.values())
    doc_order = {doc_id: index for index, doc_id in enumerate(docs)}
    groups = []
    for namespace in NAMESPACES:
        ordered = [rows[qid] for namespaces in expected.values() for qid in namespaces[namespace]]
        groups.extend(ordered[i:i + baseline.BATCH_SIZE] for i in range(0, len(ordered), baseline.BATCH_SIZE))
    groups.sort(key=lambda group: max(doc_order[row["doc_id"]] for row in group))
    return data["dataset_id"], expected, groups


def generate_group(model, group, indexes, nodes, system):
    states = [v2.Query(row, v2.Session(indexes[row["namespace"]]), system) for row in group]
    turn = 0
    while any(not query.done for query in states):
        grouped = {}
        for query in states:
            if not query.done:
                grouped.setdefault(query.next_tool(), []).append(query)
        for mode, subset in grouped.items():
            if mode is None:
                for query in subset:
                    if not query.forced:
                        query.messages.append({"role": "user", "content":
                            "Tool use is closed. Output the final JSON using only retrieved cards and report missing checks."})
            keys = "|".join(query.row["query_id"] for query in subset)
            print(f"turn {turn}, next_tool={mode}, {keys}", flush=True)
            generated = v2.generate(model, subset, baseline.stable_seed(f"{keys}|{turn}|{mode}"), mode)
            for query, result in zip(subset, generated, strict=True):
                query.handle(result, mode)
        turn += 1
        assert turn <= max(core.BUDGET.values()) + 3, "Exploration turn budget exceeded"
    ranked, dynamic, traces = zip(*(v2.result_rows(query, nodes) for query in states), strict=True)
    v2.save_group(RUN, FILES, (dynamic, traces, ranked))


def report(expected, groups, status, started, model_ready, **extra):
    stored = {}
    for file in FILES:
        rows = baseline.read_rows(RUN / file)
        stored[file] = {row["query_id"]: row for row in rows}
        assert len(stored[file]) == len(rows), f"Duplicate IDs in {file}"
    dynamic, traces, ranked = (stored[file] for file in FILES)
    assert ranked.keys() <= dynamic.keys() & traces.keys(), "A committed ranking lacks its matching result or trace"
    expected_rows = {row["query_id"]: row for group in groups for row in group}
    assert all(rows.keys() <= expected_rows.keys() for rows in stored.values()), "Unexpected output IDs"
    for query_id, row in ranked.items():
        source = expected_rows[query_id]
        r, d, t = row, dynamic[query_id], traces[query_id]
        assert all(record["doc_id"] == source["doc_id"] and record["namespace"] == source["namespace"]
                   and record["split"] == source["split"] for record in (r, d, t))
        assert r["structured_retrieval_input"] == source["retrieval_input"]
        assert r["execution_status"] == d["status"] == t["final_output_status"]
        assert [k["knowledge_id"] for k in r["selected_knowledge"]] == [
            k["knowledge_id"] for k in d["selected_knowledge"]]
        assert all(k["knowledge_id"].startswith(r["namespace"] + ":") for k in r["selected_knowledge"])
    good = {query_id for query_id, row in ranked.items() if row["execution_status"] in v2.VALID}
    completed = []
    documents = {}
    for doc_id, namespaces in expected.items():
        query_ids = set(namespaces["legal"] + namespaces["ling"])
        failed = sorted((query_ids & ranked.keys()) - good)
        state = "complete" if query_ids <= good else ("has_errors" if failed else "pending")
        if state == "complete":
            completed.append(doc_id)
        documents[doc_id] = {"status": state, "query_ids": namespaces, "failed_query_ids": failed,
                             "empty_query_ids": sorted(qid for qid in query_ids & good
                                                       if ranked[qid]["execution_status"] == "empty")}
    summary = {
        "status": status, "updated_utc": timestamp(), "expected_queries": len(expected_rows),
        "recorded_queries": len(ranked), "valid_queries_by_namespace":
            {ns: sum(ranked[qid]["namespace"] == ns for qid in good) for ns in NAMESPACES},
        "execution_status_counts": dict(Counter(r["execution_status"] for r in ranked.values())),
        "completed_document_ids": completed, "documents": documents,
        "elapsed_since_process_start_seconds": round(perf_counter() - started, 2),
        "elapsed_since_model_ready_seconds": round(perf_counter() - model_ready, 2) if model_ready else None,
        **extra,
    }
    core.save(RUN / "execution_summary.json", summary)
    return summary, ranked.keys()


def run(started):
    dataset_id, expected, groups = prepare()
    v2.bind_runtime()
    protocol = v2.protocol()
    assert protocol == core.load(v2.FROZEN), "Current implementation differs from the frozen Dynamic v2"
    assert core.validate() == core.load(core.VIEW / "integrity_validation.json")
    reference = core.PILOT / "runs" / core.ARMS["real"]
    config = core.load(reference / "run_manifest.json")["frozen_configuration"]
    gpu = None
    model_ready = None
    try:
        while gpu is None:
            try:
                gpu = core.check_environment(config)
            except core.GpuUnavailable as error:
                report(expected, groups, "waiting_for_gpu", started, model_ready, gpu_wait_reason=str(error))
                print(f"{timestamp()} {error}. Waiting for physical GPU 2.", flush=True)
                sleep(60)

        assert gpu["physical_indices"] == ["2"]
        manifest = {
            "dataset_id": dataset_id, "input_path": str(INPUT), "input_sha256": core.digest(INPUT),
            "python": sys.executable, "gpu": gpu, "protocol": protocol,
            "reference_arm": str(reference), "dynamic_v2_manifest": str(v2.FROZEN),
            "dynamic_v2_manifest_sha256": core.digest(v2.FROZEN), "runner_sha256": core.digest(Path(__file__)),
            "generation_environment": config["environment"] | {"gpu": gpu["devices"][0]["hardware"]},
            "backend": "transformers.generate", "precision": "BF16", "attention": "sdpa",
            "enable_thinking": True, "max_batch_size": baseline.BATCH_SIZE,
            "notes": ["Single physical GPU 2 with the existing BF16 SDPA backend.",
                      "New dataset. Schedule keeps a single namespace per batch and prioritizes earlier documents. "
                      "The existing batch-size limit and seed derivation are unchanged."],
            "batches": [[row["query_id"] for row in group] for group in groups],
            "documents": expected, "output_files": FILES,
        }
        manifest_path = RUN / "run_manifest.json"
        if manifest_path.exists():
            assert core.compact(core.load(manifest_path)) == core.compact(manifest), "Resume manifest mismatch"
        else:
            core.save(manifest_path, manifest)
        summary, done = report(expected, groups, "loading_model", started, model_ready)
        if len(done) == sum(map(len, groups)):
            status = "complete" if len(summary["completed_document_ids"]) == len(expected) else "completed_with_errors"
            report(expected, groups, status, started, model_ready, last_batch=len(groups))
            return
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            baseline.MODEL, local_files_only=True, trust_remote_code=False, padding_side="left")
        assert tokenizer.chat_template == (reference / "prompts/chat_template.jinja").read_text()
        assert tokenizer.convert_tokens_to_ids("</think>") == baseline.THINK_END
        indexes = {ns: v2.Index(ns) for ns in NAMESPACES}
        nodes = {k: v["record"] for k, v in indexes["legal"].evidence["judgments"].items()}
        nodes.update(indexes["ling"].evidence["criteria"])
        model = core.Engine(tokenizer, gpu["device_map"])
        model_ready = perf_counter()
        report(expected, groups, "running", started, model_ready)
        print(f"{timestamp()} Model ready. {len(groups)} namespace batches on physical GPU 2.", flush=True)
        system = v2.PROMPT.read_text(encoding="utf-8")
        for number, group in enumerate(groups, 1):
            group_ids = {row["query_id"] for row in group}
            if group_ids <= done:
                continue
            assert not group_ids & done, "A partially committed batch cannot preserve its seed"
            print(f"{timestamp()} Batch {number}/{len(groups)} {group[0]['namespace']}", flush=True)
            generate_group(model, group, indexes, nodes, system)
            summary, done = report(expected, groups, "running", started, model_ready, last_batch=number)
            print(f"{timestamp()} Saved {summary['recorded_queries']}/48 queries; "
                  f"{len(summary['completed_document_ids'])}/9 complete documents.", flush=True)
        status = "complete" if len(summary["completed_document_ids"]) == len(expected) else "completed_with_errors"
        report(expected, groups, status, started, model_ready, last_batch=len(groups))
    except Exception as error:
        report(expected, groups, "failed", started, model_ready, fatal_error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    started = perf_counter()
    if sys.argv[1:] == ["--check"]:
        dataset_id, expected, groups = prepare()
        print(dataset_id, len(expected), len(groups))
        for group in groups:
            print(group[0]["namespace"], [row["doc_id"] for row in group])
    else:
        assert not sys.argv[1:]
        RUN.mkdir(parents=True, exist_ok=True)
        print(f"{timestamp()} PID {os.getpid()} Python {sys.executable}", flush=True)
        lock = os.open(RUN, os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(started)
        finally:
            os.close(lock)
