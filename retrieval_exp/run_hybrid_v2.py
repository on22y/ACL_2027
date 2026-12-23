"""Run one namespace of the archived Dynamic + Hybrid v2 experiment on the new input."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import gc
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

EXPERIMENT = Path(__file__).resolve().parent
PROJECT = EXPERIMENT.parent
LEGACY = PROJECT.with_name("Legal_Linguistic_Agent")
sys.path.insert(0, str(LEGACY))

from experiments.hybrid_ontology_retrieval.v2 import run_dynamic_retrieval as v2

old = v2.old
base = old.baseline
INPUT = PROJECT / "retrieval_input_query/input_query.json"
REFERENCE = old.PILOT / "runs/qwen_retrieval_ret_a4_real_r1"
CONDITIONS = {"legal_only": ("legal", "0", 18), "linguistic_only": ("ling", "1", 30)}
FILES = ("dynamic_outputs.jsonl", "tool_traces.jsonl", "ret_a_ranked.jsonl")
read_rows, save, load, digest = base.read_rows, v2.save, v2.load, v2.digest


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def input_rows(namespace, count):
    data = load(INPUT)
    docs = {row["doc_id"]: row for row in data["documents"]}
    rows = data["queries"]
    assert len(docs) == 9 and len(rows) == len({r["query_id"] for r in rows}) == 48
    assert Counter(r["namespace"] for r in rows) == {"legal": 18, "ling": 30}
    for row in rows:
        payload = row["retrieval_input"]
        assert row["doc_id"] in docs and payload["namespace"] == row["namespace"]
        assert set(payload) == old.a4.INPUT_FIELDS and payload["source_spans"]
    selected = [row | {"split": docs[row["doc_id"]]["split"]} for row in rows
                if row["namespace"] == namespace]
    assert len(selected) == count
    return sorted(selected, key=lambda r: r["query_id"])


def prepare_index(namespace):
    idx = v2.Index(namespace)
    valid_nodes = set(idx.cards) | set(idx.hubs)
    edges = idx.view["semantic_graph"]["edges"]
    kept = [e for e in edges if {e["source"], e["target"]} <= valid_nodes]
    for source, edges_from_source in idx.neighbors.items():
        idx.neighbors[source] = [edge for edge in edges_from_source
                                 if source in valid_nodes and edge[0] in valid_nodes]
    assert all(k.startswith(namespace + ":") for k in valid_nodes | set(idx.issues))
    evidence_key = "judgments" if namespace == "legal" else "criteria"
    nodes = {k: v["record"] if namespace == "legal" else v
             for k, v in idx.evidence[evidence_key].items()}
    assert nodes.keys() == idx.cards.keys()
    return idx, nodes, len(edges) - len(kept)


def infer_group(model, rows, idx, nodes, prompt, batch_size):
    states = [v2.Query(row, v2.Session(idx), prompt) for row in rows]
    turn = 0
    while any(not q.done for q in states):
        pending = {}
        for q in states:
            if not q.done:
                pending.setdefault(q.next_tool(), []).append(q)
        for tool, subset in pending.items():
            if tool is None:
                for q in subset:
                    if not q.forced:
                        q.messages.append({"role": "user", "content":
                            "Tool use is closed. Output the final JSON using only retrieved cards and report missing checks."})
            keys = "|".join(q.row["query_id"] for q in subset)
            print(f"turn={turn} tool={tool} max_batch_size={batch_size} {keys}", flush=True)
            results = v2.generate(model, subset, base.stable_seed(f"{keys}|{turn}|{tool}"), tool)
            for q, value in zip(subset, results, strict=True):
                q.handle(value, tool)
        turn += 1
        assert turn <= v2.CONFIG["tool_budgets"][idx.namespace] + 3, "Exploration turn budget exceeded"
    return tuple(zip(*(v2.result_rows(q, nodes) for q in states), strict=True))


def verify_rows(ranked, outputs, traces, valid_cards, valid_hubs, inputs):
    for r, d, t in zip(ranked, outputs, traces, strict=True):
        key = r["query_id"]
        namespace = inputs[key]["namespace"]
        assert r["structured_retrieval_input"] == inputs[key]["retrieval_input"]
        assert t["query_id"] == d["query_id"] == key and r["namespace"] == d["namespace"] == t["namespace"] == namespace
        assert r["execution_status"] == d["status"] == t["final_output_status"]
        selected = [row["knowledge_id"] for row in r["selected_knowledge"]]
        assert selected == [row["knowledge_id"] for row in d["selected_knowledge"]]
        assert set(selected) <= set(t["retrieved_card_ids"]) <= valid_cards
        assert set(d["activated_bindings"]) <= valid_hubs
        assert set(t["graph_discovered_ids"]) <= valid_cards
        assert set(t["graph_new_card_ids"]) <= set(t["graph_discovered_ids"]) & set(t["retrieved_card_ids"])
        for call in t["calls"]:
            if call["error"]:
                continue
            assert call["arguments"]["namespace"] == namespace
            assert set(call["arguments"].get("knowledge_ids", [])) <= valid_cards | valid_hubs
            result = call["returned"]
            opposite = "ling" if namespace == "legal" else "legal"
            assert f'"{opposite}:' not in v2.compact(result), f"Cross-namespace tool payload: {key}"
            if call["name"] == "get_neighbors":
                assert all({n["from_id"],n["target_id"]} <= valid_cards | valid_hubs for n in result["neighbors"])


def stored(path):
    outputs, traces, ranked = [{r["query_id"]: r for r in read_rows(path / name)} for name in FILES]
    assert ranked.keys() <= traces.keys() & outputs.keys()
    return ranked, outputs, traces


def run(condition):
    namespace, physical_gpu, expected = CONDITIONS[condition]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == physical_gpu
    path = EXPERIMENT / "results" / condition
    path.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path / ".run.lock", os.O_CREAT | os.O_RDWR, 0o660), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(path, condition, namespace, physical_gpu, expected)


def execute(path, condition, namespace, physical_gpu, expected):
    summary = path / "execution_summary.json"
    progress = load(summary).get("batches", []) if summary.exists() else []
    errors_path = path / "execution_errors.jsonl"
    errors = read_rows(errors_path)
    batch_size = base.BATCH_SIZE
    if errors and errors[-1].get("next_batch_size"):
        batch_size = errors[-1]["next_batch_size"]

    def state(status, **extra):
        rows = list(stored(path)[0].values())
        statuses = Counter(r["execution_status"] for r in rows)
        save(summary, {"status":status,"condition":condition,"namespace":namespace,"physical_gpu":physical_gpu,
                       "expected_queries":expected,"recorded_queries":len(rows),
                       "normal_queries":sum(statuses[s] for s in v2.VALID),
                       "execution_status_counts":dict(statuses),"active_batch_size":batch_size,
                       "batches":progress,"updated_at":utc_now(),**extra})

    def error(kind, **fields):
        row = {"at":utc_now(),"kind":kind,**fields}
        errors.append(row)
        base.atomic_write(errors_path, "".join(v2.compact(r) + "\n" for r in errors))

    try:
        v2.bind_runtime()
        frozen = v2.protocol()
        assert frozen == load(v2.FROZEN), "Existing v2 protocol differs from its frozen manifest"
        rows = input_rows(namespace, expected)
        inputs = {r["query_id"]: r for r in rows}
        idx, nodes, excluded = prepare_index(namespace)
        valid_cards, valid_hubs = set(idx.cards), set(idx.hubs)
        # Narrow the original tool namespace enum. The archived dispatch also checks the active index.
        old.TOOLS = deepcopy(old.TOOLS)
        for tool in old.TOOLS:
            tool["function"]["parameters"]["properties"]["namespace"]["enum"] = [namespace]
        config = load(REFERENCE / "run_manifest.json")["frozen_configuration"]
        gpu = old.check_environment(config)
        manifest = {"condition":condition,"namespace":namespace,"query_count":expected,
                    "query_order":list(inputs),"input_path":str(INPUT),"input_sha256":digest(INPUT),
                    "adapter_path":str(Path(__file__).resolve()),"adapter_sha256":digest(Path(__file__)),
                    "reference_run":str(REFERENCE),"environment":config["environment"],
                    "model":frozen["model"],"thinking_mode":True,"gpu":gpu,"protocol":frozen,
                    "actual_tools":old.TOOLS,"maximum_batch_size":base.BATCH_SIZE,
                    "oom_recovery":"Retry only the unfinished batch at half size. Record the deviation.",
                    "scoped_cards":len(valid_cards),"scoped_binding_hubs":len(valid_hubs),
                    "cross_scope_graph_edges_excluded":excluded}
        manifest["environment"] = manifest["environment"] | {"gpu":gpu["devices"][0]["hardware"],
                                                               "cuda_visible_devices":physical_gpu}
        manifest_path = path / "run_manifest.json"
        if manifest_path.exists():
            previous = load(manifest_path)
            assert previous == manifest, "Resume would change the original run configuration"
        else:
            save(manifest_path, manifest)
        if not errors_path.exists():
            base.atomic_write(errors_path, "")
        ranked, dynamic, traces = stored(path)
        completed = set(ranked)
        assert completed <= inputs.keys()
        verify_rows(ranked.values(), (dynamic[k] for k in ranked), (traces[k] for k in ranked),
                    valid_cards, valid_hubs, inputs)
        remaining = [r for r in rows if r["query_id"] not in completed]
        if not remaining:
            state("complete" if all(r["execution_status"] in v2.VALID for r in ranked.values()) else "complete_with_errors")
            return
        state("loading_model")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False,
                                                   padding_side="left")
        assert tokenizer.chat_template == (REFERENCE / "prompts/chat_template.jinja").read_text()
        assert tokenizer.convert_tokens_to_ids("</think>") == base.THINK_END
        print(f"{utc_now()} {condition}: loading {base.MODEL} on physical GPU {physical_gpu}", flush=True)
        model = old.Engine(tokenizer, gpu["device_map"])
        prompt = v2.PROMPT.read_text(encoding="utf-8")
        print(f"{utc_now()} {condition}: model ready, batch size {batch_size}", flush=True)
        state("running")
        while remaining:
            started = perf_counter()
            group = remaining[:batch_size]
            keys = [r["query_id"] for r in group]
            memory_error = None
            try:
                ranked_rows, output_rows, trace_rows = infer_group(model, group, idx, nodes, prompt, batch_size)
            except RuntimeError as exc:
                if batch_size <= 1 or not (
                    isinstance(exc, model.torch.OutOfMemoryError)
                    or "CUDA out of memory" in str(exc)
                    or str(exc).startswith("Batch cache and workspace on cuda:")
                ):
                    raise
                memory_error = str(exc)
            if memory_error is not None:
                reduced = max(1, batch_size // 2)
                error("memory_retry", query_ids=keys, error=memory_error, previous_batch_size=batch_size,
                      next_batch_size=reduced)
                print(f"{utc_now()} {condition}: memory recovery batch {batch_size} -> {reduced}: {memory_error}", flush=True)
                batch_size = reduced
                gc.collect()
                model.torch.cuda.empty_cache()
                state("running")
                continue
            verify_rows(ranked_rows, output_rows, trace_rows, valid_cards, valid_hubs, inputs)
            v2.save_group(path, FILES, (output_rows, trace_rows, ranked_rows))
            for r,t in zip(ranked_rows, trace_rows, strict=True):
                if r["execution_status"] not in v2.VALID or t["tool_error_count"]:
                    error("query_diagnostic", query_id=r["query_id"], status=r["execution_status"],
                          error=r["error_message"], tool_errors=[c["error"] for c in t["calls"] if c["error"]])
            elapsed = perf_counter() - started
            entry = {"batch":len(progress)+1,"query_ids":keys,"batch_size":len(group),
                     "configured_batch_size":batch_size,"wall_time_seconds":round(elapsed,3),"saved_at":utc_now(),
                     "statuses":dict(Counter(r["execution_status"] for r in ranked_rows)),
                     "tool_error_count":sum(t["tool_error_count"] for t in trace_rows),
                     "graph_discovery_queries":sum(bool(t["graph_discovered_ids"]) for t in trace_rows),
                     "graph_to_card_queries":sum(bool(t["graph_new_card_ids"]) for t in trace_rows)}
            progress.append(entry)
            del remaining[:len(group)]
            state("running")
            print(f"{utc_now()} BATCH_SAVED {condition} {v2.compact(entry)}", flush=True)
        hashes = {name:digest(path/name) for name in FILES}
        rows = stored(path)[0]
        assert len(rows) == expected
        state("complete" if all(r["execution_status"] in v2.VALID for r in rows.values()) else "complete_with_errors",
              result_sha256=hashes)
    except Exception as exc:
        error("fatal_error", error=str(exc), traceback=traceback.format_exc())
        state("failed", fatal_error=str(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=CONDITIONS)
    args = parser.parse_args()
    run(args.condition)

