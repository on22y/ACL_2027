"""Run the frozen Dynamic + Hybrid v2 legal condition with the r6 view and evidence before final ranking."""
from collections import Counter
from copy import deepcopy
import fcntl
import gc
import os
from pathlib import Path
from time import perf_counter
import traceback
from unittest.mock import patch

import run_hybrid_v2 as legacy

from experiments.hybrid_ontology_retrieval import ontology_tools as base_tools
from experiments.hybrid_ontology_retrieval.hybrid.legal_no_originality_r6.session import ComparisonSession

v2, old, base = legacy.v2, legacy.old, legacy.base
load, save, digest = legacy.load, legacy.save, legacy.digest
VIEW = old.VIEW / "legal_no_originality_r6"
OUTPUT = legacy.EXPERIMENT / "results/legal_only/r6"
FILES = legacy.FILES
CONDITION, NAMESPACE, PHYSICAL_GPU, EXPECTED = "legal_only", "legal", "0", 18
EVIDENCE_NOTICE = (
    "For final selection, use the source, opinion role, scope and verification flags from get_evidence. "
    "Reassess the drafted IDs and their reasons using those records. Drop unsupported IDs, and do not promote "
    "coverage solely because a record was retrieved. Return final JSON using only evidence-inspected direct IDs."
)


class EvidenceQuery(v2.Query):
    def __post_init__(self):
        super().__post_init__()
        self.evidence_review_requested = False
        self.evidence_received = {}
        self.evidence_draft_ids = []
        self.exploration_budget = self.budget

    def next_tool(self):
        if self.evidence_review_requested or self.session.outside_scope and self.session.search_rounds:
            return None
        return super().next_tool()

    def finalize(self, value):
        entries = value["selected_knowledge"]
        simple = [{k: item[k] for k in ("knowledge_id", "rank", "reason")} for item in entries]
        _, status, _, _, error = base.validate_final(v2.compact({"selected_knowledge": simple}), self.session.visited)
        assert status in v2.VALID, error
        assert all(item["relevance_tier"] in {"direct", "supporting"} for item in entries)
        direct = [item["knowledge_id"] for item in entries if item["relevance_tier"] == "direct"]
        for i, call in enumerate(self.session.trace):
            if call["name"] == "get_evidence" and not call["error"]:
                for row in call["returned"]["evidence"]:
                    if not row.get("already_inspected"):
                        self.evidence_received[row["id"]] = (i, row)
        missing = [key for key in direct if key not in self.evidence_received]
        if self.evidence_review_requested:
            assert not missing, "Final review must only select evidence-inspected IDs."
        elif missing:
            self.evidence_review_requested = True
            self.evidence_draft_ids = direct
            self.messages.append({"role": "user", "content": "Review the draft ranking using these evidence lookups."})
            limit = old.ID_TOOL_LIMITS["get_evidence"]
            for start in range(0, len(missing), limit):
                keys = missing[start:start + limit]
                call = {"name": "get_evidence", "arguments": {"namespace": NAMESPACE, "knowledge_ids": keys}}
                result = self.session.dispatch(call)
                assert not result.get("error"), result
                i = len(self.session.trace) - 1
                self.session.trace[i]["scheduled_by"] = "runner_pre_final_evidence"
                assert [r["id"] for r in result["evidence"]] == keys
                self.evidence_received.update({r["id"]: (i, r) for r in result["evidence"]})
                self.messages.append({"role": "assistant", "content": "", "tool_calls": [{"function": call}]})
                self.messages.append({"role": "tool", "content": v2.compact(result)})
                self.budget += 1
            self.messages.append({"role": "user", "content": EVIDENCE_NOTICE})
            # A forced draft may still receive the same single format repair after evidence review.
            self.forced = False
            return None
        result = super().finalize(value)
        if self.session.outside_scope:
            self.stop_reason = "outside_r6_comparison_scope"
        return result

    def rows(self, nodes):
        with patch.object(old, "VIEW", VIEW):
            ranked, dynamic, trace = v2.result_rows(self, nodes)
        selected = [r["knowledge_id"] for r in ranked["selected_knowledge"]]
        citations = []
        for key in selected:
            step, item = self.evidence_received[key]
            citations.append({"knowledge_id": key, "call_index": step, "evidence": item})
        details = {"status": "attached" if citations else "no_selected_cards",
                   "review_round_requested": self.evidence_review_requested,
                   "review_draft_ids": self.evidence_draft_ids, "items": citations}
        ranked["evidence_review"] = dynamic["evidence_review"] = details
        trace.update(evidence_review=details, ontology_variant="legal-no-originality-r6",
                     exploration_tool_budget=self.exploration_budget,
                     evidence_tool_calls=sum(c["name"] == "get_evidence" and not c["error"] for c in trace["calls"]))
        return ranked, dynamic, trace


def infer_group(model, group, index, nodes, prompt):
    states = [EvidenceQuery(row, ComparisonSession(index), prompt) for row in group]
    for turn in range(v2.CONFIG["tool_budgets"][NAMESPACE] + 6):
        pending = {}
        for q in states:
            if not q.done:
                pending.setdefault(q.next_tool(), []).append(q)
        if not pending:
            return tuple(zip(*(q.rows(nodes) for q in states), strict=True))
        for tool, subset in pending.items():
            if tool is None:
                for q in subset:
                    if not q.forced and not q.evidence_review_requested:
                        q.messages.append({"role": "user", "content":
                            "Tool use is closed. Output final JSON using retrieved judgments within scope."})
            keys = "|".join(q.row["query_id"] for q in subset)
            print(f"turn={turn} tool={tool} evidence_review={sum(q.evidence_review_requested for q in subset)} {keys}", flush=True)
            outputs = v2.generate(model, subset, base.stable_seed(f"{keys}|{turn}|{tool}"), tool)
            for q, out in zip(subset, outputs, strict=True):
                q.handle(out, tool)
    raise RuntimeError("Exploration and evidence review exceeded the fixed turn budget")


def verify(ranked, dynamic, traces, index, inputs):
    legacy.verify_rows(ranked, dynamic, traces, set(index.cards), set(), inputs)
    view_hash = digest(VIEW / "legal_hybrid_view.json")
    for rank, output, trace in zip(ranked, dynamic, traces, strict=True):
        assert rank["catalogue_hash"] == view_hash
        details = rank["evidence_review"]
        assert details == output["evidence_review"] == trace["evidence_review"]
        assert [e["knowledge_id"] for e in details["items"]] == [e["knowledge_id"] for e in rank["selected_knowledge"]]
        for item in details["items"]:
            call = trace["calls"][item["call_index"]]
            assert call["name"] == "get_evidence" and not call["error"]
            assert item["evidence"] in call["returned"]["evidence"]


def execute():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == PHYSICAL_GPU
    path = OUTPUT
    summary_path = path / "execution_summary.json"
    error_path = path / "execution_errors.jsonl"
    progress = load(summary_path).get("batches", []) if summary_path.exists() else []
    errors = legacy.read_rows(error_path)
    batch_size = min((e["next_batch_size"] for e in errors if e.get("next_batch_size")), default=base.BATCH_SIZE)
    start_time = legacy.utc_now()

    def state(status, **extra):
        saved = legacy.stored(path)[0]
        counts = Counter(r["execution_status"] for r in saved.values())
        save(summary_path, {"status": status, "condition": CONDITION, "namespace": NAMESPACE,
            "ontology_variant": "legal-no-originality-r6", "physical_gpu": PHYSICAL_GPU,
            "expected_queries": EXPECTED, "recorded_queries": len(saved),
            "normal_queries": sum(counts[k] for k in v2.VALID), "execution_status_counts": dict(counts),
            "evidence_linked_queries": sum(bool(r["evidence_review"]["items"]) for r in saved.values()),
            "active_batch_size": batch_size, "batches": progress, "started_at": start_time,
            "updated_at": legacy.utc_now(), **extra})

    def error(kind, **fields):
        errors.append({"at": legacy.utc_now(), "kind": kind, **fields})
        base.atomic_write(error_path, "".join(v2.compact(r) + "\n" for r in errors))

    try:
        v2.bind_runtime()
        frozen = v2.protocol()
        assert frozen == load(v2.FROZEN), "Existing v2 protocol differs from its frozen manifest"
        rows = legacy.input_rows(NAMESPACE, EXPECTED)
        inputs = {r["query_id"]: r for r in rows}
        ontology = load(VIEW / "validation.json")
        assert ontology["variant_id"] == VIEW.name.replace("_", "-")
        for name in ("legal_hybrid_view.json", "legal_evidence_store.json", "legal_selection_catalogue.json"):
            assert digest(VIEW / name) == ontology["artifact_sha256"][name]
        assert digest(VIEW / "session.py") == ontology["additional_source_sha256"][
            str((VIEW / "session.py").relative_to(old.ROOT))]
        with patch.object(base_tools, "VIEW", VIEW):
            index, nodes, excluded = legacy.prepare_index(NAMESPACE)
        assert len(index.cards) == 41 and not index.hubs and not excluded
        assert all(k.startswith("legal:") for k in nodes)
        old.TOOLS = deepcopy(old.TOOLS)
        for tool in old.TOOLS:
            tool["function"]["parameters"]["properties"]["namespace"]["enum"] = [NAMESPACE]
        config = load(legacy.REFERENCE / "run_manifest.json")["frozen_configuration"]
        gpu = old.check_environment(config)
        manifest = {"condition": CONDITION, "namespace": NAMESPACE, "query_count": EXPECTED,
                    "query_order": list(inputs), "input_path": str(legacy.INPUT), "input_sha256": digest(legacy.INPUT),
                    "adapter_path": str(Path(__file__)), "adapter_sha256": digest(Path(__file__)),
                    "legacy_runner_sha256": digest(Path(legacy.__file__)), "model": frozen["model"],
                    "gpu": gpu, "physical_gpu": PHYSICAL_GPU,
                    "environment": config["environment"] | {"cuda_visible_devices": PHYSICAL_GPU},
                    "protocol": frozen, "actual_tools": old.TOOLS, "thinking_mode": True,
                    "maximum_batch_size": base.BATCH_SIZE, "scoped_cards": len(index.cards),
                    "cross_scope_graph_edges_excluded": excluded,
                    "ontology": {"variant": ontology["variant_id"], "path": str(VIEW),
                                 "validation_sha256": digest(VIEW / "validation.json"),
                                 "artifact_sha256": ontology["artifact_sha256"],
                                 "session_sha256": digest(VIEW / "session.py")},
                    "final_evidence_policy": {"instruction": EVIDENCE_NOTICE,
                        "dispatch": "Use model evidence first. Dispatch missing draft IDs via real get_evidence, "
                        "show tool results to model, require evidence for final IDs, preserve outputs and calls.",
                        "excess_budget": "Maximum three deterministic evidence calls beyond the original exploration budget.",
                        "graph": "Original v2 adaptive policy with graph-to-detail follow-up."}}
        manifest_path = path / "run_manifest.json"
        if manifest_path.exists():
            previous = load(manifest_path)
            # The measured free VRAM may vary across legitimate restarts.
            assert {k: v for k, v in previous.items() if k != "gpu"} == {k: v for k, v in manifest.items() if k != "gpu"}
            assert previous["gpu"]["device_map"] == gpu["device_map"]
        else:
            save(manifest_path, manifest)
        if not error_path.exists():
            base.atomic_write(error_path, "")
        ranked, dynamic, traces = legacy.stored(path)
        remaining = [r for r in rows if r["query_id"] not in ranked or ranked[r["query_id"]]["execution_status"] not in v2.VALID]
        verify(ranked.values(), [dynamic[k] for k in ranked], [traces[k] for k in ranked], index, inputs)
        if remaining:
            state("loading_model")
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False, padding_side="left")
            assert tokenizer.chat_template == (legacy.REFERENCE / "prompts/chat_template.jinja").read_text()
            assert tokenizer.convert_tokens_to_ids("</think>") == base.THINK_END
            print(f"{legacy.utc_now()} loading {base.MODEL} on GPU {PHYSICAL_GPU}", flush=True)
            model = old.Engine(tokenizer, gpu["device_map"])
            prompt = v2.PROMPT.read_text(encoding="utf-8")
            state("running")
            print(f"{legacy.utc_now()} model ready, batch size {batch_size}", flush=True)
            retried = set()
            while remaining:
                group = remaining[:batch_size]
                keys = [r["query_id"] for r in group]
                begin = perf_counter()
                try:
                    ranked_rows, output_rows, trace_rows = infer_group(model, group, index, nodes, prompt)
                except RuntimeError as exc:
                    if batch_size <= 1 or not (
                        isinstance(exc, model.torch.OutOfMemoryError) or "CUDA out of memory" in str(exc)
                        or str(exc).startswith("Batch cache and workspace on cuda:")
                    ):
                        raise
                    reduced = max(1, batch_size // 2)
                    error("memory_retry", query_ids=keys, error=str(exc), previous_batch_size=batch_size, next_batch_size=reduced)
                    print(f"{legacy.utc_now()} OOM recovery: batch {batch_size} -> {reduced}", flush=True)
                    batch_size = reduced
                    gc.collect()
                    model.torch.cuda.empty_cache()
                    state("running")
                    continue
                verify(ranked_rows, output_rows, trace_rows, index, inputs)
                v2.save_group(path, FILES, (output_rows, trace_rows, ranked_rows))
                retries = []
                for source, r, t in zip(group, ranked_rows, trace_rows, strict=True):
                    if r["execution_status"] not in v2.VALID or t["tool_error_count"]:
                        error("query_diagnostic", query_id=r["query_id"], status=r["execution_status"],
                              error=r["error_message"], tool_errors=[c["error"] for c in t["calls"] if c["error"]])
                    if r["execution_status"] not in v2.VALID and r["query_id"] not in retried:
                        retried.add(r["query_id"])
                        error("retry_invalid_query", query_id=r["query_id"], previous_result=r, previous_trace=t)
                        retries.append(source)
                entry = {"batch": len(progress)+1, "query_ids": keys, "batch_size": len(group),
                         "configured_batch_size": batch_size, "wall_time_seconds": round(perf_counter()-begin, 3),
                         "saved_at": legacy.utc_now(), "statuses": dict(Counter(r["execution_status"] for r in ranked_rows)),
                         "tool_error_count": sum(t["tool_error_count"] for t in trace_rows),
                         "get_evidence_calls": sum(t["evidence_tool_calls"] for t in trace_rows),
                         "evidence_links": sum(len(r["evidence_review"]["items"]) for r in ranked_rows),
                         "graph_to_card_queries": sum(bool(t["graph_new_card_ids"]) for t in trace_rows)}
                progress.append(entry)
                remaining = remaining[len(group):] + retries
                state("running")
                print(f"{legacy.utc_now()} BATCH_SAVED legal_only_r6 {v2.compact(entry)}", flush=True)
        rows = legacy.stored(path)[0]
        assert len(rows) == EXPECTED
        state("complete" if all(r["execution_status"] in v2.VALID for r in rows.values()) else "complete_with_errors",
              result_sha256={name: digest(path / name) for name in FILES})
    except Exception as exc:
        error("fatal_error", error=str(exc), traceback=traceback.format_exc())
        state("failed", fatal_error=str(exc))
        raise


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute()
