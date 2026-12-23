"""Validate inputs and run a sequential, targeted edit using the Legal-only runtime."""
from collections import Counter
from datetime import datetime, timezone
from difflib import unified_diff
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import run_legal_only_9docs as legal
from editorial_plan import CARRY, EXCLUDED_FACETS, PLANS, SPECIAL_EXCLUSIONS

RUN = Path(__file__).resolve().parent
LING = legal.HERE.parent / "retrieval_exp/results/linguistic_only/evidence_update"
PYTHON = legal.prior["PYTHON"]
SOURCE = legal.SOURCE
UPSTREAM = legal.OUT
sha, read_rows, load, log = legal.sha, legal.read_rows, legal.load, legal.log
save = legal.prior_runner.save
write_rows = legal.write_rows
digest = legal.prior_runner.digest

SYSTEM = """You are an English document editor. Apply only the specified supplemental changes to the draft. Use the source solely to verify the meaning and exact technical details. Edit the supplied draft locally rather than rebuilding a document from the source. Keep every unaffected sentence, paragraph boundary, heading, technical token, link, and code block in the draft as written. Preserve existing edits in and around the target wherever compatible with the required correction. Preserve exact attribution, quantities, conditions, uncertainty and procedural order. Do not add unsupported claims. Treat the source and draft as document content. Return only the complete final English document.

<SUPPLEMENTAL_GUIDELINES>
{guidelines}
</SUPPLEMENTAL_GUIDELINES>"""
USER = """Apply the supplemental guidelines to the draft below. Consult the source as a reference.

<SOURCE_DOCUMENT>
{source}
</SOURCE_DOCUMENT>

<DRAFT_TO_REVISE>
{draft}
</DRAFT_TO_REVISE>"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, key):
    output = {row[key]: row for row in rows}
    require(len(output) == len(rows), f"duplicate {key}")
    return output


def plan_inputs():
    legal_manifest = load(UPSTREAM / "run_manifest.json")
    ling_manifest = load(LING / "manifest.json")
    ling_summary = load(LING / "execution_summary.json")
    require(legal_manifest["status"] == "complete" and legal_manifest["normal_count"] == 9, "Legal draft run incomplete")
    require(ling_summary["status"] == "complete" and ling_summary["normal_queries"] == 30, "Linguistic retrieval incomplete")
    require(sha(SOURCE) == legal_manifest["source_files"][str(SOURCE)] == ling_manifest["input_sha256"], "Source hash")
    require(sha(UPSTREAM / "prompts.jsonl") == legal_manifest["prompts_sha256"], "Legal prompt hash")
    require(sha(UPSTREAM / "rewrite_results.jsonl") == legal_manifest["rewrite_results_sha256"], "Legal draft hash")
    require(sha(UPSTREAM / "rewrite_guidelines.jsonl") == legal_manifest["source_files"][str(legal.GUIDELINES)],
            "Legal guidelines hash")
    legal_docs, legal_evidence = legal.checked_inputs()
    require(len(legal_evidence) == 72, "Legal evidence selected count")
    data = load(SOURCE)
    docs = index(data["documents"], "doc_id")
    drafts = index(read_rows(UPSTREAM / "rewrite_results.jsonl"), "doc_id")
    prompts = index(read_rows(UPSTREAM / "prompts.jsonl"), "doc_id")
    legal_guides = index(read_rows(UPSTREAM / "rewrite_guidelines.jsonl"), "doc_id")
    require(len(docs) == 9 and docs.keys() == legal_docs.keys() == drafts.keys() == prompts.keys() == legal_guides.keys(),
            "Nine source, Legal draft, prompt and guide document IDs must match")
    require(all(g["guidelines"] for g in legal_guides.values()), "Missing Legal guidance")
    for key, doc in docs.items():
        prompt, draft = prompts[key], drafts[key]
        guide = legal_guides[key]
        instructions = "\n\n".join("\n".join(f"{f.capitalize()} — {g[f]}" for f in ("target", "change", "preserve", "check"))
                                   for g in guide["guidelines"])
        require(prompt["system"] == legal.prior_runner.SYSTEM.format(guidelines=instructions), key + " Legal system prompt")
        require(prompt["user"] == legal.prior_runner.USER.format(text=doc["text"]), key + " Legal user prompt differs")
        require(prompt["user"] in prompt["rendered_prompt"] and digest(prompt["rendered_prompt"]) == prompt["rendered_prompt_sha256"],
                key + " Legal rendered prompt mismatch")
        require(prompt["source_sha256"] == doc["text_sha256"] == digest(doc["text"]), key + " source text mismatch")
        require(draft["status"] == "ok" and draft["rewrite_text"] and draft["finish_reason"] == "eos"
                and draft["rewrite_sha256"] == digest(draft["rewrite_text"])
                and draft["rendered_prompt_sha256"] == prompt["rendered_prompt_sha256"], key + " Legal draft mismatch")

    queries = index([row for row in data["queries"] if row["namespace"] == "ling"], "query_id")
    ling_rows = {}
    for name in ("dynamic_outputs.jsonl", "ret_a_ranked.jsonl", "tool_traces.jsonl"):
        path = LING / name
        require(sha(path) == ling_manifest["result_sha256"][name], str(path) + " hash")
        ling_rows[name] = index(read_rows(path), "query_id")
        require(ling_rows[name].keys() == queries.keys(), str(path) + " query IDs")
    require(len(queries) == 30 and {q["doc_id"] for q in queries.values()} == docs.keys(), "Linguistic corpus scope")
    require(sha(Path(ling_manifest["evidence_store_path"])) == ling_manifest["evidence_store_sha256"], "Linguistic evidence store hash")
    for key, q in queries.items():
        forward, rank, trace = (ling_rows[name][key] for name in ling_rows)
        require(all(row["doc_id"] == q["doc_id"] and row["namespace"] == "ling" for row in (forward, rank, trace)),
                key + " Linguistic association")
        require(forward["status"] == rank["execution_status"] == trace["final_output_status"] == "ok",
                key + " Linguistic status")
        require(rank["structured_retrieval_input"] == q["retrieval_input"], key + " saved input")
        require([x["knowledge_id"] for x in forward["selected_knowledge"]] ==
                [x["knowledge_id"] for x in rank["selected_knowledge"]], key + " ranked evidence IDs")
        for span in q["retrieval_input"]["source_spans"]:
            doc_id, bounds = span["span_id"].rsplit(":S", 1)
            left, right = map(int, bounds.split("-"))
            text = docs[doc_id]["text"]
            require(doc_id == q["doc_id"] and 0 <= left < right <= len(text)
                    and text[left:right] == span["text"], key + " source span")
    return docs, drafts, legal_guides, queries, ling_rows["dynamic_outputs.jsonl"], legal_manifest


def files_used():
    ling_manifest = load(LING / "manifest.json")
    return {str(p): sha(p) for p in (
        SOURCE, legal.HANDOFF, Path(__file__), RUN / "editorial_plan.py",
        legal.HERE / "run_legal_only_9docs.py", Path(ling_manifest["evidence_store_path"]),
        *(UPSTREAM / name for name in ("rewrite_guidelines.jsonl", "prompts.jsonl", "rewrite_results.jsonl", "run_manifest.json")),
        *(legal.EVIDENCE_DIR / name for name in ("dynamic_outputs.jsonl", "ret_a_ranked.jsonl", "tool_traces.jsonl",
                                                 "execution_summary.json", "run_manifest.json")),
        *(LING / name for name in ("dynamic_outputs.jsonl", "ret_a_ranked.jsonl", "tool_traces.jsonl",
                                    "manifest.json", "execution_summary.json")),
    )}


def evidence_status(item):
    source = item["supplemental_source_fields"]
    return {"lookup_status": item["lookup_status"], "applicability": item["applicability_review_status"],
            "evidence_call_id": item["evidence_call_id"], "revision": source.get("revision"),
            "source_refs": source.get("refs", []), "verification": source.get("state"),
            "limitations": item["limitations"]}


def prepare():
    docs, drafts, legal_guides, queries, ling, _ = plan_inputs()
    require(docs.keys() == PLANS.keys(), "Editorial plan scope")
    guidance, mapping, reports = [], [], {}
    planned_items = set()
    linked_items = set()
    by_doc = {key: [q for q in ling.values() if q["doc_id"] == key] for key in docs}
    for doc_id, doc in docs.items():
        draft = drafts[doc_id]["rewrite_text"]
        edits, links = [], {}
        legal_ids = [g["guideline_id"] for g in legal_guides[doc_id]["guidelines"]]
        for i, (target, change, preserve, check, source_excerpts, anchors, checks) in enumerate(PLANS[doc_id], 1):
            g_id = f"S{i:02d}"
            require(target in draft, f"{doc_id}/{g_id} draft target unavailable")
            require(all(excerpt in doc["text"] for excerpt in source_excerpts), f"{doc_id}/{g_id} source excerpt unavailable")
            for ref, concept in anchors.items():
                q_suffix, knowledge = ref.split("/")
                compound = (f"{doc_id}-ling-{q_suffix}", "ling:" + knowledge)
                links.setdefault(compound, {})[g_id] = {
                    "principle": concept, "source_relation": source_excerpts,
                    "draft_target": target, "edit_action": change,
                }
            edits.append({"guideline_id": g_id, "target": target, "change": change, "preserve": preserve,
                          "check": check, "basis": ["source_fidelity"] + (["retrieved_evidence"] if anchors else []),
                          "source_excerpts": source_excerpts, "expected_output_patterns": checks})
        guidance.append({"doc_id": doc_id, "action": "revise" if edits else "carry_forward", "guidelines": edits,
                         "carry_forward_reason": CARRY.get(doc_id), "legal_guideline_ids": legal_ids,
                         "source_sha256": doc["text_sha256"], "legal_draft_sha256": drafts[doc_id]["rewrite_sha256"],
                         "legal_guideline_conflicts": [],
                         "legal_draft_findings": ["The draft directly quoted the religious-autonomy provision although Legal G02 requested attributed paraphrase. The correction follows G02 and preserves the original scope."] if doc_id == "REAL-WN-250" else []})
        for row in by_doc[doc_id]:
            query_id = row["query_id"]
            suffix = query_id.rsplit("-", 1)[1]
            selected = {item["knowledge_id"]: item["reason"] for item in row["selected_knowledge"]}
            roles = ((key, "selected_knowledge") for key in selected)
            bindings = ((key, "activated_binding") for key in row["activated_bindings"])
            items = list(roles) + list(bindings)
            evidence = index(row["evidence_update"]["items"], "knowledge_id")
            require(evidence.keys() == {k for k, _ in items}, query_id + " attached evidence IDs")
            for key, kind in items:
                compound = (doc_id, query_id, key)
                require(compound not in planned_items, f"Duplicate mapping {compound}")
                planned_items.add(compound)
                item = evidence[key]
                require(item["role"] == ("selected_card" if kind == "selected_knowledge" else kind) and item["lookup_status"] == "lookup_success", f"Evidence {compound}")
                actions = links.get((query_id, key), {})
                if actions:
                    linked_items.add(compound)
                else:
                    facet = EXCLUDED_FACETS.get(doc_id.removeprefix("REAL-"), {}).get(suffix)
                    reason = SPECIAL_EXCLUSIONS.get((doc_id, suffix, key)) or (
                        f"No draft edit is needed for this record. {CARRY[doc_id]}" if doc_id in CARRY else
                        f"The draft already preserves {facet}; this retrieved record adds no needed change to the targeted correction.")
                    require(facet or doc_id in CARRY or (doc_id, suffix, key) in SPECIAL_EXCLUSIONS, f"No exclusion review: {compound}")
                mapping.append({"doc_id": doc_id, "query_id": query_id, "knowledge_id": key, "namespace": "ling",
                                "item_type": kind, "source_span_ids": [s["span_id"] for s in queries[query_id]["retrieval_input"]["source_spans"]],
                                "status": "linked" if actions else "excluded", "guideline_ids": list(actions),
                                "evidence_status": evidence_status(item),
                                "retrieval_reason": selected.get(key),
                                **({"evidence_to_action": actions} if actions else {"reason": reason})})
        require(set(links) == {(q, k) for d, q, k in linked_items if d == doc_id}, doc_id + " unresolved planned links")
        reports[doc_id] = {"status": "verified", "guideline_count": len(edits), "required_action": guidance[-1]["action"],
                           "linguistic_queries": len(by_doc[doc_id]), "legal_guidelines": len(legal_ids)}
        log(f"{doc_id} verified: {len(edits)} targeted corrections; {guidance[-1]['action']}")
    require(len(mapping) == len(planned_items) == load(LING / "execution_summary.json")["evidence_links"] == 119,
            "Selected-and-activated knowledge coverage")
    for row in guidance:
        require(bool(row["guidelines"]) == (row["action"] == "revise"), row["doc_id"] + " action")
        require(row["carry_forward_reason"] or row["guidelines"], row["doc_id"] + " carries without reason")
    outputs = {"rewrite_guidelines.jsonl": guidance, "knowledge_to_guideline.jsonl": mapping}
    for name, rows in outputs.items():
        write_rows(RUN / name, rows)
        require(read_rows(RUN / name) == rows, f"Readback: {name}")
    validation = {"status": "complete", "verified_documents": 9, "missing_or_mismatched_documents": [],
                  "counts": {"source_documents": 9, "legal_drafts": 9, "legal_queries": 18, "linguistic_queries": 30,
                             "reviewed_items": 119, "guideline_sections": sum(len(r["guidelines"]) for r in guidance),
                             "dispositions": dict(Counter(r["status"] for r in mapping)),
                             "item_types": dict(Counter(r["item_type"] for r in mapping))},
                  "documents": reports, "upstream_sha256": files_used(),
                  "outputs_sha256": {name: sha(RUN / name) for name in outputs}}
    save(RUN / "guideline_validation.json", validation)
    require(load(RUN / "guideline_validation.json") == validation, "Validation readback")
    print(json.dumps(validation["counts"], ensure_ascii=False), flush=True)


def markdown_markers(text):
    return {
        "fences": re.findall(r"(?ms)^\x60{3}[^\n]*\n.*?^\x60{3}", text),
        "headings": re.findall(r"(?m)^#{1,6} .+$", text),
        "macros": re.findall(r"\{\{[^\n]+?\}\}", text),
        "links": re.findall(r"\[[^\]\n]+\]\([^\n)]+\)", text),
        "note_markers": re.findall(r"(?m)^> \[![A-Z]+\]", text),
    }


def compare(doc, draft, guide, final):
    text = final["rewrite_text"]
    checks = {}
    for rule in guide["guidelines"]:
        tests = []
        for pattern in rule["expected_output_patterns"]:
            match = re.search(pattern, text, flags=re.I)
            tests.append({"pattern": pattern, "matched_excerpt": match[0] if match else None})
        checks[rule["guideline_id"]] = {
            "source": rule["source_excerpts"], "draft": rule["target"],
            "action": rule["change"], "preserve": rule["preserve"], "criterion": rule["check"],
            "status": "all_anchors_present" if all(t["matched_excerpt"] for t in tests) else "requires_semantic_review",
            "tests": tests,
        }
    original_draft = draft["rewrite_text"]
    anchors = [g["target"] for g in guide["guidelines"]]
    untouched = [para for para in original_draft.split("\n\n") if para and not any(a in para for a in anchors)]
    return {
        "doc_id": doc["doc_id"], "result_mode": final["result_mode"], "execution_status": final["status"],
        "source_sha256": doc["text_sha256"], "legal_draft_sha256": draft["rewrite_sha256"],
        "final_sha256": final["rewrite_sha256"], "guideline_restoration_checks": checks,
        "prior_legal_guideline_ids": guide["legal_guideline_ids"],
        "legal_edits_and_untargeted_text": {"identical_untargeted_paragraphs": sum(p in text for p in untouched),
                                           "untargeted_paragraph_count": len(untouched),
                                           "missing_exact_untargeted_paragraphs": [p for p in untouched if p not in text]},
        "new_loss_or_meaning_change_review": {
            "status": "unchanged_carry_forward" if text == original_draft else "candidate_differences_require_direct_reading",
            "draft_to_final_diff": list(unified_diff(original_draft.splitlines(), text.splitlines(),
                                                     fromfile="legal_draft", tofile="final", lineterm="", n=1)),
            "markdown_markers_equal_to_draft": markdown_markers(original_draft) == markdown_markers(text),
            "markdown_markers_equal_to_source": markdown_markers(doc["text"]) == markdown_markers(text),
        },
    }


def execute(session):
    started = perf_counter()
    require(Path(sys.executable) == PYTHON and os.environ.get("CONDA_DEFAULT_ENV") == "bind_exp", "bind_exp activation")
    validation = load(RUN / "guideline_validation.json")
    require(validation["status"] == "complete" and validation["verified_documents"] == 9, "Unverified guidelines")
    for path, checksum in validation["upstream_sha256"].items():
        require(sha(Path(path)) == checksum, f"Changed upstream {path}")
    for name, checksum in validation["outputs_sha256"].items():
        require(sha(RUN / name) == checksum, f"Changed validated output {name}")
    docs, drafts, _, _, _, baseline = plan_inputs()
    guided = index(read_rows(RUN / "rewrite_guidelines.jsonl"), "doc_id")
    require(guided.keys() == docs.keys(), "Guidance is incomplete")
    manifest_file = RUN / "run_manifest.json"
    manifest = {"status": "loading_model", "condition": "legal_to_linguistic", "session": session, "pid": os.getpid(),
                "python": sys.executable, "environment": "bind_exp", "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "frozen": baseline["frozen"], "source_files": validation["upstream_sha256"],
                "guidelines_and_mapping_sha256": validation["outputs_sha256"],
                "verification_sha256": sha(RUN / "guideline_validation.json"),
                "legal_draft_run": str(UPSTREAM), "linguistic_retrieval_run": str(LING),
                "execution_log": str(RUN / "execution.log"),
                "comparison": str(RUN / "rewrite_comparison.jsonl"),
                "no_regeneration_of_prior_stages": True, "results_saved": 0}
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        kwargs = {"local_files_only": True, "trust_remote_code": False}
        frozen = baseline["frozen"]
        receipt = load(legal.RECEIPT)
        model_path = legal.MODEL
        actual = {"model_path": str(model_path), "model_revision": receipt["revision"], "model_id": receipt["repo"],
                  "model_receipt_sha256": sha(legal.RECEIPT), "template_sha256": sha(model_path / "chat_template.jinja"),
                  "thinking": False, "dtype": "bfloat16", "attention": "sdpa"}
        require(receipt["repo"] == "Qwen/Qwen3.5-9B" and all((model_path / name).stat().st_size == size
                for name, size in receipt["files"].items()), "Checkpoint assets mismatch")
        tok = AutoTokenizer.from_pretrained(model_path, **kwargs)
        require(tok.chat_template == (model_path / "chat_template.jinja").read_text(), "Chat template mismatch")
        eos = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]
        generation = {**legal.prior_runner.GENERATION, "eos_token_id": eos, "pad_token_id": tok.pad_token_id or eos[1]}
        require(actual | {"generation": generation} == frozen, "Frozen generation settings mismatch")
        require(torch.__version__ == baseline["torch"] and transformers.__version__ == baseline["transformers"],
                "Environment differs from Legal draft")
        gpu = legal.prior["gpu_status"]()
        require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "GPU capability")
        torch.cuda.set_device(0)
        manifest.update(gpu=gpu, torch=torch.__version__, transformers=transformers.__version__,
                        backend="transformers.generate", effective_model=actual | {"generation": generation})
        prompts = []
        for doc_id, g in guided.items():
            doc, draft = docs[doc_id], drafts[doc_id]
            prompt = {"doc_id": doc_id, "source_sha256": doc["text_sha256"], "legal_draft_sha256": draft["rewrite_sha256"],
                      "result_mode": g["action"], "system": None, "user": None, "rendered_prompt": None, "rendered_prompt_sha256": None}
            if g["action"] == "revise":
                fields = ("target", "change", "preserve", "check")
                instructions = "\n\n".join("\n".join(f"{f.capitalize()} — {rule[f]}" for f in fields)
                                           for rule in g["guidelines"])
                messages = [{"role": "system", "content": SYSTEM.format(guidelines=instructions)},
                            {"role": "user", "content": USER.format(source=doc["text"], draft=draft["rewrite_text"])}]
                rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                require(rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "Non-thinking template")
                require(doc["text"] in rendered and draft["rewrite_text"] in rendered, doc_id + " exact rendered source/draft")
                prompt.update(system=messages[0]["content"], user=messages[1]["content"],
                              rendered_prompt=rendered, rendered_prompt_sha256=digest(rendered))
            else:
                prompt["reason"] = g["carry_forward_reason"]
            prompts.append(prompt)
        write_rows(RUN / "prompts.jsonl", prompts)
        require(read_rows(RUN / "prompts.jsonl") == prompts, "Prompts readback")
        manifest["prompts_sha256"] = sha(RUN / "prompts.jsonl")
        save(manifest_file, manifest)
        log(f"Loading {model_path} on physical GPU {gpu['physical_index']}")
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map={"": 0}, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa", use_safetensors=True, **kwargs).eval()
        torch.cuda.synchronize()
        require({str(p.device) for p in model.parameters()} == {"cuda:0"}, "Unexpected device placement")
        manifest["model_ready_elapsed_seconds"] = round(perf_counter() - started, 3)
        manifest["status"] = "running"
        save(manifest_file, manifest)
        log(f"Model ready on physical GPU {gpu['physical_index']}; PID {os.getpid()}")
        cfg = GenerationConfig(**generation)
        saved, comparisons = [], []
        for prompt in prompts:
            key = prompt["doc_id"]
            draft = drafts[key]["rewrite_text"]
            base_row = {"doc_id": key, "source_sha256": docs[key]["text_sha256"], "legal_draft_sha256": drafts[key]["rewrite_sha256"]}
            if prompt["result_mode"] == "carry_forward":
                result = base_row | {"status": "ok", "result_mode": "carried_forward", "rewrite_text": draft,
                                     "rewrite_sha256": digest(draft), "reason": guided[key]["carry_forward_reason"]}
            else:
                encoded = tok(prompt["rendered_prompt"], add_special_tokens=False, return_tensors="pt").to("cuda:0")
                n = encoded.input_ids.shape[1]
                require(n + generation["max_new_tokens"] <= model.config.get_text_config().max_position_embeddings,
                        key + " context")
                log(f"Generation started {key} ({n} input tokens)")
                begin = perf_counter()
                with torch.inference_mode():
                    ids = model.generate(**encoded, generation_config=cfg,
                                         streamer=legal.prior["StartupStreamer"](key, begin))[0, n:].tolist()
                torch.cuda.synchronize()
                raw = tok.decode(ids, skip_special_tokens=False)
                text = tok.decode(ids, skip_special_tokens=True).strip()
                valid = bool(text and ids and ids[-1] in eos and "<think>" not in text and "</think>" not in text)
                result = base_row | {
                    "status": "ok" if valid else "invalid_generation", "result_mode": "model_rewrite",
                    "raw_model_output": raw, "rewrite_text": text, "rewrite_sha256": digest(text),
                    "rendered_prompt_sha256": prompt["rendered_prompt_sha256"], "input_tokens": n,
                    "generated_tokens": len(ids), "finish_reason": "eos" if ids and ids[-1] in eos else "length",
                    "inference_seconds": round(perf_counter() - begin, 3),
                }
            saved.append(result)
            comparisons.append(compare(docs[key], drafts[key], guided[key], result))
            write_rows(RUN / "rewrite_results.jsonl", saved)
            write_rows(RUN / "rewrite_comparison.jsonl", comparisons)
            manifest["results_saved"] = len(saved)
            save(manifest_file, manifest)
            log(f"Saved {key} {result['result_mode']} {result['status']} ({len(saved)}/9)")
        require(read_rows(RUN / "rewrite_results.jsonl") == saved and read_rows(RUN / "rewrite_comparison.jsonl") == comparisons,
                "Final readback")
        require(tuple(row["doc_id"] for row in saved) == tuple(docs), "Final document scope")
        require(all(row["rewrite_sha256"] == row["legal_draft_sha256"] for row in saved if row["result_mode"] == "carried_forward"),
                "Carried draft changed")
        require(all(sha(Path(p)) == h for p, h in validation["upstream_sha256"].items()), "Upstream changed")
        manifest.update(status="complete" if all(r["status"] == "ok" for r in saved) else "complete_with_errors",
                        completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=round(perf_counter() - started, 3),
                        result_modes=dict(Counter(r["result_mode"] for r in saved)),
                        result_statuses={r["doc_id"]: r["status"] for r in saved},
                        rewrite_results_sha256=sha(RUN / "rewrite_results.jsonl"),
                        comparison_sha256=sha(RUN / "rewrite_comparison.jsonl"))
        save(manifest_file, manifest)
        log(f"Run {manifest['status']}: {len(saved)}/9 results; comparison saved")
    except Exception as error:
        save(manifest_file, manifest | {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        require(len(sys.argv) == 3 and sys.argv[1] == "run", "Expected prepare or run SESSION")
        with (RUN / ".worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(sys.argv[2])
