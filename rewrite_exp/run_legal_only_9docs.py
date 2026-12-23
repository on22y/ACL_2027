"""Validate r6 legal-only evidence and run the established Qwen rewrite setup."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import run_pilot_150_r3 as prior_runner

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/legal_only_rewrite_9docs"
SOURCE = prior_runner.INPUT
HANDOFF = HERE / "rewrite_Guideline/REWRITE_GUIDELINE_FORMAT_HANDOFF.md"
EVIDENCE_DIR = prior_runner.RETRIEVAL / "legal_only/r6/final_recovery"
EVIDENCE = EVIDENCE_DIR / "dynamic_outputs.jsonl"
SUMMARY = EVIDENCE_DIR / "execution_summary.json"
GUIDELINES = OUT / "rewrite_guidelines.jsonl"
MAPPING = OUT / "knowledge_to_guideline.jsonl"
PROMPTS = OUT / "prompts.jsonl"
RESULTS = OUT / "rewrite_results.jsonl"
BASELINE = HERE / "results/linguistic_only_rewrite_9docs/run_manifest.json"
MODEL, RECEIPT = prior_runner.MODEL, prior_runner.RECEIPT
load, sha, read_rows, log = prior_runner.load, prior_runner.sha, prior_runner.read_rows, prior_runner.log
prior = prior_runner.prior


def write_rows(path, rows):
    prior_runner.put(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def checked_inputs():
    source = load(SOURCE)
    docs = {d["doc_id"]: d for d in source["documents"]}
    assert len(docs) == len(source["documents"]) == 9
    assert set(docs) == {f"REAL-{domain}-{n}" for domain in ("WN", "WH", "MDN") for n in (150, 200, 250)}
    assert all(prior_runner.digest(d["text"]) == d["text_sha256"] for d in docs.values())
    queries = {q["query_id"]: q for q in source["queries"] if q["namespace"] == "legal"}
    assert len(queries) == 18 and Counter(q["doc_id"] for q in queries.values()) == dict.fromkeys(docs, 2)
    summary = load(SUMMARY)
    assert summary["status"] == "complete" and summary["execution_status_counts"] == {"ok": 18}
    assert summary["recovered_ids"] == ["REAL-WH-250-legal-I01"]
    files = (EVIDENCE, EVIDENCE_DIR / "ret_a_ranked.jsonl", EVIDENCE_DIR / "tool_traces.jsonl")
    result_sets = []
    for path in files:
        assert sha(path) == summary["result_sha256"][path.name]
        rows = read_rows(path)
        assert len(rows) == len(queries) and {r["query_id"] for r in rows} == set(queries)
        result_sets.append({r["query_id"]: r for r in rows})
    dynamic, ranked, traces = result_sets
    expected = {}
    for query_id, q in queries.items():
        d, r, t = dynamic[query_id], ranked[query_id], traces[query_id]
        payload = q["retrieval_input"]
        assert payload == r["structured_retrieval_input"] and payload["namespace"] == "legal"
        assert all(row["namespace"] == "legal" and row["doc_id"] == q["doc_id"] for row in (d, r, t))
        assert d["status"] == r["execution_status"] == t["final_output_status"] == "ok"
        assert t["ontology_variant"] == "legal-no-originality-r6" and not d["activated_bindings"]
        ids = [card["knowledge_id"] for card in r["selected_knowledge"]]
        assert ids == [card["knowledge_id"] for card in d["selected_knowledge"]]
        assert set(ids) == set(t["final_selected_ids"])
        assert d["evidence_review"] == r["evidence_review"] == t["evidence_review"]
        assert [item["knowledge_id"] for item in d["evidence_review"]["items"]] == ids
        span_ids = []
        for span in payload["source_spans"]:
            key, start, end = re.fullmatch(r"(REAL-[\w-]+):S(\d+)-(\d+)", span["span_id"]).groups()
            assert key == q["doc_id"] and docs[key]["text"][int(start):int(end)] == span["text"]
            span_ids.append(span["span_id"])
        for card, item in zip(r["selected_knowledge"], d["evidence_review"]["items"], strict=True):
            key = card["knowledge_id"]
            evidence = item["evidence"]
            call = t["calls"][item["call_index"]]
            assert key.startswith("legal:J") and key == evidence["id"]
            assert call["name"] == "get_evidence" and not call["error"] and evidence in call["returned"]["evidence"]
            assert key in t["retrieved_card_ids"] and not card["runtime_eligible"] and not card["direct_delivery"]
            origins = []
            if key in t["graph_new_card_ids"]:
                for n, step in enumerate(t["calls"][:item["call_index"]]):
                    if step["name"] == "get_neighbors" and not step["error"]:
                        origins.extend({"call_index": n, "from_id": edge["from_id"], "to_id": key,
                                        "relations": edge["relations"]} for edge in step["returned"]["neighbors"]
                                       if edge["target_id"] == key)
                assert origins
            compound = (q["doc_id"], query_id, key)
            assert compound not in expected
            expected[compound] = (span_ids, card, item, origins)
    return docs, expected


def evidence_status(card, item):
    e = item["evidence"]
    v = card["verification_status"]
    return {
        "lookup_status": "success", "evidence_call_index": item["call_index"],
        "verification_tier": e["verification"].get("verification_tier", e["flags"].get("verification_tier")),
        "primary_comparison": v["primary_comparison"], "ontology_alignment": v["ontology_alignment"],
        "expert_review": v["expert_review"], "applicability": card["applicability"],
        "runtime_eligible": card["runtime_eligible"], "direct_delivery": card["direct_delivery"],
    }


def verified_inputs():
    docs, expected = checked_inputs()
    guided, mapping = read_rows(GUIDELINES), read_rows(MAPPING)
    assert len(guided) == len(docs) and {r["doc_id"] for r in guided} == docs.keys()
    gids = {}
    for r in guided:
        assert r["guidelines"]
        for g in r["guidelines"]:
            assert set(g) == {"guideline_id", "target", "change", "preserve", "check", "basis"}
            key = (r["doc_id"], g["guideline_id"])
            assert key not in gids and all(g[n] for n in ("target", "change", "preserve", "check"))
            assert g["basis"] and set(g["basis"]) <= {"retrieved_evidence", "source_fidelity"}
            gids[key] = g
    seen, linked_guides = set(), set()
    for row in mapping:
        key = tuple(row[field] for field in ("doc_id", "query_id", "knowledge_id"))
        assert key not in seen and row["namespace"] == "legal" and row["item_type"] == "selected_knowledge"
        seen.add(key)
        spans, card, item, origins = expected[key]
        assert row["source_span_ids"] == spans and row["evidence_status"] == evidence_status(card, item)
        assert row["graph_provenance"] == origins
        assert row["revision"] == card["revision"]
        ids = row["guideline_ids"]
        assert len(ids) == len(set(ids))
        if row["status"] == "linked":
            assert ids and set(ids) == set(row["evidence_to_action"])
            claims = {c["claim_id"] for c in item["evidence"]["claims"]}
            for gid in ids:
                guide = gids[(row["doc_id"], gid)]
                action = row["evidence_to_action"][gid]
                assert action["claim_ids"] and set(action["claim_ids"]) <= claims
                assert action["principle"] and action["source_relation"] and action["edit_action"] == guide["change"]
                linked_guides.add((row["doc_id"], gid))
        else:
            assert row["status"] == "excluded" and not ids and row["reason"]
    assert seen == expected.keys()
    assert linked_guides == {key for key, g in gids.items() if "retrieved_evidence" in g["basis"]}
    print(f"INPUT_VERIFIED documents={len(docs)} queries=18 bindings=0 mappings={dict(Counter(r['status'] for r in mapping))}",
          flush=True)
    return docs, guided


def run(session):
    assert os.environ["CONDA_DEFAULT_ENV"] == "bind_exp" and Path(sys.executable) == prior["PYTHON"]
    docs, guided = verified_inputs()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    kwargs = {"local_files_only": True, "trust_remote_code": False}
    receipt = load(RECEIPT)
    assert receipt["repo"] == "Qwen/Qwen3.5-9B"
    assert all((MODEL / f).stat().st_size == n for f, n in receipt["files"].items())
    tok = AutoTokenizer.from_pretrained(MODEL, **kwargs)
    assert tok.chat_template == (MODEL / "chat_template.jinja").read_text()
    eos = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]
    generation = {**prior_runner.GENERATION, "eos_token_id": eos, "pad_token_id": tok.pad_token_id or eos[1]}
    frozen = dict(model_path=str(MODEL), model_revision=receipt["revision"], model_id=receipt["repo"],
                  model_receipt_sha256=sha(RECEIPT), template_sha256=sha(MODEL / "chat_template.jinja"),
                  generation=generation, thinking=False, dtype="bfloat16", attention="sdpa")
    reference = load(BASELINE)["frozen"]
    assert all(reference[k] == v for k,v in frozen.items())
    prompts = []
    for doc in guided:
        fields = ("target", "change", "preserve", "check")
        instructions = "\n\n".join(
            "\n".join(f"{f.capitalize()} — {g[f]}" for f in fields) for g in doc["guidelines"])
        doc_id = doc["doc_id"]
        source = docs[doc_id]["text"]
        messages = [{"role":"system", "content":prior_runner.SYSTEM.format(guidelines=instructions)},
                    {"role":"user", "content":prior_runner.USER.format(text=source)}]
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert "<goal>" not in messages[0]["content"] and "legal:" not in messages[0]["content"] and source in rendered
        prompts.append({"doc_id":doc_id,"system":messages[0]["content"],"user":messages[1]["content"],
                        "source_sha256":docs[doc_id]["text_sha256"],"rendered_prompt":rendered,
                        "rendered_prompt_sha256":prior_runner.digest(rendered)})
    if PROMPTS.exists():
        assert read_rows(PROMPTS) == prompts
    else:
        write_rows(PROMPTS,prompts)
    saved = {r["doc_id"]: r for r in read_rows(RESULTS)} if RESULTS.exists() else {}
    assert set(saved) <= set(docs)
    for row in prompts:
        if row["doc_id"] in saved:
            kept = saved[row["doc_id"]]
            assert kept["status"] == "ok" and kept["rendered_prompt_sha256"] == row["rendered_prompt_sha256"]
            assert prior_runner.digest(kept["rewrite_text"]) == kept["rewrite_sha256"]

    mpath = OUT / "run_manifest.json"
    previous = load(mpath) if mpath.exists() else {}
    gpu = prior["gpu_status"]()
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    manifest = dict(condition="legal_only", ontology_variant="legal-no-originality-r6", frozen=frozen, session=session, pid=os.getpid(), gpu=gpu,
                    environment="bind_exp", torch=torch.__version__, transformers=transformers.__version__,
                    backend="transformers.generate", authorship={"guidelines":"Codex","rewrite":"Qwen/Qwen3.5-9B"},
                    input_document_count=9, input_query_count=18, knowledge_mapping_count=len(read_rows(MAPPING)),
                    activated_binding_count=0,
                    source_files={str(p): sha(p) for p in (SOURCE,HANDOFF,EVIDENCE,SUMMARY,GUIDELINES,MAPPING,
                        EVIDENCE_DIR/"ret_a_ranked.jsonl", EVIDENCE_DIR/"tool_traces.jsonl",BASELINE,Path(__file__))},
                    prompts_sha256=sha(PROMPTS), status="loading_model", normal_count=len(saved),
                    retry_events=previous.get("retry_events", []), execution_log=str(OUT/"execution.log"))
    if previous:
        assert all(previous[k] == manifest[k] for k in ("frozen","source_files","prompts_sha256"))
    prior_runner.save(mpath, manifest)
    cfg = GenerationConfig(**generation)
    try:
        if len(saved) < 9:
            log(f"Loading {MODEL} on physical GPU {gpu['physical_index']}")
            model = AutoModelForCausalLM.from_pretrained(MODEL,device_map={"":0},dtype=torch.bfloat16,
                        attn_implementation="sdpa",use_safetensors=True,**kwargs).eval()
            assert {str(p.device) for p in model.parameters()} == {"cuda:0"}
            manifest["status"] = "running"
            prior_runner.save(mpath, manifest)
            for prompt in prompts:
                k = prompt["doc_id"]
                if k in saved:
                    continue
                for attempt in (1,2):
                    raw = None
                    try:
                        enc = tok(prompt["rendered_prompt"],add_special_tokens=False,return_tensors="pt").to("cuda:0")
                        n = enc.input_ids.shape[1]
                        assert n + generation["max_new_tokens"] <= model.config.get_text_config().max_position_embeddings
                        start = perf_counter()
                        with torch.inference_mode():
                            ids = model.generate(**enc,generation_config=cfg,
                                      streamer=prior["StartupStreamer"](k,start))[0,n:].tolist()
                        raw = tok.decode(ids,skip_special_tokens=False)
                        text = tok.decode(ids,skip_special_tokens=True).strip()
                        if not text or not ids or ids[-1] not in eos or "<think>" in text or "</think>" in text:
                            raise ValueError("Output empty, incomplete or contains a thinking block")
                    except (RuntimeError,ValueError) as exc:
                        manifest["retry_events"].append({"doc_id":k,"attempt":attempt,"error":str(exc),"raw_model_output":raw})
                        prior_runner.save(mpath,manifest)
                        log(f"{k} attempt {attempt} failed: {exc}")
                        if attempt == 2:
                            raise
                        torch.cuda.empty_cache()
                        continue
                    saved[k] = dict(doc_id=k,status="ok",raw_model_output=raw,rewrite_text=text,
                        rewrite_sha256=prior_runner.digest(text),rendered_prompt_sha256=prompt["rendered_prompt_sha256"],
                        attempt=attempt,input_tokens=n,generated_tokens=len(ids),finish_reason="eos",
                        inference_seconds=round(perf_counter()-start,3))
                    write_rows(RESULTS,saved.values())
                    manifest["normal_count"]=len(saved)
                    prior_runner.save(mpath,manifest)
                    log(f"Saved {k} ({len(saved)}/9)")
                    break
        assert saved.keys() == docs.keys()
        manifest.update(status="complete",rewrite_results_sha256=sha(RESULTS))
        prior_runner.save(mpath,manifest)
        log("Complete legal_only r6 9/9")
    except Exception as exc:
        manifest.update(status="failed",error=str(exc))
        prior_runner.save(mpath,manifest)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verified_inputs()
    else:
        with (OUT/".worker.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.session)
