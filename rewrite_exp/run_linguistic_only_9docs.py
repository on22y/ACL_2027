"""Verify the authored linguistic instructions and run the established Qwen rewrite configuration."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

import run_pilot_150_r3 as prior_runner

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/linguistic_only_rewrite_9docs"
SOURCE = prior_runner.INPUT
HANDOFF = HERE / "rewrite_Guideline/REWRITE_GUIDELINE_FORMAT_HANDOFF.md"
EVIDENCE_DIR = prior_runner.RETRIEVAL / "linguistic_only/evidence_update"
EVIDENCE = EVIDENCE_DIR / "dynamic_outputs.jsonl"
GUIDELINES = OUT / "rewrite_guidelines.jsonl"
MAPPING = OUT / "knowledge_to_guideline.jsonl"
PROMPTS = OUT / "prompts.jsonl"
RESULTS = OUT / "rewrite_results.jsonl"
BASELINE = HERE / "results/pilot_150_r3/linguistic_only/run_manifest.json"
MODEL, RECEIPT = prior_runner.MODEL, prior_runner.RECEIPT
load, sha, read_rows, log = prior_runner.load, prior_runner.sha, prior_runner.read_rows, prior_runner.log
prior = prior_runner.prior


def write_rows(path, rows):
    prior_runner.put(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def verified_inputs():
    source = load(SOURCE)
    docs = {d["doc_id"]: d for d in source["documents"]}
    queries = {r["query_id"]: r for r in source["queries"] if r["namespace"] == "ling"}
    evidence = read_rows(EVIDENCE)
    guided = read_rows(GUIDELINES)
    mapping = read_rows(MAPPING)
    assert len(docs) == len(source["documents"]) == len(guided) == 9
    assert len(queries) == len(evidence) == 30 and queries.keys() == {r["query_id"] for r in evidence}
    assert docs.keys() == {r["doc_id"] for r in guided}
    assert all(prior_runner.digest(d["text"]) == d["text_sha256"] for d in docs.values())
    gids = {}
    for row in guided:
        for g in row["guidelines"]:
            assert set(g) == {"guideline_id", "target", "change", "preserve", "check", "basis"}
            key = (row["doc_id"], g["guideline_id"])
            assert key not in gids and all(g[k] for k in ("target", "change", "preserve", "check"))
            assert g["basis"] and set(g["basis"]) <= {"retrieved_evidence", "source_fidelity"}
            gids[key] = g
    expected = {}
    for result in evidence:
        query = queries[result["query_id"]]
        assert result["doc_id"] == query["doc_id"] and result["status"] == "ok" and result["namespace"] == "ling"
        if result["query_id"] in ("REAL-WN-250-ling-I05", "REAL-WN-250-ling-I06"):
            assert result["evidence_update"]["recovered_final_selection"]
        items = {i["knowledge_id"]: i for i in result["evidence_update"]["items"]}
        for kind, ids in (("selected_knowledge", [i["knowledge_id"] for i in result["selected_knowledge"]]),
                          ("activated_binding", result["activated_bindings"])):
            for k in ids:
                key = (result["doc_id"], result["query_id"], k)
                assert key not in expected and k.startswith("ling:")
                expected[key] = (kind, query["retrieval_input"]["source_spans"], items[k])
    assert len(expected) == len(mapping) == 119
    seen, linked_guides = set(), set()
    for row in mapping:
        key = tuple(row[field] for field in ("doc_id", "query_id", "knowledge_id"))
        assert key not in seen and row["namespace"] == "ling"
        seen.add(key)
        kind, spans, item = expected[key]
        assert row["item_type"] == kind and row["source_span_ids"] == [x["span_id"] for x in spans]
        for field in ("lookup_status","applicability_review_status","evidence_call_id"):
            assert row["evidence_status"][field] == item[field]
        linked = row["guideline_ids"]
        assert len(linked) == len(set(linked))
        if row["status"] == "linked":
            assert linked and set(linked) == set(row["evidence_to_action"])
            for gid in linked:
                guide = gids[(row["doc_id"],gid)]
                data = row["evidence_to_action"][gid]
                assert set(data) == {"principle","source_relation","edit_action"} and all(data.values())
                assert data["edit_action"] == guide["change"]
                linked_guides.add((row["doc_id"],gid))
        else:
            assert row["status"] == "excluded" and not linked and row["reason"]
    assert seen == expected.keys()
    assert linked_guides == {key for key,g in gids.items() if "retrieved_evidence" in g["basis"]}
    print(f"INPUT_VERIFIED documents={len(docs)} queries={len(queries)} mappings={dict(Counter(r['status'] for r in mapping))}", flush=True)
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
        assert "<goal>" not in messages[0]["content"] and "ling:" not in messages[0]["content"] and source in rendered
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
    manifest = dict(condition="linguistic_only", frozen=frozen, session=session, pid=os.getpid(), gpu=gpu,
                    environment="bind_exp", torch=torch.__version__, transformers=transformers.__version__,
                    backend="transformers.generate", authorship={"guidelines":"Codex","rewrite":"Qwen/Qwen3.5-9B"},
                    input_document_count=9, input_query_count=30, knowledge_mapping_count=119,
                    source_files={str(p): sha(p) for p in (SOURCE,HANDOFF,EVIDENCE,GUIDELINES,MAPPING,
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
        log("Complete linguistic_only 9/9")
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
