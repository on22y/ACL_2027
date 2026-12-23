"""Generate one source-first Qwen rewrite for each validated integrated guide."""
from datetime import datetime, timezone
from difflib import unified_diff
from pathlib import Path
from time import perf_counter
import fcntl
import os
import re
import sys

from build_guidelines import RUN, SOURCE, checks, ensure, legal, load, read_rows, save, sha, write_rows

log, digest = legal.log, legal.prior_runner.digest
PYTHON = legal.prior["PYTHON"]


def structural_tokens(text):
    return {
        "headings": re.findall(r"(?m)^#{1,6} .+$", text),
        "macros": re.findall(r"\{\{[^\n]+?\}\}", text),
        "links": re.findall(r"\[[^\]\n]+\]\([^\n)]+\)", text),
        "fenced_code": re.findall(r"(?ms)^\x60{3}[^\n]*\n.*?^\x60{3}", text),
        "admonitions": re.findall(r"(?m)^> \[![A-Z]+\]", text),
    }


def review(source, result, guide):
    text, original = result["rewrite_text"], source["text"]
    original_structure, final_structure = map(structural_tokens, (original, text))
    fidelity = {}
    for rule in guide["guidelines"]:
        key = rule["guideline_id"]
        pattern = guide["verification_patterns"][key]
        match = re.search(pattern, text, re.I)
        excerpt = text[max(0, match.start()-70):min(len(text),match.end()+70)].strip() if match else None
        fidelity[key] = {"target": rule["target"], "preserve": rule["preserve"], "check": rule["check"],
                         "pattern": pattern, "output_excerpt": excerpt,
                         "status": "anchor_present_requires_full_semantic_reading" if match else "anchor_unconfirmed"}
    return {
        "doc_id": source["doc_id"], "result_status": result["status"], "source_sha256": source["text_sha256"],
        "output_sha256": result["rewrite_sha256"],
        "semantic_fidelity": {"status": "comparison_candidates_saved", "guideline_checks": fidelity},
        "readability_and_structure": {
            "source_paragraphs": len(re.split(r"\n\s*\n", original.strip())),
            "output_paragraphs": len(re.split(r"\n\s*\n", text.strip())),
            "markdown_unchanged": {k: final_structure[k] == v for k,v in original_structure.items()},
            "assessment": "Automated structure comparison; readability requires direct reading.",
        },
        "rephrasing_scope": {"source_chars": len(original), "output_chars": len(text),
                            "source_to_output_diff": list(unified_diff(original.splitlines(), text.splitlines(),
                                                                      fromfile="source", tofile="output", lineterm="", n=1))},
    }


def execute(session):
    started = perf_counter()
    guide_check = load(RUN / "guideline_validation.json")
    manifest = {"status": "preflight", "condition": "parallel_legal_r6_linguistic", "pid": os.getpid(), "session": session,
                "python": sys.executable, "environment": "bind_exp", "results_saved": 0,
                "log": str(RUN / "execution.log")}
    mpath = RUN / "run_manifest.json"
    save(mpath, manifest)
    try:
        ensure(Path(sys.executable) == PYTHON and os.environ.get("CONDA_DEFAULT_ENV") == "bind_exp", "bind_exp required")
        gate = checks()
        ensure(guide_check["status"] == "complete" and guide_check["documents"] == 9 and guide_check["mapped_rows"] == 205,
               "Guideline gate failed")
        ensure(sha(RUN / "evidence_validation.json") == guide_check["evidence_validation_sha256"], "Evidence gate changed")
        for name, checksum in guide_check["output_hashes"].items():
            ensure(sha(RUN / name) == checksum, f"Validated guideline artifact changed {name}")
        references = [legal.OUT / "run_manifest.json", legal.BASELINE]
        baseline, ling_baseline = map(load, references)
        frozen = baseline["frozen"]
        ensure(frozen == ling_baseline["frozen"] and baseline["status"] == ling_baseline["status"] == "complete",
               "Single-namespace reference settings differ")

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        ensure(torch.__version__ == baseline["torch"] and transformers.__version__ == baseline["transformers"],
               "Package versions differ from reference")
        receipt = load(legal.RECEIPT)
        model_path = legal.MODEL
        ensure(all((model_path / name).stat().st_size == size for name,size in receipt["files"].items()), "Checkpoint assets")
        kwargs = {"local_files_only": True, "trust_remote_code": False}
        tok = AutoTokenizer.from_pretrained(model_path, **kwargs)
        ensure(tok.chat_template == (model_path / "chat_template.jinja").read_text(), "Official template changed")
        eos = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]
        generation = {**legal.prior_runner.GENERATION, "eos_token_id": eos, "pad_token_id": tok.pad_token_id or eos[1]}
        effective = {"model_path": str(model_path), "model_revision": receipt["revision"], "model_id": receipt["repo"],
                     "model_receipt_sha256": sha(legal.RECEIPT), "template_sha256": sha(model_path / "chat_template.jinja"),
                     "generation": generation, "thinking": False, "dtype": "bfloat16", "attention": "sdpa"}
        ensure(effective == frozen, "Effective runtime configuration differs")
        docs = {row["doc_id"]: row for row in load(SOURCE)["documents"]}
        guidelines = {row["doc_id"]: row for row in read_rows(RUN / "rewrite_guidelines.jsonl")}
        ensure(len(docs) == 9 and docs.keys() == guidelines.keys(), "Document prompt scope")
        baseline_prompts = {r["doc_id"]: r for r in read_rows(legal.OUT / "prompts.jsonl")}
        ensure(sha(legal.OUT / "prompts.jsonl") == baseline["prompts_sha256"], "Reference prompts hash")
        prompts = []
        for key, doc in docs.items():
            guide = guidelines[key]
            ensure(digest(doc["text"]) == guide["source_sha256"] == doc["text_sha256"], key + " source hash")
            instructions = "\n\n".join(
                "\n".join(f"{field.capitalize()} — {g[field]}" for field in ("target", "change", "preserve", "check"))
                for g in guide["guidelines"])
            messages = [{"role": "system", "content": legal.prior_runner.SYSTEM.format(guidelines=instructions)},
                        {"role": "user", "content": legal.prior_runner.USER.format(text=doc["text"])}]
            ensure(messages[1]["content"] == baseline_prompts[key]["user"], key + " original user prompt")
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ensure(rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), key + " non-thinking")
            prompts.append({"doc_id": key, "messages": messages, "rendered_prompt": rendered,
                            "rendered_prompt_sha256": digest(rendered), "source_sha256": doc["text_sha256"]})
        write_rows(RUN / "prompts.jsonl", prompts)
        ensure(read_rows(RUN / "prompts.jsonl") == prompts, "Prompts readback")
        gpu = legal.prior["gpu_status"]()
        ensure(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "GPU capability")
        torch.cuda.set_device(0)
        manifest.update(status="loading_model", gpu=gpu, frozen=effective, torch=torch.__version__,
                        transformers=transformers.__version__, backend="transformers.generate",
                        input_documents=9, input_queries=48, rewriting_input="original_source_only",
                        previous_run_manifests={str(p):sha(p) for p in references},
                        input_and_artifact_sha256=gate["input_and_artifact_sha256"],
                        evidence_validation_sha256=sha(RUN / "evidence_validation.json"),
                        guideline_validation_sha256=sha(RUN / "guideline_validation.json"),
                        guidelines_and_mapping_sha256=guide_check["output_hashes"],
                        prompts_sha256=sha(RUN / "prompts.jsonl"), runner_sha256=sha(Path(__file__)))
        save(mpath, manifest)
        log(f"Loading {model_path} on physical GPU {gpu['physical_index']}")
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map={"": 0}, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa", use_safetensors=True, **kwargs).eval()
        torch.cuda.synchronize()
        ensure({str(p.device) for p in model.parameters()} == {"cuda:0"}, "Unexpected GPU placement")
        manifest.update(status="running", model_ready_elapsed_seconds=round(perf_counter()-started, 3))
        save(mpath, manifest)
        log(f"Model ready on physical GPU {gpu['physical_index']}; PID {os.getpid()}")
        cfg = GenerationConfig(**generation)
        results, comparisons = [], []
        for prompt in prompts:
            key = prompt["doc_id"]
            encoded = tok(prompt["rendered_prompt"], add_special_tokens=False, return_tensors="pt").to("cuda:0")
            n = encoded.input_ids.shape[1]
            ensure(n + generation["max_new_tokens"] <= model.config.get_text_config().max_position_embeddings, key+" context")
            begin = perf_counter()
            log(f"Generation started {key} ({n} input tokens)")
            with torch.inference_mode():
                ids = model.generate(**encoded, generation_config=cfg,
                                     streamer=legal.prior["StartupStreamer"](key, begin))[0,n:].tolist()
            torch.cuda.synchronize()
            raw = tok.decode(ids, skip_special_tokens=False)
            text = tok.decode(ids, skip_special_tokens=True).strip()
            finished = bool(ids and ids[-1] in eos)
            valid = finished and bool(text) and "<think>" not in text and "</think>" not in text
            row = {"doc_id": key, "status": "ok" if valid else "invalid_generation", "raw_model_output": raw,
                   "rewrite_text": text, "rewrite_sha256": digest(text), "source_sha256": prompt["source_sha256"],
                   "rendered_prompt_sha256": prompt["rendered_prompt_sha256"], "input_tokens": n, "generated_tokens": len(ids),
                   "finish_reason": "eos" if finished else "length", "inference_seconds": round(perf_counter()-begin, 3)}
            results.append(row)
            comparisons.append(review(docs[key], row, guidelines[key]))
            write_rows(RUN / "rewrite_results.jsonl", results)
            write_rows(RUN / "rewrite_review.jsonl", comparisons)
            manifest["results_saved"] = len(results)
            save(mpath, manifest)
            log(f"Saved {key} {row['status']} ({len(results)}/9)")
        ensure(read_rows(RUN / "rewrite_results.jsonl") == results and read_rows(RUN / "rewrite_review.jsonl") == comparisons,
               "Output readback")
        ensure(tuple(r["doc_id"] for r in results) == tuple(docs), "Final output IDs")
        checks()
        manifest.update(status="complete" if all(r["status"] == "ok" for r in results) else "complete_with_errors",
                        completed_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=round(perf_counter()-started, 3),
                        document_statuses={r["doc_id"]:r["status"] for r in results},
                        results_sha256=sha(RUN / "rewrite_results.jsonl"), comparison_sha256=sha(RUN / "rewrite_review.jsonl"))
        save(mpath, manifest)
        log(f"Run {manifest['status']}: nine raw results and comparisons saved")
    except Exception as exc:
        save(mpath, manifest | {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    with (RUN / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(sys.argv[1])
