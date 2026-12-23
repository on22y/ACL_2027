"""Run one local, non-thinking Qwen3.5-9B rewrite per verified document."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter

RUN = Path(__file__).resolve().parent
PROJECT = RUN.parents[2]
SOURCE = PROJECT / "retrieval_input_query/input_query.json"
GUIDELINES = RUN / "rewrite_guidelines.jsonl"
VERIFICATION = RUN / "guideline_validation.json"
RETRIEVAL = RUN.parent / "dynamic_v2_parallel_r1_evidence_enriched/guideline_inputs.jsonl"
MODEL = Path("/home/janguk/mcr/models/Qwen3.5-9B")
MODEL_RECEIPT = Path("/home/janguk/mcr/agent/qwen_backbone_20261217/Qwen3.5-9B_manifest.json")
PYTHON = Path("/home/janguk/.conda/envs/bind_exp/bin/python")
IDS = ("REAL-WN-150", "REAL-WH-150", "REAL-MDN-150")
SYSTEM = (
    "You are an English document editor. Apply the document-specific rewrite guidelines below. "
    "Preserve the source's meaning, attributions, quantities, conditions, and uncertainty as applicable. "
    "Do not add claims unsupported by the source. Return only the rewritten document.\n\n"
    "<REWRITE_GUIDELINES>\n{guidelines}\n</REWRITE_GUIDELINES>"
)
USER = (
    "Rewrite the following English document according to the rewrite guidelines.\n\n"
    "<SOURCE_DOCUMENT>\n{text}\n</SOURCE_DOCUMENT>"
)
GENERATION = {"max_new_tokens": 1400, "do_sample": False, "num_beams": 1, "use_cache": True}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(f"{timestamp()} {message}", flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(name, contents):
    dest = RUN / name
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(dest)


def save(name, value):
    atomic_write(name, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_rows(name, rows):
    atomic_write(name, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def load(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def gpu_status():
    devices = os.environ["CUDA_VISIBLE_DEVICES"]
    assert devices in ("0", "1", "2", "3")
    command = ["nvidia-smi", "-i", devices,
               "--query-gpu=index,uuid,name,driver_version,memory.free,utilization.gpu", "--format=csv,noheader,nounits"]
    row, = csv.reader(subprocess.check_output(command, text=True).splitlines(), skipinitialspace=True)
    index, uuid, name, driver, memory, utilization = row
    assert index == devices
    command = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"]
    active = list(csv.reader(subprocess.check_output(command, text=True).splitlines(), skipinitialspace=True))
    assert int(memory) >= 24000 and int(utilization) == 0 and not any(r[0] == uuid for r in active if r), (
        f"Physical GPU {index} changed availability before model load")
    return {"physical_index": int(index), "uuid": uuid, "name": name, "driver": driver,
            "free_mib_before_load": int(memory), "logical_device": "cuda:0"}


class StartupStreamer:
    """Log the first generated token without changing the generation sequence."""

    def __init__(self, doc_id, start):
        self.doc_id = doc_id
        self.start = start
        self.prompt_pending = True
        self.tokens = 0
        self.first_token_time = None

    def put(self, value):
        if self.prompt_pending:
            self.prompt_pending = False
            return
        self.tokens += value.numel()
        if self.first_token_time is None:
            self.first_token_time = perf_counter()
            log(f"First generated token {self.doc_id} ({self.first_token_time - self.start:.2f}s)")
        if self.tokens == 32:
            rate = 31 / max(0.001, perf_counter() - self.first_token_time)
            log(f"Initial decode rate {self.doc_id}: {rate:.1f} tokens/s over 31 token intervals")

    def end(self):
        pass


def run():
    started = perf_counter()
    assert Path(sys.executable) == PYTHON
    assert os.environ["CONDA_DEFAULT_ENV"] == "bind_exp"
    verified = load(VERIFICATION)
    assert verified["status"] == "complete" and verified["verified"] == len(IDS)
    assert sha(SOURCE) == verified["source_input_sha256"]
    assert sha(RETRIEVAL) == verified["guideline_inputs_sha256"]
    assert sha(GUIDELINES) == verified["guidelines_sha256"]
    docs = {doc["doc_id"]: doc for doc in load(SOURCE)["documents"]}
    guidance = read_rows(GUIDELINES)
    assert tuple(row["doc_id"] for row in guidance) == IDS
    receipt = load(MODEL_RECEIPT)
    assert receipt["repo"] == "Qwen/Qwen3.5-9B"
    assert all((MODEL / name).stat().st_size == size for name, size in receipt["files"].items())

    import accelerate
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    kwargs = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **kwargs)
    template = (MODEL / "chat_template.jinja").read_text(encoding="utf-8")
    assert tokenizer.chat_template == template, "Loaded template differs from the local official template"
    eos_ids = [tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")]
    assert len(set(eos_ids)) == 2 and all(isinstance(token, int) for token in eos_ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[1]
    generation = GenerationConfig(**GENERATION, pad_token_id=pad_id, eos_token_id=eos_ids)

    prompts = []
    model_inputs = []
    for guide in guidance:
        doc_id = guide["doc_id"]
        doc = docs[doc_id]
        assert hashlib.sha256(doc["text"].encode()).hexdigest() == verified["documents"][doc_id]["source_sha256"]
        messages = [{"role": "system", "content": SYSTEM.format(guidelines=guide["guidelines"])},
                    {"role": "user", "content": USER.format(text=doc["text"])}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        encoded = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        prompts.append({"doc_id": doc_id, "messages": messages, "rendered_prompt": rendered,
                        "enable_thinking": False, "input_tokens": encoded.input_ids.shape[1]})
        model_inputs.append(encoded)
    save_rows("prompts.jsonl", prompts)
    assert read_rows(RUN / "prompts.jsonl") == prompts

    gpu = gpu_status()
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    assert torch.cuda.is_bf16_supported()
    manifest = {
        "status": "loading_model", "pid": os.getpid(), "started_at_utc": timestamp(),
        "environment": {"conda": "bind_exp", "python": str(PYTHON), "torch": torch.__version__,
                        "transformers": transformers.__version__, "accelerate": accelerate.__version__,
                        "cuda": torch.version.cuda},
        "gpu": gpu,
        "model": {"id": receipt["repo"], "path": str(MODEL), "revision": receipt["revision"],
                  "receipt": str(MODEL_RECEIPT), "receipt_sha256": sha(MODEL_RECEIPT),
                  "chat_template_sha256": sha(MODEL / "chat_template.jinja"),
                  "checkpoint_files_and_sizes": receipt["files"], "dtype": "bfloat16", "attention": "sdpa",
                  "backend": "transformers.generate", "enable_thinking": False},
        "generation": {**GENERATION, "pad_token_id": pad_id, "eos_token_id": eos_ids},
        "document_ids": IDS,
        "inputs": {str(p): sha(p) for p in (SOURCE, RETRIEVAL, GUIDELINES, VERIFICATION, Path(__file__))},
        "prompts": {"path": str(RUN / "prompts.jsonl"), "sha256": sha(RUN / "prompts.jsonl")},
        "results_path": str(RUN / "rewrite_results.jsonl"),
        "log_path": str(RUN / "execution.log"),
    }
    save("run_manifest.json", manifest)
    log(f"Loading {receipt['repo']} on physical GPU {gpu['physical_index']} ({gpu['uuid']})")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map={"": 0}, dtype=torch.bfloat16, use_safetensors=True, attn_implementation="sdpa", **kwargs).eval()
    torch.cuda.synchronize()
    assert {str(param.device) for param in model.parameters()} == {"cuda:0"} and model.dtype == torch.bfloat16
    manifest["model"]["class"] = type(model).__name__
    manifest["status"] = "running"
    manifest["model_ready_elapsed_seconds"] = round(perf_counter() - started, 2)
    manifest["gpu"]["memory_allocated_mib_model_ready"] = torch.cuda.memory_allocated(0) // (1 << 20)
    save("run_manifest.json", manifest)
    log(f"Model ready on physical GPU {gpu['physical_index']}; PID {os.getpid()}")

    results = []
    for prompt, encoded in zip(prompts, model_inputs, strict=True):
        doc_id, length = prompt["doc_id"], prompt["input_tokens"]
        assert length + GENERATION["max_new_tokens"] <= model.config.get_text_config().max_position_embeddings
        log(f"Generation started {doc_id} ({length} input tokens)")
        start = perf_counter()
        streamer = StartupStreamer(doc_id, start)
        with torch.inference_mode():
            tokens = model.generate(**encoded.to("cuda:0"), generation_config=generation, streamer=streamer)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        generated = tokens[0, length:].tolist()
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        eos = bool(generated and generated[-1] in eos_ids)
        status = "ok" if text and eos and "<think>" not in text and "</think>" not in text else (
            "empty_output" if not text else (
                "unexpected_thinking" if "<think>" in text or "</think>" in text else "max_tokens_reached"))
        result = {"doc_id": doc_id, "rewritten_text": text, "execution_status": status, "input_tokens": length,
                  "generated_tokens": len(generated), "generation_seconds": round(elapsed, 3),
                  "tokens_per_second": round(len(generated) / elapsed, 2), "eos": eos,
                  "first_token_seconds": round(streamer.first_token_time - start, 3)}
        results.append(result)
        save_rows("rewrite_results.jsonl", results)
        assert read_rows(RUN / "rewrite_results.jsonl") == results
        log(f"Saved {doc_id}: {status}, {len(generated)} tokens in {elapsed:.2f}s")

    assert tuple(row["doc_id"] for row in results) == IDS
    manifest.update(status="complete" if all(row["execution_status"] == "ok" for row in results) else "complete_with_errors",
                    completed_at_utc=timestamp(), elapsed_seconds=round(perf_counter() - started, 3),
                    document_statuses={row["doc_id"]: row["execution_status"] for row in results},
                    results_sha256=sha(RUN / "rewrite_results.jsonl"))
    save("run_manifest.json", manifest)
    log(f"Run {manifest['status']} ({len(results)}/{len(IDS)} results saved)")


if __name__ == "__main__":
    log(f"Process started PID {os.getpid()} Python {sys.executable}")
    try:
        run()
    except Exception as exc:
        path = RUN / "run_manifest.json"
        manifest = load(path) if path.exists() else {"pid": os.getpid()}
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed_at_utc=timestamp())
        save("run_manifest.json", manifest)
        raise
