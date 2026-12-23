"""Prepare the paired prompts and run the local Qwen rewrite pilot."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DIR = HERE / "results/pilot_150_r3"
RETRIEVAL = PROJECT / "retrieval_exp/results"
SAMPLES = PROJECT / "data/samples.jsonl"
INPUT = PROJECT / "retrieval_input_query/input_query.json"
GUIDES = HERE / "pilot_150_r3_guidelines.json"
CONDITIONS = ("legal_only", "linguistic_only")
LEGACY = RETRIEVAL / "dynamic_v2_parallel_r1_rewrite_3docs/run_rewrite.py"
prior = runpy.run_path(str(LEGACY))
MODEL, RECEIPT = prior["MODEL"], prior["MODEL_RECEIPT"]
GENERATION = prior["GENERATION"]
read_rows, load, sha, log = (prior[key] for key in ("read_rows","load","sha","log"))
SYSTEM, USER = prior["SYSTEM"], prior["USER"]
parallel_r2 = runpy.run_path(str(LEGACY.parent.with_name(LEGACY.parent.name+"_r2")/"run_rewrite.py"))
assert all(prior[k]==parallel_r2[k] for k in ("SYSTEM","USER","GENERATION","MODEL","MODEL_RECEIPT"))

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def put(path, text):
    if path.exists() and path.read_text(encoding="utf-8")==text:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp,path)


def save(path,value):
    put(path,json.dumps(value,ensure_ascii=False,indent=2)+"\n")


def prepare():
    data=load(INPUT)
    docs={d["doc_id"]:d for d in data["documents"]}
    samples={f'REAL-{d["sample_id"]}':d for d in read_rows(SAMPLES)}
    queries={q["query_id"]:q for q in data["queries"]}
    authored=load(GUIDES)
    for condition_index,condition in enumerate(CONDITIONS):
        ns="legal" if condition=="legal_only" else "ling"
        root=RETRIEVAL/condition/"evidence_update"
        manifest=load(root/"manifest.json")
        assert manifest["input_sha256"]==sha(INPUT)
        files=("ret_a_ranked.jsonl","dynamic_outputs.jsonl","tool_traces.jsonl")
        assert all(sha(root/f)==manifest["result_sha256"][f] for f in files)
        ranked,dynamic,traces=({r["query_id"]:r for r in read_rows(root/f)} for f in files)
        out=DIR/condition
        out.mkdir(parents=True,exist_ok=True)
        for label,*sets in authored:
            doc_id=f"REAL-{label}-150"
            source=samples[doc_id]["text"]
            assert source==docs[doc_id]["text"]
            assert digest(source)==samples[doc_id]["text_sha256"]==docs[doc_id]["text_sha256"]
            previous=HERE/"results/pilot_150_r2"/condition/doc_id
            previous_row=load(previous/"generation.json")
            assert sha(previous/"rendered_prompt.txt")==previous_row["rendered_prompt_sha256"]
            assert USER.format(text=source)==load(previous/"messages.json")[1]["content"]
            assert USER.format(text=source) in (previous/"rendered_prompt.txt").read_text(encoding="utf-8")
            directory=out/doc_id
            directory.mkdir(exist_ok=True)
            trace_items=[]
            excluded={}
            for i,(issue,knowledge,instruction,reason) in enumerate(sets[condition_index],1):
                query_id=f"{doc_id}-{ns}-{issue}"
                r,d,t=ranked[query_id],dynamic[query_id],traces[query_id]
                q=queries[query_id]
                assert r["execution_status"]=="ok" and r["structured_retrieval_input"]==q["retrieval_input"]
                assert [x["knowledge_id"] for x in r["selected_knowledge"]]==[x["knowledge_id"] for x in d["selected_knowledge"]]
                available={x["knowledge_id"]:x for x in d["evidence_update"]["items"]}
                excluded.update({(query_id,key):e["limitations"] for key,e in available.items() if e["limitations"]})
                refs=[]
                for short in knowledge.split():
                    key=f"{ns}:{short}"
                    e=available[key]
                    assert e["lookup_status"]=="lookup_success" and not e["limitations"]
                    if short.startswith("B"): assert key in d["activated_bindings"]
                    else: assert key in t["retrieved_card_ids"]
                    ref={k:e[k] for k in ("knowledge_id","role","rank","evidence_call_id","applicability_review_status")}
                    if key in t["graph_new_card_ids"]:
                        ref["graph_discovery"]=[{"call_index":j,"from_id":n["from_id"],
                            "target_id":key,"relations":n["relations"]}
                            for j,c in enumerate(t["calls"]) if c["name"]=="get_neighbors" and not c["error"]
                            for n in c["returned"]["neighbors"] if n["target_id"]==key]
                        ref["followup_card_rounds"]=[j for j,x in enumerate(t["card_retrieval_rounds"])
                                                     if key in x["new_graph_card_ids"]]
                        assert ref["graph_discovery"] and ref["followup_card_rounds"]
                    refs.append(ref)
                spans=q["retrieval_input"]["source_spans"]
                for span in spans:
                    start,end=map(int,span["span_id"].rsplit(":S",1)[1].split("-"))
                    assert source[start:end]==span["text"]
                trace_items.append({"item":i,"guideline_id":f"{doc_id}-{ns}-G{i:02d}","query_id":query_id,"span_ids":[x["span_id"] for x in spans],
                     "references":refs,"editing_decision":instruction,"evidence_to_action":reason,"basis":"retrieved_evidence" if refs else "source_fidelity"})
            guidelines="\n".join(f"{x['item']}. {x['editing_decision']}" for x in trace_items)
            put(directory/"guidelines.md",guidelines+"\n")
            messages=[{"role":"system","content":SYSTEM.format(guidelines=guidelines)},
                      {"role":"user","content":USER.format(text=source)}]
            save(directory/"messages.json",messages)
            put(directory/"prompt.txt","System:\n"+messages[0]["content"]+"\n\nUser:\n"+messages[1]["content"])
            save(directory/"evidence_trace.json",{"doc_id":doc_id,"condition":condition,"author":"Codex",
                 "source_sha256":digest(source),
                 "retrieval_result_files":{str(root/f):sha(root/f) for f in files},
                  "excluded_references":[{"query_id":q,"knowledge_id":k,"limitations":v}
                                         for (q,k),v in excluded.items()],"items":trace_items})
        log(f"Prepared {condition}: {len(authored)} source-matched prompts and evidence traces")


def run(condition, session):
    assert os.environ["CONDA_DEFAULT_ENV"]=="bind_exp"
    assert Path(sys.executable)==prior["PYTHON"]
    out=DIR/condition
    with (out/".worker.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        generate(condition,session,out)


def generate(condition,session,out):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    receipt=load(RECEIPT)
    assert receipt["repo"]=="Qwen/Qwen3.5-9B"
    assert all((MODEL/file).stat().st_size==size for file,size in receipt["files"].items())
    folders=[out/doc_id for doc_id in prior["IDS"]]
    gpu=prior["gpu_status"]()
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    kwargs={"local_files_only":True,"trust_remote_code":False}
    tokenizer=AutoTokenizer.from_pretrained(MODEL,**kwargs)
    assert tokenizer.chat_template==(MODEL/"chat_template.jinja").read_text(encoding="utf-8")
    eos=[tokenizer.convert_tokens_to_ids(s) for s in ("<|im_end|>","<|endoftext|>")]
    settings={**GENERATION,"eos_token_id":eos,"pad_token_id":tokenizer.pad_token_id or eos[1]}
    cfg=GenerationConfig(**settings)
    mpath=out/"run_manifest.json"
    previous=load(mpath) if mpath.exists() else {}
    config={"condition":condition,"model_path":str(MODEL),"model_revision":receipt["revision"],
            "model_id":receipt["repo"],"model_receipt_sha256":sha(RECEIPT),
            "template_sha256":sha(MODEL/"chat_template.jinja"),"generation":settings,
            "thinking":False,"dtype":"bfloat16","attention":"sdpa",
            "source_files":{str(p):sha(p) for p in (INPUT,SAMPLES,GUIDES,LEGACY,Path(__file__))},
            "artifacts":{str(f.relative_to(out)):sha(f) for p in folders for f in
                         (p/"messages.json",p/"prompt.txt",p/"guidelines.md",p/"evidence_trace.json")}}
    r2=load(HERE/"results/pilot_150_r2"/condition/"run_manifest.json")["frozen"]
    for field in ("model_path","model_revision","model_receipt_sha256","template_sha256","generation","thinking","dtype","attention"):
        assert r2[field]==config[field], f"r2 configuration differs: {field}"
    if previous: assert previous["frozen"]==config
    statuses={}
    for p in folders:
        meta=p/"generation.json"
        if meta.exists():
            row=load(meta)
            assert row["status"]=="ok" and sha(p/"rewrite.txt")==row["sha256"]
            statuses[p.name]=row
    m={"frozen":config,"session":session,"pid":os.getpid(),"gpu":gpu,"conda":"bind_exp",
       "torch":torch.__version__,"transformers":transformers.__version__,
       "status":"loading_model","normal_count":len(statuses),"documents":statuses,
       "retry_events":previous.get("retry_events",[]),"execution_log":str(out/"execution.log")}
    try:
        save(mpath,m)
        if len(statuses)<len(folders):
            log(f"Loading {MODEL} on physical GPU {gpu['physical_index']}")
            model=AutoModelForCausalLM.from_pretrained(MODEL,device_map={"":0},dtype=torch.bfloat16,
                    attn_implementation="sdpa",use_safetensors=True,**kwargs).eval()
            assert {str(p.device) for p in model.parameters()}=={"cuda:0"}
            m["status"]="running"
            save(mpath,m)
            for p in folders:
                if p.name in statuses: continue
                rendered=tokenizer.apply_chat_template(load(p/"messages.json"),
                    tokenize=False,add_generation_prompt=True,enable_thinking=False)
                assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                put(p/"rendered_prompt.txt",rendered)
                for attempt in (1,2):
                    try:
                        enc=tokenizer(rendered,add_special_tokens=False,return_tensors="pt").to("cuda:0")
                        n=enc.input_ids.shape[1]
                        assert n+settings["max_new_tokens"]<=model.config.get_text_config().max_position_embeddings
                        start=perf_counter()
                        streamer=prior["StartupStreamer"](p.name,start)
                        with torch.inference_mode():
                            tokens=model.generate(**enc,generation_config=cfg,streamer=streamer)
                        ids=tokens[0,n:].tolist()
                        text=tokenizer.decode(ids,skip_special_tokens=True).strip()
                        if not text or not ids or ids[-1] not in eos or "<think>" in text or "</think>" in text:
                            put(p/f"attempt_{attempt}.txt",text)
                            raise ValueError("Output empty, incomplete or contains a thinking block")
                    except (RuntimeError,ValueError) as error:
                        m["retry_events"].append({"doc_id":p.name,"attempt":attempt,"error":str(error)})
                        save(mpath,m)
                        log(f"{p.name} attempt {attempt} failed: {error}")
                        if attempt==2: raise
                        torch.cuda.empty_cache()
                        continue
                    put(p/"rewrite.txt",text+"\n")
                    row={"status":"ok","path":str(p/"rewrite.txt"),"sha256":sha(p/"rewrite.txt"),
                         "rendered_prompt_sha256":sha(p/"rendered_prompt.txt"),"attempt":attempt,
                         "input_tokens":n,"generated_tokens":len(ids),"seconds":round(perf_counter()-start,3)}
                    save(p/"generation.json",row)
                    statuses[p.name]=row
                    m["normal_count"]=len(statuses)
                    save(mpath,m)
                    log(f"Saved {condition} {p.name} ({len(statuses)}/3)")
                    break
        assert set(statuses)==set(prior["IDS"])
        assert all(sha(Path(row["path"]))==row["sha256"] for row in statuses.values())
        m["status"]="complete"
        save(mpath,m)
        log(f"Complete {condition} 3/3")
    except Exception as error:
        m.update(status="failed",error=str(error))
        save(mpath,m)
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare",*CONDITIONS))
    parser.add_argument("--session")
    args=parser.parse_args()
    if args.mode=="prepare":
        prepare()
    else:
        run(args.mode,args.session)

