#!/usr/bin/env python3
"""RRG11E3 D1-only fixed orchestration, no labels, no Qwen, no fitting."""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
sys.path.insert(0, str(REF / "code"))
import preflight as pf

PANEL = "EVD4UAV_SUPPLEMENTARY"
E2_SHA = "f7bf8e8b04c4b31a67f6b31fc42f5cc0727f5457c93c82306f70e6af51b50514"
RECEIPT_SHA = "b6a8c3a46fdfdd152b77f7fc5f822b16ca51898d2f310fd1646c2660655bdc1f"
ROUTER_SHA = "9f5075b1fe16d0f8527c67bb51004a729c0483451d23fe2bda973865b68b06ac"
PRIVATE = (
    "/root/autodl-tmp/RRG11E/transfer.jC0VaODN/DropJudge_RRG11E_EVD4UAV_Selected400_Originals_20261224.zip",
    "/root/autodl-tmp/RRG11E/selected400/EVD4UAV/mask_attribute.xml",
    "/root/autodl-tmp/RRG11E/E1R_run1/review/FRAME_DIAGNOSTIC_QUEUE.csv",
    "/root/autodl-tmp/RRG11E/selected400/EVD4UAV",
)
CONFIG = {"imgsz": 1280, "conf": .001, "iou": .6, "max_det": 1000, "half": False, "resize_long": 0}
ENV_VERSIONS = {"Pillow": "13.0.0", "numpy": "2.3.5", "torch": "2.9.0", "ultralytics": "8.4.203"}
N_GLOBAL, N_LOCAL, BATCH, N_BATCHES = 400, 9600, 16, 800

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def dump(p, obj):
    with Path(p).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

def readl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def verify_package():
    return pf.verify_package(ROOT)

def verify_provenance():
    prior = ROOT / "provenance/E2_ORIGINAL.zip"
    need(sha(prior) == E2_SHA, "original E2 archive identity")
    with zipfile.ZipFile(prior) as z:
        need(z.testzip() is None, "E2 CRC")
        for line in z.read("PACKAGE_SHA256SUMS").decode().splitlines():
            h, name = line.split("  ", 1)
            need(hashlib.sha256(z.read(name)).hexdigest() == h, "E2 internal SHA " + name)
        for row in load(REF/"contracts/D1_ADAPTER_MANIFEST.json"):
            name = row["file"]
            source = z.read("adapted_reference/d1/" + name + ".source")
            need(hashlib.sha256(source).hexdigest()==row["candidate_sha256"], "E2 adapter identity " + name)
            if name not in ("vendor/export_dets_external.py","vendor/d1_batch_export.py"):
                need(sha(ROOT/"historical"/name)==row["candidate_sha256"], "unchanged D1 source " + name)
    need(sha(ROOT/"provenance/E2_ISOLATED_RECEIPT.zip")==RECEIPT_SHA, "E2 isolated receipt digest")
    need(sha(REF/"code/frozen/router.json")==ROUTER_SHA, "router digest")

def custody_check(a):
    required=load(ROOT/"CUSTODY_AUTHORIZATION_TEMPLATE.json")
    need(set(a)==set(required), "authorization fields mismatch")
    for key in ("phase","approval_scope","reference_sha256","allow_vlm","allow_training"):
        need(a[key]==required[key], "wrong authorization scope: "+key)
    for key in ("approval_scope","research_owner_name","custodian_name","approved_at_utc","data_use_basis"):
        need(isinstance(a[key],str) and a[key].strip(), "missing genuine authorization: "+key)
    stamp=dt.datetime.fromisoformat(a["approved_at_utc"].replace("Z","+00:00"))
    need(stamp.tzinfo is not None, "approval timestamp requires timezone")
    for key in ("internal_research_only_no_image_or_label_redistribution",
                "supplementary_only_not_independent_confirmation","reference_frozen_off_inference_host",
                "all_reference_copies_and_original_annotation_archives_inaccessible_to_run_identity",
                "authorize_400_global_9600_local_800_batch_calls","authorize_zero_area_fail_closed_policy"):
        need(a[key] is True, "owner/custodian confirmation missing: "+key)
    need(isinstance(a["additional_protected_paths"],list) and all(isinstance(p,str) and Path(p).is_absolute() for p in a["additional_protected_paths"]), "protected path list")
    return a

def fence_check(auth):
    results=[]
    for p in sorted(set(PRIVATE)|set(auth["additional_protected_paths"])):
        visible=os.path.exists(p)
        readable=os.access(p,os.R_OK)
        results.append({"path":p,"visible":visible,"readable":readable})
    need(not any(r["readable"] for r in results), "known protected data still readable by inference identity; do not run; arrange real custody")
    return {"uid":os.geteuid(),"isolation_mode":"host_runtime_independent_label_custody",
            "known_paths_read_checks":results,"global_absence_proven":False,
            "formal_blind_certification":False}

def staged_identity(asset_root):
    original=load(REF/"contracts/D1_SUCCESSFUL_IDENTITY.json")
    asset_root=Path(asset_root).resolve()
    mapped={}
    for old,digest in original["dependencies"].items():
        rel=("code2/dropjudge_code2/" if old.endswith("/views.py") else "p1/plateau/")+Path(old).name
        mapped[str(asset_root/rel)]=digest
    return {**original,"weights":str(asset_root/"best.pt"),"dependencies":mapped}

def check_env(identity):
    actual={k:md.version(k).split("+")[0] for k in ENV_VERSIONS}
    need(actual==ENV_VERSIONS, "existing runtime mismatch: "+str(actual))
    import cv2, PIL, numpy
    need((PIL.__version__,numpy.__version__,cv2.__version__)==("13.0.0","2.3.5","5.0.0"),"imported image runtime mismatch")
    actual["opencv"]=cv2.__version__
    weight=Path(identity["weights"])
    need(weight.is_file() and sha(weight)==identity["weight_sha"], "D1 checkpoint identity")
    for p,h in identity["dependencies"].items():
        need(Path(p).is_file() and sha(p)==h, "dependency identity: "+p)
    return actual

def batch_plan(rows):
    groups=[]
    active=[]
    last=None
    for row in rows:
        if active and (row["image_id"]!=last or len(active)==BATCH):
            groups.append(active);active=[]
        last=row["image_id"]
        active.append(row["id"])
    if active:groups.append(active)
    return groups

def check_ledgers(work, blind, rows):
    expected_names={r["image_name"] for r in rows}
    global_paths=readl(work/"run/GLOBAL_ATTEMPTS.jsonl")
    need(len(global_paths)==N_GLOBAL and set(global_paths)=={str((blind/"images"/n).resolve()) for n in expected_names}, "global API attempt coverage")
    batches=readl(work/"run/LOCAL_ATTEMPTS.jsonl")
    need(batches==batch_plan(rows) and len(batches)==N_BATCHES and sum(map(len,batches))==N_LOCAL, "local batch ordering/cap")
    cached=readl(work/"run/LOCAL_BATCH_RESULTS.jsonl")
    need([r["query_id"] for r in cached]==[r["id"] for r in rows], "local completed cache coverage")
    global_doc=load(work/"run/global.json")
    need(set(global_doc["images"])==expected_names, "global result coverage")
    # Historical writer may store metadata nested or flat. Validate the actual values.
    meta=global_doc.get("meta",global_doc)
    for k,v in CONFIG.items():
        need(meta.get(k)==v,"global configuration mismatch "+k)
    local=readl(work/"run/local.jsonl")
    need(local[0]["record_type"]=="header" and local[0]["weights_sha256"]==load(REF/"contracts/D1_SUCCESSFUL_IDENTITY.json")["weight_sha"],"local header identity")
    need([r["query_id"] for r in local[1:]]==[r["id"] for r in rows],"local final coverage")
    need([x for x in local[1:]]==cached,"local cache/final result mismatch")
    return {"global_images":N_GLOBAL,"local_regions":N_LOCAL,"local_api_batches":N_BATCHES,"auto_retries":0}

def cmd(args,env,log):
    with log.open("x",encoding="utf-8") as f:
        f.write("COMMAND: "+json.dumps([str(x) for x in args])+"\n");f.flush()
        p=subprocess.run([str(x) for x in args],env=env,stdout=f,stderr=subprocess.STDOUT,check=False)
        f.write("\nEXIT_CODE="+str(p.returncode)+"\n")
    need(p.returncode==0,"stage failed; see "+str(log))

def lock_results(out):
    files=sorted(p for p in out.rglob("*") if p.is_file() and not p.is_symlink())
    manifest=out/"RESULT_SHA256SUMS"
    need(not manifest.exists(),"result lock exists")
    with manifest.open("x",encoding="utf-8") as f:
        for p in files:
            # Source temp crops may remain on an error, and must never be transferred.
            if any(x.startswith("d1-batch-") or x=="yolo_config" or x=="__pycache__" for x in p.relative_to(out).parts):
                continue
            if p.suffix.lower() in (".jpg",".jpeg",".png",".pt",".safetensors"):
                continue
            f.write(sha(p)+"  "+p.relative_to(out).as_posix()+"\n")
    return sha(manifest)

def run(args):
    out=args.out.resolve(); blind=args.blind.resolve()
    need(not out.exists() and not out.is_relative_to(ROOT) and not out.is_relative_to(blind) and not blind.is_relative_to(out),"fresh separate output required")
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    status={"phase":"RRG-11E3","status":"BLOCKED","model_calls_vlm":0,"training_calls":0,"fit_calls":0,
            "gt_reads":0,"formal_independence":False,"formal_gt":False,"formal_blind_certification":False,
            "scope":"SUPPLEMENTARY_REFERENCE_ONLY","stage":"preconditions"}
    try:
        status["package_manifest_sha256"]=verify_package()
        verify_provenance()
        auth=custody_check(load(args.authorization))
        status["custody_authorization_sha256"]=sha(args.authorization)
        status["custody"]=fence_check(auth)
        # No read of any protected path contents; authorization is metadata only.
        status["projection"]=pf.verify_projection(blind,root=REF)
        identity=staged_identity(args.assets)
        status["runtime"]=check_env(identity)
        rows=readl(blind/"D1_MANIFEST.jsonl")
        plan=batch_plan(rows)
        need(len(rows)==N_LOCAL and len(plan)==N_BATCHES and collections.Counter(map(len,plan))=={16:400,8:400},"historical batch plan")
        work=out/"work"
        shutil.copytree(ROOT/"historical",work)
        (work/"run").mkdir()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",YOLO_AUTOINSTALL="false",HF_HUB_OFFLINE="1",
                 TRANSFORMERS_OFFLINE="1",DROPJUDGE_P1_SOURCE=str(Path(next(p for p in identity["dependencies"] if p.endswith("/plateau/dets.py"))).parents[1]),
                 QSVR_AUDIT_CONTEXT_PATH=str(blind/"context.json"),PYTHONDONTWRITEBYTECODE="1",
                 DROPJUDGE_D1_WEIGHTS=identity["weights"],
                 DROPJUDGE_CODE2_SOURCE=str(Path(next(p for p in identity["dependencies"] if p.endswith("/views.py"))).parents[1]),
                 YOLO_CONFIG_DIR=str(out/"yolo_config"))
        # Inspect CUDA in the host runtime, no isolated nvidia-smi requirement and no models.
        cmd([sys.executable,"-B","-c","import torch,json; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(json.dumps({'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'free_total':torch.cuda.mem_get_info(0)}))"],env,out/"GPU_HOST_CHECK.log")
        status["stage"]="D1_GLOBAL"
        cmd([sys.executable,"-B",work/"vendor/export_dets_external.py","--weights",identity["weights"],"--images",blind/"images","--names-from",blind/"names.jsonl","--imgsz","1280","--conf","0.001","--iou","0.6","--max-det","1000","--resize-long","0","--out",work/"run/global.json","--filter-zero-area","--dataset-name",PANEL,"--audit-dir",work/"run/global_audit"],env,out/"D1_GLOBAL.log")
        status["stage"]="D1_LOCAL"
        cmd([sys.executable,"-B",work/"vendor/d1_batch_export.py","--manifest",blind/"D1_MANIFEST.jsonl","--source-export",work/"run/global.json","--output",work/"run/local.jsonl","--batch-size","16"],env,out/"D1_LOCAL.log")
        status["stage"]="coverage"
        status["coverage"]=check_ledgers(work,blind,rows)
        status["stage"]="D1_CPU_SCORING"
        cmd([sys.executable,"-B",work/"scripts/score_and_route.py","--panel",PANEL,"--queries",blind/"D1_MANIFEST.jsonl","--global-export",work/"run/global.json","--local-export",work/"run/local.jsonl","--global-anomaly-images",work/"run/global_audit/global_anomaly_images.jsonl","--frozen-router",REF/"code/frozen/router.json","--code2-source",str(Path(next(p for p in identity["dependencies"] if p.endswith("/views.py"))).parents[1]),"--output-root",work],env,out/"D1_CPU_SCORE.log")
        results=work/"results"/PANEL
        scores=readl(results/"C0_D1_PREDICTIONS.jsonl")
        need([r["id"] for r in scores]==[r["id"] for r in rows],"D1 score roster mismatch")
        need(all(r["action"] in ("PASS","NONPASS","CONFIRM") and (r["d1_valid"] or r["action"]=="CONFIRM") for r in scores),"invalid D1 action")
        need(all((r["global_anomaly"] or r["local_anomaly"]) == (r["action"]=="CONFIRM") for r in scores),"anomaly action mismatch")
        status["D1_action_counts_without_labels"]=dict(collections.Counter(r["action"] for r in scores))
        status["D1_anomaly_summary"]=load(results/"D1_ANOMALY_SUMMARY.json")
        status["custody_after"]=fence_check(auth)
        need(sha(identity["weights"])==identity["weight_sha"],"weight changed")
        status["stage"]="COMPLETE"
        status["status"]="D1_COMPLETE_LOCKED_NO_GT_NO_M1_NO_VLM"
    except Exception as e:
        status["error"]=f"{type(e).__name__}: {e}"
        (out/"ERROR.log").write_text(traceback.format_exc(),encoding="utf-8")
    finally:
        status["elapsed_seconds"]=time.monotonic()-start
        # Attempt counts are reported from durable pre-call ledgers, not assumed complete.
        attempts={}
        for key,filename in (("global_api_attempts","GLOBAL_ATTEMPTS.jsonl"),("local_batch_api_attempts","LOCAL_ATTEMPTS.jsonl")):
            ledger=out/"work/run"/filename
            if not ledger.is_file():
                attempts[key]=0
            else:
                try:
                    records=readl(ledger)
                    attempts[key]=len(records)
                    if key=="local_batch_api_attempts":attempts["local_region_slots_attempted"]=sum(map(len,records))
                except Exception as exc:
                    attempts[key]=None
                    attempts[key+"_parse_error"]=str(exc)
        attempts.setdefault("local_region_slots_attempted",0 if attempts.get("local_batch_api_attempts")==0 else None)
        status["attempted_api_ledger_counts"]=attempts
        status["auto_retries"]=0
        dump(out/"RUN_STATUS.json",status)
        lock=lock_results(out)
        print(status["status"],"stage",status["stage"],"manifest_sha256",lock,flush=True)
    return 0 if status["stage"]=="COMPLETE" else 2

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blind",required=True,type=Path);ap.add_argument("--authorization",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--assets",required=True,type=Path)
    raise SystemExit(run(ap.parse_args()))
