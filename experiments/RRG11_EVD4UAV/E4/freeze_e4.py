"""RRG-11E4: no-label/no-model-call CPU scoring and same-budget task freeze."""
import argparse,collections,json,math,os,platform,time
from pathlib import Path
import numpy as np
import PIL
from audit_d1 import ROOT,D1_SHA,EXPECT,sha,roster,idx,write_lines,write_json
from feature_contract import G,D
from run_transfer import globalstats,verified_image,risk as history_risk
from route_eval import need,model_contract,router_contract,risk,lock_routes
UID=64211
def readj(p):return json.loads(Path(p).read_text(encoding="utf8"))
def readl(p):
    with Path(p).open(encoding="utf8") as f:return [json.loads(l) for l in f if l.strip()]
def verify_manifest(root,filename="PACKAGE_SHA256SUMS"):
    root=Path(root).resolve();m={}
    for line in (root/filename).read_text().splitlines():
        h,n=line.split("  ",1);p=root/n
        need(n not in m and p.resolve().is_relative_to(root) and p.is_file() and not p.is_symlink(),"manifest path "+n)
        need(sha(p)==h,"manifest hash "+n);m[n]=h
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()}
    need(actual==set(m)|{filename},"manifest member roster")
    return m
def actual_fence(paths):
    nnp=next((s.split(":",1)[1].strip() for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("NoNewPrivs:")),None)
    need(os.geteuid()==UID and os.getegid()==UID and os.getgroups()==[] and nnp=="1","actual D1 nonroot identity required")
    rows=[{"path":p,"readable":os.access(p,os.R_OK),"traversable":os.path.isdir(p) and os.access(p,os.X_OK)} for p in paths]
    need(not any(r["readable"] or r["traversable"] for r in rows),"previous protected paths accessible; stop")
    return {"uid":UID,"NoNewPrivs":nnp,"checks":rows,"global_absence_proven":False}
def feature_rows(cache,global_by_image):
    rows=[]
    for c in cache:
        d=c["detector_features"]
        x={k:c[k] for k in ("id","image_id","d1_action","d1_valid","score_d1","router_features")}
        if c["d1_action"]=="PASS":
            g=global_by_image[c["image_id"]]
            need(set(g)==set(G) and set(d)==set(D),"feature columns")
            x["m1_features"]={**g,**d}
        else:
            need(d is None,"non-PASS detector features should be absent")
            x["m1_features"]=None
        rows.append(x)
    return rows
def route_detail(rows,expected_n):
    mm=model_contract();lock=lock_routes(rows,expected_n=expected_n)
    details=[];scores={}
    for row in rows:
        i=row["id"];base=row["d1_action"]
        if base=="PASS":
            f=row["m1_features"];pr=[risk(m,f) for m in mm]
            need(pr==[history_risk(m,f) for m in mm],"RRG05 risk mismatch")
            votes=sum(p>=m["threshold"] for p,m in zip(pr,mm))
            mean=sum(p/m["threshold"] for p,m in zip(pr,mm))/5
            need(lock["M1"][i]==("CONFIRM" if votes>=3 else "PASS"),"M1 vote")
            if votes<3:scores[i]=mean
        else:
            pr=[None]*5;votes=None;mean=None
            need(lock["M1"][i]==base,"blocked state changed")
        details.append({"id":i,"image_id":row["image_id"],"D1":base,"M1":lock["M1"][i],"probabilities":pr,"votes":votes,"mean_risk_threshold_ratio":mean})
    ranked=sorted(scores,key=lambda i:(-scores[i],i));ranks={i:j+1 for j,i in enumerate(ranked)}
    need(set(ranked[:lock["K"]])==set(lock["new"]),"risk ranking mismatch")
    os0=set(lock["S0"]);old=set(lock["old"]);new=set(lock["new"])
    for d in details:
        i=d["id"];d.update(S0=i in os0,original_selected=i in old,risk_selected=i in new,risk_pool_rank=ranks.get(i))
    return lock,details
def task_rows(lock,queries,frames):
    old=set(lock["old"]);new=set(lock["new"]);rows=[]
    for rank,i in enumerate(lock["union"],1):
        q=queries[i];f=frames[q["image_id"]]
        need(i in old or i in new,"union membership")
        rows.append({"key":i+"|S-V","id":i,"rank":rank,"mode":"NEW","original_selected":i in old,"risk_selected":i in new,"image_id":q["image_id"],"image_name":f["image_name"],"image_sha256":f["file_sha256"],"image_rgb_sha256":f["rgb_sha256"],"image_width":int(f["width"]),"image_height":int(f["height"]),"cx":float(q["cx"]),"cy":float(q["cy"]),"radius":float(q["radius"]),"source_group_id":f["original_component"],"source_sequence_id":f["source_prefix"]})
    need(len(rows)==len(old|new),"task count")
    return rows
def result_manifest(out):
    members=sorted(p for p in out.iterdir() if p.is_file())
    (out/"RESULT_SHA256SUMS").write_text("".join(sha(p)+"  "+p.name+"\n" for p in members),encoding="utf8")
    return verify_manifest(out,"RESULT_SHA256SUMS")
def run(images,out):
    started=time.monotonic();verify_manifest(ROOT)
    aud=readj(ROOT/"cache/CACHE_AUDIT.json")
    need(aud["status"]=="D1_CACHE_AND_S0_REPLAY_PASS" and aud["source_archive_sha256"]==D1_SHA and aud["gt_reads"]==0 and aud["D1_actions"]==EXPECT,"D1 cache receipt")
    need(PIL.__version__=="13.0.0" and np.__version__=="2.3.5","frozen runtime versions")
    fence=actual_fence(aud["protected_paths"])
    need(sha(ROOT/"cache/D1_BLIND_CACHE.jsonl")==aud["cache_sha256"] and sha(ROOT/"cache/S0_960.txt")==aud["s0_sha256"],"frozen cache SHA")
    frames,queries=roster();cache=readl(ROOT/"cache/D1_BLIND_CACHE.jsonl")
    need([r["id"] for r in cache]==list(queries) and collections.Counter(r["d1_action"] for r in cache)==EXPECT,"cache coverage")
    for c in cache:need(c["image_id"]==queries[c["id"]]["image_id"],"cache image identity")
    need(images.is_dir() and not images.is_symlink() and {p.name for p in images.iterdir()}=={f["image_name"] for f in frames.values()},"exact blind image-only directory")
    out.mkdir(parents=True,exist_ok=False)
    gfeatures={};images_audit=[]
    for j,(i,f) in enumerate(frames.items(),1):
        p=images/f["image_name"]
        need(p.is_file() and not p.is_symlink() and p.stat().st_size==int(f["size_bytes"]),"image byte length")
        rgb=verified_image(p,{"image_sha256":f["file_sha256"],"image_rgb_sha256":f["rgb_sha256"],"image_width":f["width"],"image_height":f["height"]})
        g,_=globalstats(rgb)
        need(set(g)==set(G) and all(math.isfinite(v) for v in g.values()),"global feature values")
        gfeatures[i]=g
        images_audit.append({"image_id":i,"file_sha256":f["file_sha256"],"rgb_sha256":f["rgb_sha256"],**g})
        if j%50==0:print("CPU verified/scored images",j,"/400",flush=True)
    rows=feature_rows(cache,gfeatures)
    lock,detail=route_detail(rows,9600)
    need(lock["S0"]==(ROOT/"cache/S0_960.txt").read_text().splitlines(),"S0 changed")
    old=set(lock["old"]);new=set(lock["new"]);K=lock["K"]
    need(0<K<=960 and len(old)==len(new)==K and len(lock["union"])<=2*K<=1920,"request cap")
    tasks=task_rows(lock,queries,frames)
    need(all(t["mode"]=="NEW" for t in tasks),"no target history cache")
    # Verify retained state and known protected paths again before final commit.
    fence_final=actual_fence(aud["protected_paths"])
    write_lines(out/"FRAME_GLOBAL_FEATURES.jsonl",images_audit)
    write_lines(out/"M1_FEATURES_PASS_ONLY.jsonl",({"id":r["id"],"image_id":r["image_id"],**r["m1_features"]} for r in rows if r["d1_action"]=="PASS"))
    write_lines(out/"RISK_DECISIONS_9600.jsonl",detail)
    write_json(out/"ROUTE_LOCK.json",lock)
    write_lines(out/"SV_UNION_TASKS.jsonl",tasks)
    counts=collections.Counter(lock["M1"].values())
    write_json(out/"SUMMARY.json",{"phase":"RRG-11E4","status":"M1_AND_SV_ROUTE_TASKS_LOCKED_NO_VLM","scope":"SUPPLEMENTARY_REFERENCE_ONLY_NOT_INDEPENDENT_CONFIRMATION","images_verified":400,"regions":9600,"D1_actions":EXPECT,"M1_actions":dict(counts),"M1_scored_PASS":7007,"M1_added_confirm":counts["CONFIRM"]-EXPECT["CONFIRM"],"S0":len(lock["S0"]),"K_per_arm":K,"S0_survivors":K,"risk_pool":sum(d["risk_pool_rank"] is not None for d in detail),"selected_overlap":len(old&new),"original_only":len(old-new),"risk_only":len(new-old),"unique_union":len(tasks),"new_requests_planned":len(tasks),"historical_target_cache":0,"new_vlm_requests_authorized":0,"gpu_calls":0,"detector_calls":0,"vlm_calls":0,"training_calls":0,"fit_calls":0,"gt_reads":0,"HazyDet_test_reads":0,"payload_bytes_rendered":0,"source_d1_sha256":D1_SHA,"model_sha256":sha(ROOT/"frozen/source_models.json"),"router_sha256":sha(ROOT/"frozen/router.json"),"protocol_sha256":sha(ROOT/"contracts/PROTOCOL_E11.json"),"sv_contract_sha256":sha(ROOT/"contracts/FROZEN_S_CONTRACT.json"),"route_lock_sha256":sha(out/"ROUTE_LOCK.json"),"tasks_sha256":sha(out/"SV_UNION_TASKS.jsonl"),"runtime":{"python":platform.python_version(),"numpy":np.__version__,"Pillow":PIL.__version__},"custody_before":fence,"custody_after":fence_final,"elapsed_seconds":time.monotonic()-started})
    result_manifest(out);print("M1_AND_SV_ROUTE_TASKS_LOCKED_NO_VLM",K,len(tasks),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--images",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.images,a.out)
