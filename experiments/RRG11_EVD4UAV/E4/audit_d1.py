"""Read only the locked, label-free D1 result; reconstruct original RRG05 detector features and S0."""
import argparse,collections,csv,hashlib,io,json,math,zipfile
from pathlib import Path
from feature_contract import shape_boxes,detector,D,T
from route_eval import router_contract,need
from frozen.qsvr_v2_router import routed_ids,error_score
ROOT=Path(__file__).resolve().parent
D1_SHA="b01af2309550c7189fa4d6df4dc824e85779d9e8dc84977a2987b34efb3b1783"
PREFIX="work/results/EVD4UAV_SUPPLEMENTARY/"
WEIGHT="88fc906bfa1fb77f3e027f1ba6914d5b716e230f546ecee2d0a04b6e48d0a304"
EXPECT={"PASS":7007,"NONPASS":2257,"CONFIRM":336}
RF=("margin","presence_disagreement","class_disagreement","low_conf_evidence","min_box_area_ratio_4r_sq","boundary_gap_norm","crop_padding_ratio","quality")
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))
def write_json(p,x):
    with Path(p).open("x",encoding="utf8") as f:f.write(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def write_lines(p,rows):
    with Path(p).open("x",encoding="utf8") as f:
        for r in rows:f.write(canonical(r)+"\n")
def read_lines(z,n):
    with z.open(n) as f:
        for line in f:
            if line.strip():yield json.loads(line)
def idx(rows,k):
    d={}
    for r in rows:
        need(r[k] not in d,"duplicate "+str(r[k]));d[r[k]]=r
    return d
def roster():
    spec=json.loads((ROOT/"contracts/PREFLIGHT_SPEC.json").read_text())
    ff=ROOT/"roster/FRAMES_400.csv";qq=ROOT/"roster/QUERIES_9600.csv"
    need((sha(ff),sha(qq))==(spec["projected_roster"]["frames_sha256"],spec["projected_roster"]["queries_sha256"]),"roster digest")
    with ff.open(newline="") as f:frames=idx(csv.DictReader(f),"image_id")
    with qq.open(newline="") as f:queries=idx(csv.DictReader(f),"id")
    need(len(frames)==400 and len(queries)==9600 and set(collections.Counter(r["image_id"] for r in queries.values()).values())=={24},"panel shape")
    return frames,queries
def audit_archive(z):
    names=z.namelist();need(len(names)==len(set(names)),"duplicate members")
    expected={}
    for line in z.read("RESULT_SHA256SUMS").decode().splitlines():
        h,n=line.split("  ",1);need(n not in expected,"duplicate manifest");expected[n]=h
    need(len(expected)==35 and set(names)==set(expected)|{"RESULT_SHA256SUMS"},"D1 archive member roster")
    for n,h in expected.items():
        with z.open(n) as f:need(hashlib.file_digest(f,"sha256").hexdigest()==h,"D1 member hash "+n)
    return expected
def check_cache(archive,out):
    need(sha(archive)==D1_SHA,"locked D1 archive SHA")
    frames,queries=roster();rc=router_contract()
    with zipfile.ZipFile(archive) as z:
        manifest=audit_archive(z)
        st=json.loads(z.read("RUN_STATUS.json"));need(st["status"]=="D1_COMPLETE_LOCKED_NO_GT_NO_M1_NO_VLM" and st["gt_reads"]==0 and st["model_calls_vlm"]==0,"D1 run scope")
        need(st["coverage"]=={"global_images":400,"local_regions":9600,"local_api_batches":800,"auto_retries":0},"D1 coverage")
        pred=idx(read_lines(z,PREFIX+"C0_D1_PREDICTIONS.jsonl"),"id")
        # Discard large candidate details after parsing; raw detections are used for M1.
        keep=("id","image_id","image_sha256","image_rgb_sha256","cx","cy","radius","d1_valid","global_anomaly","local_anomaly","score_d1","score_global","score_local",*RF)
        feats=idx(({k:r[k] for k in keep} for r in read_lines(z,PREFIX+"D1_FEATURES.jsonl")),"id")
        route=idx(read_lines(z,PREFIX+"ROUTER_SELECTION.jsonl"),"id")
        need(set(pred)==set(feats)==set(route)==set(queries),"locked D1 identities")
        lock=json.loads(z.read(PREFIX+"ROUTER_FREEZE.json"))
        for k,n in (("d1_features_sha256","D1_FEATURES.jsonl"),("d1_predictions_sha256","C0_D1_PREDICTIONS.jsonl"),("router_selection_sha256","ROUTER_SELECTION.jsonl"),("selected_ids_sha256","C2_SELECTED_IDS.txt")):
            need(lock[k]==manifest[PREFIX+n],"router freeze member "+n)
        need(lock["contains_ground_truth"] is False and lock["selected_ids"]==960 and lock["review_cap"]==960,"S0 freeze")
        prior_s0=z.read(PREFIX+"C2_SELECTED_IDS.txt").decode().splitlines()
        need(len(prior_s0)==len(set(prior_s0))==960,"S0 list")
        gd=json.loads(z.read("work/run/global.json"))
        cfg={"weights_sha256":WEIGHT,"imgsz":1280,"conf":.001,"iou":.6,"max_det":1000,"resize_long":0,"half":False,"synthetic":False,"coordinates":"original image pixels, top-left xywh"}
        need(all(gd.get(k)==v for k,v in cfg.items()),"global frozen detector config")
        need(set(gd["images"])=={f["image_name"] for f in frames.values()},"global image roster")
        global_boxes={}
        for n,bs in gd["images"].items():
            g,count=shape_boxes(bs);need(count==0,"filtered global cache contains zero box");global_boxes[n]=g
        an=idx(read_lines(z,"work/run/global_audit/global_anomaly_images.jsonl"),"image_name")
        need(len(an)==14,"global anomaly frame count")
        for n,r in an.items():need(set(r["query_circle_ids"])=={q["id"] for q in queries.values() if q["image_id"]==r["image_id"]},"anomaly query scope")
        lx=read_lines(z,"work/run/local.jsonl");head=next(lx)
        need(head["contains_ground_truth"] is False and head["synthetic"] is False and head["weights_sha256"]==WEIGHT and head["source_export_sha256"]==manifest["work/run/global.json"],"local cache binding")
        need(head["class_ids"]==list(range(1,11)) and head["schema"]=="dropjudge.detector_boxes.v1" and head["crop_protocol"]=="code2_fixed_4r_512_raw" and head["batch_scheduling"]["batch_size"]==16,"local crop contract")
        # Exact local digest includes staged model path and batch; compare actual
        # semantics and recompute digest, do not expect UAVDT's path-dependent digest.
        config={"detector":"ultralytics-local","weights_sha256":WEIGHT,"imgsz":1280,"conf":.001,"iou":.6,"max_det":1000,"half":False,"resize_long":0,"model_source_path":"/var/tmp/DropJudge_RRG11E3_CustodyHost_Run_V2/assets/best.pt","batch":16}
        need(hashlib.sha256(canonical(config).encode()).hexdigest()==head["detector_config_sha256"],"local path-bound config SHA")
        need(head["export_script_sha256"]==manifest["work/vendor/d1_batch_export.py"],"local exporter hash")
        output=[];seen=set();packed=[];err=0.;counts=collections.Counter()
        for l in lx:
            k=l["query_id"];need(k in queries and k not in seen,"local roster");seen.add(k)
            q=queries[k];f=frames[q["image_id"]];p=pred[k];d=feats[k];rr=route[k]
            x,y,r=(float(q[t]) for t in ("cx","cy","radius"))
            need(all(a["image_id"]==q["image_id"] and a["image_sha256"]==f["file_sha256"] for a in (l,p,d)),"source identity "+k)
            need(p["image_rgb_sha256"]==d["image_rgb_sha256"]==f["rgb_sha256"],"RGB identity")
            need(l["source_image_id"]=="rgb-"+f["rgb_sha256"] and (l["image_width"],l["image_height"])==(int(f["width"]),int(f["height"])) and l["valid"] is True,"local image binding")
            cm=l["crop_metadata"]
            need(cm["query"]==[x,y,r]==[d["cx"],d["cy"],d["radius"]]==[p["cx"],p["cy"],p["radius"]] and cm["output_size"]==[512,512] and cm["view_protocol"]=="code2.fixed_4r_512.bilinear_mean_padding.v1","geometry "+k)
            need(all(abs(a-b)<=1e-9 for a,b in zip(cm["source_window_xyxy"],[x-2*r,y-2*r,x+2*r,y+2*r])),"crop window")
            lb,lz=shape_boxes(l["boxes"],True,cm);ga=f["image_name"] in an;la=bool(lz);valid=not(ga or la)
            need(all(a["global_anomaly"]==ga and a["local_anomaly"]==la for a in (p,d,rr)) and p["d1_valid"]==d["d1_valid"]==valid,"anomaly binding")
            dv=detector(global_boxes[f["image_name"]],lb,x,y,r,1-float(cm["observed_pixel_fraction"]))
            a="CONFIRM" if not valid else "PASS" if dv["score_d1"]<=T else "NONPASS"
            need(p["action"]==a,"D1 action mismatch "+k)
            # Historical Router file is binary eligibility, not the true three-state
            # baseline. Its NONPASS marker also covers fail-closed CONFIRM.
            need(rr["d1_action"]==("PASS" if a=="PASS" else "NONPASS"),"router eligibility mismatch "+k)
            if a!="PASS":need(not rr["router_selected"] and rr["router_error_score"]==0 and rr["router_triggers"]=={},"blocked router selection")
            if valid:
                for dk,fk in (("score_d1","score_d1"),("global_score","score_global"),("local_score","score_local"),("crop_padding_ratio","crop_padding_ratio")):
                    diff=abs(dv[dk]-d[fk]);err=max(err,diff);need(diff<=1e-9,"detector feature mismatch "+k+" "+dk)
                need(abs(p["score_d1"]-dv["score_d1"])<=1e-9,"prediction score")
            if a=="PASS":
                rf={k:d[k] for k in RF}
                rf["quality"]={"quality_flags":rf["quality"]["quality_flags"]}
                score=dv["score_d1"]
                # Frozen D1 score is preserved; recomputed score agrees to tolerance.
                # For M1 the RRG05 detector computation supplies all seven features.
                need(score==d["score_d1"],"exact D1 score required for risk tie ordering")
                pack={"id":k,"d1_valid":True,"score_d1":score,**rf}
                s,tr=error_score(pack,rc["params"],rc["weights"])
                need(s==rr["router_error_score"] and tr==rr["router_triggers"],"frozen router disagreement "+k)
                output.append({"id":k,"image_id":q["image_id"],"d1_action":a,"d1_valid":True,"score_d1":score,"detector_features":dv,"router_features":rf})
            else:
                pack={"id":k,"d1_valid":False,"score_d1":None}
                output.append({"id":k,"image_id":q["image_id"],"d1_action":a,"d1_valid":valid,"score_d1":p["score_d1"] if valid else None,"detector_features":None,"router_features":None})
            packed.append(pack);counts[a]+=1
        need(seen==set(queries) and dict(counts)==EXPECT,"D1 final coverage")
        s0=routed_ids(packed,rc["params"],rc["weights"])
        need(s0==set(prior_s0)=={k for k,v in route.items() if v["router_selected"]},"S0 exact replay")
        # Roster order, deterministic across machines.
        byid=idx(output,"id")
        write_lines(out/"D1_BLIND_CACHE.jsonl",(byid[k] for k in queries))
        (out/"S0_960.txt").write_text("".join(k+"\n" for k in sorted(s0)),encoding="utf8")
        result={"status":"D1_CACHE_AND_S0_REPLAY_PASS","source_archive_sha256":D1_SHA,"source_manifest_members":len(manifest),"images":400,"regions":9600,"D1_actions":dict(counts),"s0_count":len(s0),"max_valid_score_padding_recompute_abs_error":err,"global_anomaly_images":len(an),"local_anomaly_regions":0,"router_binary_nonpass_includes_confirm":336,"cache_sha256":sha(out/"D1_BLIND_CACHE.jsonl"),"s0_sha256":sha(out/"S0_960.txt"),"protected_paths":[r["path"] for r in st["custody"]["known_paths_read_checks"]],"source_scope":"SUPPLEMENTARY_REFERENCE_ONLY","gt_reads":0,"gpu_calls":0,"detector_calls":0,"vlm_calls":0,"fit_calls":0}
        write_json(out/"CACHE_AUDIT.json",result);print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--d1",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args();check_cache(a.d1,a.out)
