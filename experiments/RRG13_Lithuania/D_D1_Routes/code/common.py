from verify import *
from verify import digest as sha
import json,collections,numpy as np
from routes import ROOT
from feature_contract import D,G
ID=json.loads((ROOT/'inputs/D1_SUCCESSFUL_IDENTITY.json').read_text())
PANEL="LT_EXTERNAL"
N_GLOBAL,N_LOCAL,BATCH,N_BATCHES=420,10080,16,840
CONFIG={"imgsz":1280,"conf":.001,"iou":.6,"max_det":1000,"half":False,"resize_long":0}
def load(p):return json.loads(p.read_text())
def readl(p):
    with p.open() as f:return [json.loads(x) for x in f if x.strip()]
def lines(p,rows):
    with p.open('x') as f:
        for r in rows:f.write(json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')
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
    need(local[0]["record_type"]=="header" and local[0]["weights_sha256"]==ID["weight_sha"],"local header identity")
    need([r["query_id"] for r in local[1:]]==[r["id"] for r in rows],"local final coverage")
    need([x for x in local[1:]]==cached,"local cache/final result mismatch")
    return {"global_images":N_GLOBAL,"local_regions":N_LOCAL,"local_api_batches":N_BATCHES,"auto_retries":0}

def projection_rows(out,fr,q,by):
 # Original IDs are retained for the frozen routing tie break; groups are provenance metadata only.
 docs=[];ctx={}
 for x in q:
  f=by[x['image_id']];name=f['image_name'];w,h=int(f['width']),int(f['height'])
  r=dict(id=x['id'],panel=PANEL,split='supplementary_reference_only',image_id=f['image_id'],
         source_image_id='rgb-'+f['rgb_sha256'],image_name=name,image_path=str((out/'images'/name).resolve()),
         image_width=w,image_height=h,image_sha256=f['file_sha256'],image_rgb_sha256=f['rgb_sha256'],
         source_group_id=f['group_hint'],source_sequence_id=f['prefix'],frame_id=int(f['frame_number']),
         row=int(x['row']),col=int(x['col']),cx=float(x['cx']),cy=float(x['cy']),radius=float(x['radius']),timestamp_seconds=None)
  docs.append(r)
  item=ctx.setdefault(name,dict(panel=PANEL,width=w,height=h,frame_id=r['frame_id'],sample_id=r['image_id'],source_sequence_id=r['source_sequence_id'],source_group_id=r['source_group_id'],image_sha256=r['image_sha256'],rgb_sha256=r['image_rgb_sha256'],query_circle_ids=[]))
  item['query_circle_ids'].append(r['id'])
 return docs,dict(policy_id=PANEL+'_ZERO_AREA_BOX_POLICY_V1',images=ctx)
def globalstats(rgb):
    gray=np.asarray(rgb.convert('L'))
    small=np.asarray(rgb.resize((320,180),Image.Resampling.BILINEAR).convert('L'),dtype=np.float32)
    lap=-4*small[1:-1,1:-1]+small[:-2,1:-1]+small[2:,1:-1]+small[1:-1,:-2]+small[1:-1,2:]
    return dict(zip(G,[float(lap.var()),float(gray.mean()),float(gray.std()),float((gray<=5).mean()),float((gray>=250).mean())])),gray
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
