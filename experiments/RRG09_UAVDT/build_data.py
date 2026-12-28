#!/usr/bin/env python3
"""Build once from the verified source artifacts; never run this on server to reselect."""
import argparse, csv, hashlib, io, json, zipfile
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
HASHES={"original":"8d4a63288a894a3eab97145b8a6fc969f9f8ee58b39f2c24d4ef9fb62afa9ecb",
"transfer":"18f344b56ef0744309c791cc450caca9d12883474db990d3221011b8ccd700e5",
"replay":"dbaa398c9fa0cba900c89c12714e4b3fe482a953ce7ec209f21a4a2aa41500b4",
"route":"6986b66bde287437234134d1f053d6034d87ebe40218430475246422ef86e984",
"phase1b":"17e78fea978b66b3786dd25adedc540ab060d23393c99773babe861a07566dcc"}
def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def digest(x):return sha(canon(x).encode())
def js(z,n):return json.loads(z.read(n))
def jl(z,n):return [json.loads(l) for l in z.open(n)]
def cs(z,n):return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
def ix(rows,k='id'):
    d={r[k]:r for r in rows};req(len(d)==len(rows),'duplicate '+k);return d
def wj(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def wl(p,rows):p.write_text(''.join(canon(r)+'\n' for r in rows))
def wc(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def build(a):
    zs={}
    for k,h in HASHES.items():
        p=getattr(a,k);req(fsha(p)==h,k+' zip SHA');zs[k]=zipfile.ZipFile(p)
        req(len(set(zs[k].namelist()))==len(zs[k].namelist()),k+' duplicate zip entry')
    o,t,r,s,b=(zs[k] for k in HASHES)
    lock=js(o,'run/ROUTE_LOCK.json');pre=js(o,'run/PREPARED.json');rlock=js(s,'results/selection_lock.json')
    for file,h in [('run/D1_MANIFEST.jsonl',lock['d1_manifest_sha']),('run/D1_FROZEN_ACTIONS.jsonl',lock['d1_frozen_actions_sha']),('run/GT_EVALUATION_ONLY.jsonl',pre['gt_sha']),('run/FRAME_MANIFEST.csv',pre['frame_manifest_sha']),('run/VISUAL_TASKS.jsonl',lock['tasks_sha']),('logs/ACTUAL_LAUNCH.json',js(o,'run/VISUAL_RUN_CONTRACT.json')['launch_sha'])]:
        req(sha(o.read(file))==h,'source SHA '+file)
    req(sha(s.read('results/selection_no_labels.csv'))==rlock['selection_sha256']=='958fbb1cdc565b70bb960fbfd40285155504446bb4898ec37fa51e0982dcf8d1','selection hash')
    sel=[x for x in cs(s,'results/selection_no_labels.csv') if x['method']=='M1_RISK']
    req(len(sel)==2299 and [int(x['rank']) for x in sel]==list(range(1,2300)),'selection rank')
    selected=[x['id'] for x in sel];req(len(set(selected))==2299,'duplicates')
    m=ix(jl(o,'run/D1_MANIFEST.jsonl'));d1=ix(jl(o,'run/D1_FROZEN_ACTIONS.jsonl'))
    f=ix(cs(o,'run/FRAME_MANIFEST.csv'),'frame_id')
    pfile='results/RRG05_UAVDT_Results/predictions_no_labels.csv'
    req(sha(t.read(pfile))==js(t,'results/RRG05_UAVDT_Results/STATUS.json')['predictions_sha256'],'transfer pred SHA')
    p=ix(cs(t,pfile))
    req(sha(r.read('results/predictions_no_labels.csv'))==js(r,'results/STATUS.json')['predictions_sha256'],'replay pred SHA')
    old=ix(cs(r,'results/predictions_no_labels.csv'))
    req(len(m)==24000 and set(m)==set(d1)==set(p)==set(old) and len(f)==1000,'rosters')
    thresholds=[float(x) for x in rlock['frozen_thresholds']]
    pool=[i for i in p if p[i]['d1_action']=='PASS' and p[i]['M1_majority']=='PASS']
    score=lambda i:sum(float(p[i]['M1_risk'+str(j)])/thresholds[j-1] for j in range(1,6))/5
    req(len(pool)==13220 and selected==sorted(pool,key=lambda i:(-score(i),i))[:2299],'selection risk rank replay')
    s0=set(lock['s0']);wide=set(lock['wide'])
    histcontract=js(o,'run/VISUAL_RUN_CONTRACT.json')
    attempts=ix(jl(o,'run/VISUAL_ATTEMPTS.jsonl'),'key');res=ix(jl(o,'run/VISUAL_RESULTS.jsonl'),'key')
    tasks=ix(jl(o,'run/VISUAL_TASKS.jsonl'),'key')
    expected={i+'|U' for i in wide}|{i+'|'+arm for i in s0 for arm in ('S-H','S-V')}
    req(len(expected)==9600 and set(attempts)==set(res)==set(tasks)==expected,'historical ledger domain')
    for k in expected:
        x=res[k];aa=attempts[k];body=json.loads(x['response_text']);ch=body['choices'][0]
        req(aa['contract_sha']==digest(histcontract) and x['attempt_sha']==digest(aa) and x['http_status']==200 and body['model']=='qwen3vl_8b' and len(body['choices'])==1 and x['raw']==ch['message']['content'] and ch['finish_reason']==x['finish_reason']=='stop' and x['parsed']=={'valid':True,'answers':json.loads(x['raw']),'reason':'ok'} and set(x['parsed']['answers'])=={'answer'} and x['parsed']['answers']['answer'] in ('yes','no','unsure'),'cache record '+k)
    req(len(set(selected)&s0)==441,'cache count')
    base=[]
    for i in sorted(m):
        x=m[i];z=p[i];h=old[i];im=f[x['image_id']]
        req(x['source_group_id']==z['source_group_id']==h['group']==im['source_group_id'] and x['image_sha256']==im['image_file_sha256'] and x['image_rgb_sha256']==im['rgb_sha256'] and (x['image_width'],x['image_height'])==(int(im['width']),int(im['height'])),'image identity '+i)
        req(z['d1_action']==d1[i]['action']==h['D1'] and z['M1_majority']==h['M1'] and h['M1']==('CONFIRM' if h['D1']=='PASS' and int(z['M1_votes'])>=3 else h['D1']),'base match')
        req((h['narrow']=='True')==(i in s0) and (h['wide']=='True')==(i in wide),'old membership')
        sv=res[i+'|S-V']['parsed']['answers']['answer'] if i in s0 else 'invalid'
        oldaction=({'yes':'NONPASS','no':'PASS','unsure':'CONFIRM'}[sv] if i in s0 and h['M1']=='PASS' else h['M1'])
        req(h['sv']==sv and h['M1_plus_SV_visual']==oldaction,'old combined action')
        base.append({'id':i,'group':h['group'],'image_id':x['image_id'],'cohort':im['cohort'],'D1':h['D1'],'M1':h['M1'],'ORIGINAL':oldaction,'U':h['U'],'S':h['S'],'U-wide':h['U-wide']})
    q=[];cached=[];new=[];view_ref=[]
    for rank,i in enumerate(selected,1):
        x=m[i];row={k:x[k] for k in ('id','image_id','image_name','image_sha256','image_rgb_sha256','image_width','image_height','cx','cy','radius')}
        row.update(rank=rank,key=i+'|S-V',mode='CACHE' if i in s0 else 'NEW')
        q.append(row)
        if i in s0:cached.append({'key':row['key'],'attempt':attempts[row['key']],'result':res[row['key']]})
        else:new.append({'key':row['key'],'id':i,'rank':rank})
        if i in wide:view_ref.append({'id':i,'key':i+'|U','image_shas':attempts[i+'|U']['image_shas']})
    req(len(new)==1858 and len(cached)==441,'new/cache counts')
    frames=[{'image_id':x['frame_id'],'image_name':x['frame_id']+'.jpg','image_member':x['image_member'],'file_sha256':x['image_file_sha256'],'rgb_sha256':x['rgb_sha256'],'width':int(x['width']),'height':int(x['height'])} for x in f.values()]
    # Inference artifacts contain no GT labels, risk scores, review verdicts, or GT.
    wl(ROOT/'inference/frames.jsonl',frames);wl(ROOT/'inference/selection.jsonl',q);wl(ROOT/'inference/new_tasks.jsonl',new)
    wl(ROOT/'inference/cache.jsonl',cached);wl(ROOT/'inference/historical_view_hashes.jsonl',view_ref)
    wj(ROOT/'inference/original_visual_contract.json',histcontract);wc(ROOT/'evaluation_only/baseline_actions.csv',base)
    gt=ix(jl(o,'run/GT_EVALUATION_ONLY.jsonl'));req(set(gt)==set(m),'GT IDs')
    labels=[{'id':i,'label':gt[i]['car_truck_bus'],'group':gt[i]['group_id'],'cohort':gt[i]['cohort']} for i in sorted(gt)]
    req(Counter(x['label'] for x in labels)=={'positive':3273,'negative':14101,'unresolved':6626},'GT totals')
    req(all(gt[z['id']]['group_id']==z['group'] and gt[z['id']]['cohort']==z['cohort'] for z in base),'GT group/cohort')
    for method,counts in [('D1',(122,10915,2354)),('M1',(101,10847,2272)),('ORIGINAL',(87,10742,2187)),('U',(104,10480,None)),('S',(98,10444,None)),('U-wide',(101,10348,None))]:
        c=Counter(gt[z['id']]['car_truck_bus'] for z in base if z[method]=='PASS')
        req(all(v is None or c[l]==v for v,l in zip(counts,('positive','negative','unresolved'))),'baseline '+method)
    wc(ROOT/'evaluation_only/labels.csv',labels)
    prefix='DropJudge_UAVDT_Replication_1p0_20261214/frozen_reference/'
    contract=js(o,prefix.replace('frozen_reference/','')+'FROZEN_S_CONTRACT.json')
    req(sha(o.read(prefix.replace('frozen_reference/','')+'FROZEN_S_CONTRACT.json'))=='ffc6c88d74a6b80af8efc783c11dcc9ac18836e2cd1258d67aa2bcc7b06f1ab3','SV contract SHA')
    (ROOT/'frozen/FROZEN_S_CONTRACT.json').write_bytes(o.read(prefix.replace('frozen_reference/','')+'FROZEN_S_CONTRACT.json'))
    for name in ('code3/__init__.py','code3/core.py','code3/prepare.py','code3/runners.py','e2_core.py','run_e2_train_reference.py','TRAIN_ACTUAL_LAUNCH.json'):
        bb=o.read(prefix+name)
        if name in contract['references']:req(sha(bb)==contract['references'][name]['sha256'],'frozen file '+name)
        (ROOT/'frozen'/name).write_bytes(bb)
    (ROOT/'frozen/UAVDT_ACTUAL_LAUNCH.json').write_bytes(o.read('logs/ACTUAL_LAUNCH.json'))
    sampling=[l for l in o.read('logs/vllm.log').decode(errors='replace').splitlines() if 'non-default args:' in l or 'Default sampling parameters' in l]
    req(len(sampling)>=2,'original sampling context');(ROOT/'frozen/UAVDT_SAMPLING_LOG.txt').write_text('\n'.join(sampling)+'\n')
    bp='DropJudge_VehiclePrompt_Phase1B_Results_20261216/'
    for n in ('OFFICIAL_MODEL_METADATA.json','MODEL_RESTORE_AUDIT.json','MODEL_LAUNCH_RECORD.json'):
        (ROOT/'frozen'/n).write_bytes(b.read(bp+n))
    mm=js(b,bp+'OFFICIAL_MODEL_METADATA.json');ma=js(b,bp+'MODEL_RESTORE_AUDIT.json')
    req(mm['resolved_revision']==ma['revision']==contract['revision'] and ma['all_four_shard_sha256_verified_after_download'],'weight history')
    for a in ma['restored_shard_verifications']:req(a['official_lfs_sha256']==mm['files'][a['filename']]['official_lfs_sha256'] and a['size_bytes']==mm['files'][a['filename']]['size_bytes'] and a['remote_sha256_verified'],'official hash history')
    meta={'status':'CPU_PACKAGE_BUILT_NOT_INFERRED','sources_sha256':HASHES,'selection_source_sha256':rlock['selection_sha256'],'frames':1000,'total_queries':24000,'selection_count':2299,'new_count':1858,'cached_count':441,'historical_U_view_hash_checks':len(view_ref),'model_revision':contract['revision'],'new_actual_vlm_requests':0,'historical_records_verified':9600,'all_original_labels_used_only_in_evaluation_artifacts':True}
    wj(ROOT/'BUILD_STATUS.json',meta);print(json.dumps(meta,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in HASHES:ap.add_argument('--'+k,type=Path,required=True)
    build(ap.parse_args())
