"""E5 CPU exact historical two-view preparation and optional, separately authorized local S-V."""
from pathlib import Path
import argparse,os,sys,collections,json,zipfile,time,traceback,math
import transport as t
from transport import require as check,ROOT,CAP,FRAMES,readj,readl,writej,writel,ix,digest,fsha
from e2_core import visual_action
IN=ROOT/'inputs'
TASKSHA='6a549ddd8d77fbc5838d36948fbfe1e85d71ef649369b5ffb38c3ddc913948c4'
LOCKSHA='7c907b16f708ba9d62b649c5d23bc186c15c4c2bf8ba8563f60e08f57b85f1a6'
def package():
    m=ROOT/'PACKAGE_SHA256SUMS';seen=set()
    for line in m.read_text().splitlines():
        h,n=line.split('  ',1);p=ROOT/n
        check(n not in seen and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT) and fsha(p)==h,'package '+n);seen.add(n)
    check({p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() or p.is_symlink()}==seen|{m.name},'extra package file')
    return fsha(m)
def fence():
    s=readj(IN/'SUMMARY.json')
    nnp=next((r.split(':',1)[1].strip() for r in Path('/proc/self/status').read_text().splitlines() if r.startswith('NoNewPrivs:')),None)
    check(os.geteuid()==os.getegid()==64211 and os.getgroups()==[] and nnp=='1','same non-root launch required')
    paths=[x['path'] for x in s['custody_after']['checks']]
    check(paths and not any(os.access(p,os.R_OK) or os.path.isdir(p) and os.access(p,os.X_OK) for p in paths),'declared E4 custody paths accessible')
    return {'uid':os.geteuid(),'checked_paths':len(paths),'readable':0,'gt_reads':0,'formal_independence':False}
def inputs():
    s=readj(IN/'SUMMARY.json')
    check(fsha(IN/'SV_UNION_TASKS.jsonl')==s['tasks_sha256']==TASKSHA and fsha(IN/'ROUTE_LOCK.json')==s['route_lock_sha256']==LOCKSHA,'E4 freeze')
    check(fsha(ROOT/'frozen/FROZEN_S_CONTRACT.json')==s['sv_contract_sha256'],'S-V contract')
    l=readj(IN/'ROUTE_LOCK.json');tasks=readl(IN/'SV_UNION_TASKS.jsonl')
    fr=ix(t.readc(IN/'FRAMES_400.csv'),'image_id');q=ix(t.readc(IN/'QUERIES_9600.csv'),'id')
    check(len(fr)==FRAMES and len(q)==len(l['D1'])==9600 and set(q)==set(l['M1'])==set(l['D1']),'E4 frames and decisions')
    old=set(l['old']);new=set(l['new'])
    check(len(old)==len(new)==l['K']==890 and len(old&new)==188 and sorted(old|new)==l['union'] and len(l['union'])==len(tasks)==CAP,'equal budget/union')
    for rank,(row,i) in enumerate(zip(tasks,l['union']),1):
        f=fr[q[i]['image_id']]
        check(row['id']==i and row['key']==i+'|S-V' and row['mode']=='NEW' and row['rank']==rank,'task identity')
        check(l['D1'][i]==l['M1'][i]=='PASS' and row['original_selected']==(i in old) and row['risk_selected']==(i in new),'task membership')
        check(row['image_id']==q[i]['image_id'] and row['image_name']==f['image_name'] and row['image_sha256']==f['file_sha256'] and row['image_rgb_sha256']==f['rgb_sha256'],'image binding')
        check(all(row[n]==float(q[i][n]) for n in ('cx','cy','radius','image_width','image_height')),'query geometry')
    for f in fr.values():
        for k in ('width','height','size_bytes'):f[k]=int(f[k])
    return fr,l,tasks
def prepare(images,run):
    import PIL,cv2,numpy as np
    pkg=package();receipt=fence()
    check((PIL.__version__,cv2.__version__,np.__version__)==('13.0.0','5.0.0','2.3.5'),'E3 runtime')
    fr,lock,tasks=inputs();groups=collections.defaultdict(list)
    for row in tasks:groups[row['image_id']].append(row)
    check(len(groups)==346,'task image count')
    check({p.name for p in images.iterdir()}=={f['image_name'] for f in fr.values()},'blind images only')
    run.mkdir(mode=0o700);views=run/'views';views.mkdir(mode=0o700)
    rows=[];audit=[]
    for j,(i,f) in enumerate(fr.items(),1):
        p=images/f['image_name']
        check(p.is_file() and not p.is_symlink() and p.stat().st_size==f['size_bytes'],'native file')
        im=t.verify_image(p.read_bytes(),f)
        audit.append({k:f[k] for k in ['image_id','file_sha256','rgb_sha256','height','width']})
        for x in groups[i]:
            req,shas=t.historical_exact(im,[x['cx'],x['cy'],x['radius']],views)
            rows.append({'key':x['key'],'rank':x['rank'],'mode':'NEW','image_shas':shas,'payload_sha':digest(req)})
        if j%50==0:print('verified images',j,'prepared',len(rows),flush=True)
    rows.sort(key=lambda x:x['rank']);check([x['key'] for x in rows]==[x['key'] for x in tasks],'preparation order')
    writel(run/'PREPARED_REQUESTS.jsonl',rows);writel(run/'FRAME_AUDIT.jsonl',audit)
    writej(run/'PREFLIGHT.json',dict(status='CPU_PREFLIGHT_PASS',phase='RRG-11E5',package_sha256=pkg,verified_frames=len(fr),images_with_tasks=len(groups),rendered_exact=len(rows),logical_per_arm=890,unique_union=CAP,historical_sv_payloads_verified=0,cache=0,tasks_sha256=TASKSHA,route_lock_sha256=LOCKSHA,prepared_requests_sha256=fsha(run/'PREPARED_REQUESTS.jsonl'),frame_audit_sha256=fsha(run/'FRAME_AUDIT.jsonl'),pillow=PIL.__version__,cv2=cv2.__version__,numpy=np.__version__,model=t.MODEL,revision=t.REV,gt_reads=0,vlm_calls=0,detector_calls=0,training=0,custody=receipt))
    prepared_for_run(run)
    print('PREPARED_AND_REVERIFIED_NO_INFERENCE',CAP,flush=True)
def check_prepared(rows,tasks):
    check(len(rows)==len(tasks) and len(ix(rows))==len(rows),'prepared roster')
    for row,task in zip(rows,tasks):
        check((row['key'],row['rank'],row['mode'])==(task['key'],task['rank'],'NEW') and len(row['image_shas'])==2,'prepared order/geometry')
def prepared_for_run(run):
    pkg=package();fr,l,tasks=inputs();p=readj(run/'PREFLIGHT.json')
    check(p['status']=='CPU_PREFLIGHT_PASS' and p['package_sha256']==pkg and p['tasks_sha256']==TASKSHA and p['route_lock_sha256']==LOCKSHA and p['rendered_exact']==CAP and p['verified_frames']==400,'CPU preflight')
    check(fsha(run/'FRAME_AUDIT.jsonl')==p['frame_audit_sha256'] and fsha(run/'PREPARED_REQUESTS.jsonl')==p['prepared_requests_sha256'],'prepared hashes')
    a=ix(readl(run/'FRAME_AUDIT.jsonl'),'image_id');check(set(a)==set(fr),'frame coverage')
    for i,x in a.items():check(all(v==fr[i][k] for k,v in x.items()),'frame audit identity')
    rows=readl(run/'PREPARED_REQUESTS.jsonl');check_prepared(rows,tasks)
    for r in rows:t.load_request(run,r)
    return tasks,tasks,{},ix(rows)
def compose(lock,answers):
    check(set(answers)==set(lock['union']),'response domain')
    old=set(lock['old']);new=set(lock['new']);out=[]
    for i in sorted(lock['D1']):
        d=lock['D1'][i];m=lock['M1'][i]
        check(d==m or (d=='PASS' and m=='CONFIRM'),'M1 monotonicity')
        if i in answers:check(m=='PASS' and answers[i] in ('yes','no','unsure','invalid'),'selected action')
        out.append({'id':i,'image_id':lock['image_id'][i],'D1':d,'M1':m,'ORIGINAL_M1_SV':visual_action(answers[i]) if i in old else m,'M1_RISK_SV':visual_action(answers[i]) if i in new else m})
    return out
def finalize(run):
    fr,lock,tasks=inputs()
    status=readj(run/'RUN_STATUS.json')
    check(status['status']=='COMPLETE' and status['actual_attempts']==status['recorded_responses']==CAP and status['new_retry_count']==0 and status['resource_release']['stopped'],'run incomplete')
    c=readj(run/'RUN_CONTRACT.json')
    check(c['e4_tasks_sha256']==TASKSHA and c['package_sha256']==package() and c['preflight_sha256']==fsha(run/'PREFLIGHT.json') and c['model_identity_sha256']==fsha(run/'MODEL_IDENTITY.json') and c['max_new_attempts']==CAP and c['cache']==0,'run chain')
    a=readl(run/'ATTEMPTS.jsonl');b=readl(run/'RESULTS.jsonl');pp=readl(run/'PREPARED_REQUESTS.jsonl');check_prepared(pp,tasks)
    check(len(a)==len(b)==CAP,'attempts/responses')
    answer={};records=[];ch=digest(c)
    for j,(task,x,y,p) in enumerate(zip(tasks,a,b,pp)):
        check(task['key']==x['key']==y['key']==p['key'] and x['rank']==task['rank'] and x['contract_sha']==ch and x['payload_sha']==p['payload_sha'] and x['image_shas']==p['image_shas'],'request ledger binding')
        val=t.validate_result(x,y);check(j or val['valid'],'smoke invalid')
        z=val['answers']['answer'];answer[task['id']]=z;records.append({'id':task['id'],'answer':z,'rank':task['rank'],'key':task['key'],'valid':val['valid']})
    actions=compose(lock,answer)
    writel(run/'SV_ANSWERS.jsonl',records);writel(run/'ACTIONS_9600.jsonl',actions)
    writej(run/'PREDICTION_LOCK.json',dict(status='E5_LOCKED_NO_GT',scope='SUPPLEMENTARY_ONLY',tasks_sha256=TASKSHA,route_lock_sha256=LOCKSHA,actions_sha256=fsha(run/'ACTIONS_9600.jsonl'),responses_sha256=fsha(run/'RESULTS.jsonl'),attempts_sha256=fsha(run/'ATTEMPTS.jsonl'),answers_sha256=fsha(run/'SV_ANSWERS.jsonl'),actual_requests=CAP,logical_per_arm=890,overlap=188,unique_union=CAP,cache=0,retries=0,detector_calls=0,training_calls=0,fit_calls=0,gt_reads=0,answer_counts=dict(collections.Counter(answer.values())),actions={k:dict(collections.Counter(r[k] for r in actions)) for k in ['D1','M1','ORIGINAL_M1_SV','M1_RISK_SV']},custody=fence()))
def worker(a):
    package();fence()
    if a.mode=='prepare':prepare(a.images,a.run);return
    check(a.confirm_execute=='E5_1592' and a.approval_reference.strip(),'E5 GPU not approved')
    t.infer(a);finalize(a.run)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','infer']);p.add_argument('--run',type=Path,required=True);p.add_argument('--images',type=Path);p.add_argument('--model-dir',type=Path);p.add_argument('--gpu-index',type=int,default=0);p.add_argument('--confirm-execute',default='');p.add_argument('--approval-reference',default='')
    worker(p.parse_args())
