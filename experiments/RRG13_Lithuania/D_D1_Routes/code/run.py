"""Default prepare mode is CPU only. Execution requires separate explicit approval."""
import argparse,importlib.metadata as md,os,sys,time,subprocess,traceback,shutil,zipfile
from common import *
from analyze import compute
from route_eval import router_contract,model_contract
sys.path.insert(0,str(ROOT))
from dropjudge_code2.views import crop_geometry
PANEL_MANIFEST='f71c88eb17c60de0a4b659cfcb8bea44a1319b44001062a08f1613c7304ea19c'
DEFAULT=Path('/var/tmp/DropJudge_RRG11E3_CustodyHost_Run_V2/assets')
APPROVAL='D1_ONLY_420_FULL_10080_LOCAL_840_BATCH_ZERO_RETRY'
def verify_tree(p):
    need(not any(a.is_symlink() for a in p.rglob('*')),'symlink')
    need((p/'MANIFEST.sha256').read_text()==manifest(p),'manifest '+str(p))
def projection(panel,d):
    need(digest(panel/'MANIFEST.sha256')==PANEL_MANIFEST,'panel manifest identity')
    verify_tree(panel);check(panel)
    need(digest(panel/'PANEL_LOCK.json')==digest(ROOT/'inputs/PANEL_LOCK.json'),'panel lock')
    fr=read(panel/'FRAMES.csv');q=read(panel/'QUERIES.csv')
    rows,ctx=projection_rows(panel,fr,q,{r['image_id']:r for r in fr})
    plan=batch_plan(rows)
    need(len(rows)==10080 and len(plan)==840 and list(map(len,plan))==[16,8]*420,'batch schedule')
    for a in rows:
        need(crop_geometry((1280,720),(a['cx'],a['cy'],a['radius']))['circle_fully_visible'],'crop geometry')
    d.mkdir();lines(d/'D1_MANIFEST.jsonl',rows);save(d/'context.json',ctx)
    lines(d/'names.jsonl',[dict(image=f['image_name']) for f in fr])
    save(d/'plan.json',dict(global_images=420,local_slots=10080,local_batches=840,batch_ids=plan))
    return rows
def environment(a,d):
    need(os.geteuid()==64211,'use host UID 64211')
    versions={k:md.version(k).split('+')[0] for k in ('numpy','Pillow','ultralytics','torch')}
    need(versions==dict(numpy='2.3.5',Pillow='13.0.0',torch='2.9.0',ultralytics='8.4.203'),str(versions))
    import cv2,PIL
    need((np.__version__,PIL.__version__,cv2.__version__)==('2.3.5','13.0.0','5.0.0'),'image runtime mismatch')
    versions['opencv']=cv2.__version__
    w=a.weights.resolve();need(w.is_file() and digest(w)==ID['weight_sha'],'D1 checkpoint SHA')
    libs=d/'deps/plateau';libs.mkdir(parents=True);(libs/'__init__.py').touch()
    paths={}
    for name,h in ID['dependencies'].items():
        n=Path(name).name
        if n=='views.py':
            src=ROOT/'dropjudge_code2/views.py';need(digest(src)==h,'views')
        else:
            opts=[a.assets/n,a.assets/'plateau'/n,a.assets/'source/plateau'/n]
            if a.assets.is_dir():opts.extend(sorted(a.assets.glob('**/plateau/'+n)))
            src=next((v for v in opts if v.is_file() and digest(v)==h),None)
            need(src is not None,'missing exact dependency '+n+' under '+str(a.assets))
            shutil.copyfile(src,libs/n);need(digest(libs/n)==h,n)
        paths[n]=dict(path=str(src),sha256=h)
    return dict(python=sys.version,uid=os.geteuid(),versions=versions,dependencies=paths,checkpoint_sha256=digest(w))
def child(args,e,log):
    with log.open('x') as f:
        f.write(json.dumps(list(map(str,args)))+'\n');f.flush()
        r=subprocess.run(list(map(str,args)),env=e,stdout=f,stderr=subprocess.STDOUT)
        f.write('\nexit='+str(r.returncode)+'\n')
    need(not r.returncode,'stage failed '+log.name)
def check_authority(a):
    if a.mode=='prepare':need(a.approval is None,'no approval needed for prepare');return
    need(a.mode=='run' and a.approval==APPROVAL,'separate explicit D1 approval required')
def archive(o):
    path=o.with_name(o.name+'.zip')
    files=[p for p in sorted(o.rglob('*')) if p.is_file() and not p.is_symlink() and p.suffix in {'.log','.json','.jsonl','.txt','.csv','.sha256','.py'} and not any(k in p.parts for k in ['yolo_config','__pycache__','deps'])]
    m=''.join(digest(p)+'  '+p.relative_to(o).as_posix()+'\n' for p in files)
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:z.write(p,p.relative_to(o))
        z.writestr('RESULT_SHA256SUMS',m)
    with zipfile.ZipFile(path) as z:
        need(z.testzip() is None,'CRC')
        for l in m.splitlines():
            h,n=l.split('  ',1)
            with z.open(n) as f:need(hashlib.file_digest(f,'sha256').hexdigest()==h,'result identity')
    with Path(str(path)+'.sha256').open('x') as f:f.write(digest(path)+'  '+path.name+'\n')
    print(path,digest(path))
def run(a):
    check_authority(a)
    panel=a.blind.resolve();out=a.out.resolve()
    need(panel.is_dir() and not out.is_relative_to(panel) and not out.is_relative_to(ROOT),'separate output needed')
    need(not any(Path(str(out)+s).exists() for s in ('','.zip','.zip.sha256')),'new output needed')
    out.mkdir(parents=True);start=time.monotonic()
    st=dict(phase='RRG-13D-LT',mode=a.mode,status='BLOCKED',stage='verify',Qwen_calls=0,gt_reads=0,retries=0)
    try:
        verify_tree(ROOT);st['package_manifest']=digest(ROOT/'MANIFEST.sha256')
        router_contract();model_contract()
        d=out/'projection';rows=projection(panel,d)
        st['panel_manifest']=PANEL_MANIFEST
        st['stage']='runtime';st['runtime']=environment(a,out)
        work=out/'work';shutil.copytree(ROOT/'historical',work);rr=work/'run';rr.mkdir()
        e=dict(os.environ,CUDA_VISIBLE_DEVICES='',YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
          DROPJUDGE_P1_SOURCE=str(out/'deps'),QSVR_AUDIT_CONTEXT_PATH=str(d/'context.json'),YOLO_CONFIG_DIR=str(out/'yolo_config'),DJ_LT_CODE2=str(ROOT),DJ_LT_WEIGHTS=str(a.weights.resolve()),DJ_WEIGHT_SHA=ID['weight_sha'])
        py=[sys.executable,'-B']
        st['stage']='entry_check'
        for src in ['vendor/export_dets_external.py','vendor/d1_batch_export.py','scripts/score_and_route.py']:
            child([*py,work/src,'--help'],e,out/(Path(src).stem+'_help.log'))
        if a.mode=='prepare':
            st.update(status='CPU_READY_NO_INFERENCE',stage='done')
        else:
            st['stage']='resource_check';e['CUDA_VISIBLE_DEVICES']='0'
            child([*py,'-c','import torch,json;print(torch.__version__,torch.cuda.get_device_name(0),torch.cuda.mem_get_info(0));assert torch.cuda.is_available() and torch.cuda.device_count()==1'],e,out/'GPU.log')
            marker=Path('/var/tmp/DropJudge_RRG13D_LT_420_64211_ONCE.json')
            save(marker,dict(package=st['package_manifest'],panel=PANEL_MANIFEST,out=str(out),budget=a.approval))
            st['stage']='global'
            child([*py,work/'vendor/export_dets_external.py','--weights',a.weights.resolve(),'--images',panel/'images','--names-from',d/'names.jsonl','--imgsz','1280','--conf','0.001','--iou','0.6','--max-det','1000','--resize-long','0','--out',rr/'global.json','--filter-zero-area','--dataset-name',PANEL,'--audit-dir',rr/'global_audit'],e,out/'GLOBAL.log')
            expected={r['image_path'] for r in rows};attempts=readl(rr/'GLOBAL_ATTEMPTS.jsonl')
            need(len(attempts)==420 and set(attempts)==expected,'global attempts incomplete')
            need(set(load(rr/'global.json')['images'])=={q['image_name'] for q in rows},'global outputs incomplete')
            st['stage']='local'
            child([*py,work/'vendor/d1_batch_export.py','--manifest',d/'D1_MANIFEST.jsonl','--source-export',rr/'global.json','--output',rr/'local.jsonl','--batch-size','16'],e,out/'LOCAL.log')
            st['stage']='audit';st['coverage']=check_ledgers(work,panel,rows)
            need(digest(a.weights.resolve())==ID['weight_sha'],'weight changed')
            e['CUDA_VISIBLE_DEVICES']=''
            st['stage']='score'
            child([*py,work/'scripts/score_and_route.py','--panel',PANEL,'--queries',d/'D1_MANIFEST.jsonl','--global-export',rr/'global.json','--local-export',rr/'local.jsonl','--global-anomaly-images',rr/'global_audit/global_anomaly_images.jsonl','--frozen-router',ROOT/'history/frozen/router.json','--code2-source',ROOT,'--output-root',work],e,out/'SCORE.log')
            st['stage']='routes'
            st['anomalies']=load(work/'results'/PANEL/'D1_ANOMALY_SUMMARY.json')
            st['routes']=compute(work,panel,out,rows)
            st.update(status='D1_AND_THREE_ROUTES_LOCKED_NO_GT_NO_QWEN',stage='done')
    except Exception as exc:
        st['error']=str(exc);(out/'ERROR.log').write_text(traceback.format_exc())
    finally:
        for k,fn in [('global_attempts','GLOBAL'),('local_batch_attempts','LOCAL')]:
            p=out/'work/run'/(fn+'_ATTEMPTS.jsonl')
            try:
                ar=readl(p) if p.exists() else [];st[k]=len(ar)
                if fn=='LOCAL':st['local_slots_attempted']=sum(map(len,ar))
            except Exception:st[k]='UNKNOWN'
        st['elapsed_seconds']=time.monotonic()-start
        save(out/'STATUS.json',st);print(json.dumps(st,ensure_ascii=False))
        archive(out)
    return int(st['status']=='BLOCKED')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['prepare','run']);ap.add_argument('--blind',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--assets',type=Path,default=DEFAULT)
    ap.add_argument('--weights',type=Path,default=DEFAULT/'best.pt');ap.add_argument('--approval')
    sys.exit(run(ap.parse_args()))
