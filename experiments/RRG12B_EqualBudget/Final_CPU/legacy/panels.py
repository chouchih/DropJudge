from common12 import *
import base64
def digest(x):
    return sha(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def patterns(rows):
    return Counter(tuple(r[k] for k in ('group','state',*ARMS)) for r in rows)
def check_panel(d,ds,rr,old,risk,locked_pool):
    expected=([3273,14101,6626],[122,101,87,55],[10915,10847,10742,10682],20,441) if ds==U else ([960,6096,2544],[16,15,12,9],[5595,5576,5548,5564],13,188)
    need(Counter(r['state'] for r in rr.values())==Counter(dict(zip(STATES,expected[0]))),ds+' denominators')
    for j,s in enumerate(STATES[:2],1):
        need([sum(r['state']==s and r[a]=='PASS' for r in rr.values()) for a in ARMS]==expected[j],ds+' reference PASS counts')
    need(len(set(r['group'] for r in rr.values()))==expected[3],'groups')
    need(set(Counter(r['image_id'] for r in rr.values()).values())=={24},'query count per frame')
    elig={i for i,r in rr.items() if r['D1']==r['M1']=='PASS'}
    need(elig==set(locked_pool) and old|risk<=elig,'candidate pool identity')
    need(len(old)==len(risk)==PROTOCOL['B'][ds][1] and len(old&risk)==expected[4],'route size or overlap')
    with archive(d,'BASE') as z:
        src=zcsv(z,'DropJudge_Research/04_Data/group_patterns.csv')
        target={tuple(r[k] for k in ('group','state',*ARMS)):int(r['count']) for r in src if r['dataset']==ds}
    need(patterns(rr.values())==target,ds+' grouped joint patterns')
def evd(d,v):
    with archive(d,'REF') as z:
        ref=unique(zcsv(z,'cleaned/CLEANED_REFERENCE_9600.csv'),'region_id',9600)
        geom=unique(zcsv(z,'reference/PROVISIONAL_REGIONS.csv'),n=9600)
        frames=unique(zcsv(z,'reference/PROVISIONAL_PANEL.csv'),'image_id',400)
    with archive(d,'E4') as z:
        lk=json.loads(z.read('ROUTE_LOCK.json'));old=set(lk['old']);risk=set(lk['new'])
        h=sha(z.read('ROUTE_LOCK.json'));t=sha(z.read('SV_UNION_TASKS.jsonl'))
    with archive(d,'E5') as z:
        book=json.loads(z.read('PREDICTION_LOCK.json'))
        need(book['route_lock_sha256']==h and book['tasks_sha256']==t,'E4/E5 identity')
        for key,name in [('actions','ACTIONS_9600'),('responses','RESULTS'),('attempts','ATTEMPTS'),('answers','SV_ANSWERS')]:
            need(sha(z.read(name+'.jsonl'))==book[key+'_sha256'],key+' hash')
        aa=unique(lines(z,'ACTIONS_9600.jsonl'),n=9600)
        fa=unique(lines(z,'FRAME_AUDIT.jsonl'),'image_id',400)
        need(all(all(fa[i][k]==r[k] for k in ('file_sha256','rgb_sha256')) for i,r in frames.items()),'image identities')
    need(set(aa)==set(geom)==set(ref)==set(lk['D1'])==set(lk['M1']),'reference/action join')
    rr={}
    for i,r in aa.items():
        a=ref[i];g=geom[i];f=r['image_id'];frame=frames[f];row,col=int(g['row']),int(g['col'])
        need(f==g['image_id']==a['image_id']==lk['image_id'][i] and i==f'{f}-r{row}c{col}' and 0<=row<4 and 0<=col<6,'geometry key')
        need(int(a['row'])==row and int(a['col'])==col and (frame['width'],frame['height'])==('1920','1080'),'geometry frame')
        for k,num in [('cx',160+320*col),('cy',135+270*row),('radius',86.4)]:
            need(float(a[k])==float(g[k])==num,'geometry '+i)
        group=frame['candidate_group'];need(group==a['component']==g['candidate_group'] and group.replace('DJI_0444','DJI_0436')==a['analysis_component'],'component')
        need(all(lk[k][i]==r[k] for k in ['D1','M1']),'actions pre-review')
        state={'POSITIVE_CANDIDATE':'positive','NEGATIVE_CANDIDATE':'negative','UNRESOLVED':'unresolved'}[a['reference_state']]
        rr[i]=dict(id=i,image_id=f,cx=g['cx'],cy=g['cy'],radius=g['radius'],group=a['analysis_component'],state=state,D1=r['D1'],M1=r['M1'],ORIGINAL=r['ORIGINAL_M1_SV'],M1_RISK_SV=r['M1_RISK_SV'])
    check_panel(d,E,rr,old,risk,v)
    return rr,old,risk,frames
def uav(d,v):
    with archive(d,'U9') as z:
        aa=unique(zcsv(z,'run/evaluation/PAIRED_ACTIONS.csv'),n=24000)
        no=unique(zcsv(z,'run/evaluation/PREDICTIONS_NO_LABELS.csv'),n=24000)
        need(all(all(aa[i][k]==r[k] for k in r) for i,r in no.items()),'U9 joined actions')
    with archive(d,'U8') as z:
        route=zcsv(z,'results/selection_no_labels.csv')
        o,risk=({r['id'] for r in route if r['method']==s} for s in ('ORIGINAL','M1_RISK'))
        prev=unique(zcsv(z,'results/point_diagnostic.csv'),n=13220)
        need(set(prev)==set(v) and all(score(prev[i]['score_d1'])==score(v[i]['score_d1']) and prev[i]['gt']==aa[i]['label'] for i in v),'U8 pool')
    with archive(d,'U6') as z:
        q=unique(zcsv(z,'results/predictions_no_labels.csv'),n=24000)
        need({i for i in v if q[i]['narrow']=='True'}==o,'original shortlist')
    need({i for i,r in aa.items() if r['selected']=='1'}==risk,'U9 route')
    rr={i:dict(id=i,image_id=r['image_id'],group=r['group'].removeprefix('uavdt_det_'),state=r['label'],**{k:r[k] for k in ARMS}) for i,r in aa.items()}
    check_panel(d,U,rr,o,risk,v)
    return rr,o,risk
def views(im,xy):
    from PIL import Image, ImageDraw
    W,H=im.size;x,y,r=map(float,xy);k=min(1.,1280/max(W,H))
    base=im.resize((round(W*k),round(H*k)),Image.Resampling.BICUBIC)
    win=[int(max(x-2*r,0)),int(max(y-2*r,0)),int(min(x+2*r,W)),int(min(y+2*r,H))]
    need(win[0]<=x-r and win[1]<=y-r and win[2]>=x+r and win[3]>=y+r,'clipped circle')
    crop=im.crop(tuple(win));s=640/max(crop.size)
    out=[]
    for view,w,scale,marker in [(base,[0,0],k,max(2,round(3*max(base.size)/1280))),(crop.resize((round(crop.width*s),round(crop.height*s)),Image.Resampling.BICUBIC),win,s,3)]:
        xx=(x-w[0])*scale;yy=(y-w[1])*scale
        ImageDraw.Draw(view).ellipse([xx-r*scale,yy-r*scale,xx+r*scale,yy+r*scale],outline=(255,0,0),width=marker)
        b=io.BytesIO();view.convert('RGB').save(b,format='JPEG',quality=90);out.append(b.getvalue())
    return out
def payload(blobs,c):
    p=c['prompt_schema']['S-V']
    return dict(model=c['model'],messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':'data:image/jpeg;base64,'+base64.b64encode(b).decode()}) for b in blobs]+[dict(type='text',text=p['prompt'])])],temperature=c['temperature'],max_tokens=c['max_tokens'],response_format={'type':'json_schema','json_schema':{'name':'classsplit_e2_s_v','strict':True,'schema':p['schema']}})
def picture(z,f):
    from PIL import Image
    b=z.read(f['name']);need(sha(b)==f['file_sha256'] and len(b)==int(f['size']),'image bytes')
    im=Image.open(io.BytesIO(b)).convert('RGB')
    need(im.size==(1920,1080) and sha(im.tobytes())==f['rgb_sha256'],'image pixels')
    return im
def rerender(d,lock,out):
    import PIL
    v=locked(lock)[E][0]
    rr,o,r,frames=evd(d,v)
    with archive(d,'REF') as z:c=json.loads(z.read('reference/FROZEN_S_CONTRACT.json'))
    with archive(d,'E5') as z:pre=unique(lines(z,'PREPARED_REQUESTS.jsonl'),'key',1592)
    jobs=defaultdict(list)
    for i in o|r:jobs[rr[i]['image_id']].append(i)
    need(len(jobs)==346,'task frame count')
    results=[]
    with archive(d,'IM') as z:
        for j,f in enumerate(sorted(frames)):
            im=picture(z,frames[f])
            for i in sorted(jobs.get(f,[])):
                a=pre[i+'|S-V'];b=views(im,[rr[i][k] for k in ['cx','cy','radius']])
                need([sha(x) for x in b]==a['image_shas'] and digest(payload(b,c))==a['payload_sha'],'payload not reproduced '+i)
                results.append({'id':i,'overview':sha(b[0]),'local':sha(b[1]),'payload':a['payload_sha']})
    need(len(results)==1592,'task count')
    new(out);table(out/'views.csv',results)
    dump(out/'verification.json',dict(images=400,images_with_tasks=len(jobs),requests_matched=len(results),views_matched=2*len(results),pillow=PIL.__version__,views_csv_sha=fsha(out/'views.csv'),scope='E5 historical S-V payload bytes, CPU only'))
    manifest(out);print('E5 audit: matched',len(results))
if __name__=='__main__':
    import sys
    os.umask(0o077)
    rerender([P(x) for x in sys.argv[3:]],P(sys.argv[1]),P(sys.argv[2]))
