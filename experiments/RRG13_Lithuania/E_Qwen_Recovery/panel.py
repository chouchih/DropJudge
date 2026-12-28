"""Label-free validation and deterministic rendering, no HTTP."""
from transport import *
I=ROOT/'inputs'
BIND={'tasks.csv':'ff2d69ed37e753a712102361a8b7514d30f894351ea3c7bcd4d9e370da1ec2d7','ROUTE_LOCK.json':'11d566dbe31219b42dfa608cf8c3c67d92a83c18c8e638addbb11d38ae6a01b6','EXPECTED.jsonl':'ad9591da52652061b8981be1d9ce8385f2ac87211cb190671396b943f0750b2c'}
def manifest(root,filename='MANIFEST.sha256'):
    lines={}
    for s in (root/filename).read_text().splitlines():
        h,n=s.split('  ',1)
        require(n not in lines and not Path(n).is_absolute() and '..' not in Path(n).parts,'unsafe manifest')
        lines[n]=h
    require(not any(p.is_symlink() for p in root.rglob('*')),'symlink')
    require({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}==set(lines)|{filename},'file roster')
    for n,h in lines.items():require(fsha(root/n)==h,'member drift '+n)
    return fsha(root/filename)
def roster():
    for n,h in BIND.items():require(fsha(I/n)==h,n)
    f=ix(readc(I/'FRAMES.csv'),'image_id');q=ix(readc(I/'QUERIES.csv'),'id')
    l=readj(I/'ROUTE_LOCK.json');jobs=readc(I/'tasks.csv');expect=readl(I/'EXPECTED.jsonl')
    require(len(f)==420 and len(q)==10080 and set(l['M1'])==set(l['D1'])==set(q) and l['queries']==fsha(I/'QUERIES.csv'),'panel')
    require(l['K']==993 and l['union']==[r['id'] for r in jobs] and len(jobs)==len(ix(jobs,'id'))==len(expect)==CAP,'K and union')
    sets={k:set(l[n]) for k,n in [('Original','old'),('Score','score_order'),('Risk','new')]}
    require(all(len(a)==993 for a in sets.values()) and set.union(*sets.values())==set(l['union']),'three lists')
    for j,(a,e) in enumerate(zip(jobs,expect),1):
        i=a['id']
        require(l['M1'][i]==l['D1'][i]=='PASS' and all(a[k]==str(int(i in v)) for k,v in sets.items()),'route mismatch')
        require(e['key']==i+'|S-V' and e['rank']==j and e['mode']=='NEW' and q[i]['image_id']==l['image_id'][i],'request order')
    require(len({q[i]['image_id'] for i in l['union']})==384,'image count')
    return f,q,l,sets,expect
def prepare(blind,d):
    import PIL
    require(PIL.__version__=='13.0.0','use historical Pillow')
    f,q,l,sets,expect=roster()
    require(fsha(blind/'MANIFEST.sha256')=='f71c88eb17c60de0a4b659cfcb8bea44a1319b44001062a08f1613c7304ea19c','blind package')
    manifest(blind)
    for n in ('FRAMES.csv','QUERIES.csv','PANEL_LOCK.json'):require(fsha(I/n)==fsha(blind/n),'wrong panel')
    jobs=defaultdict(list)
    for j,i in enumerate(l['union']):jobs[q[i]['image_id']].append((j,q[i]))
    views=d/'views';views.mkdir(mode=0o700)
    done=[]
    for index,(name,fr) in enumerate(f.items(),1):
        im=verify_image((blind/'images'/fr['image_name']).read_bytes(),dict(fr,width=1280,height=720))
        for j,r in jobs.get(name,[]):
            req,hs=historical_exact(im,[float(r[k]) for k in ('cx','cy','radius')],views)
            a=dict(rank=j+1,key=r['id']+'|S-V',image_shas=hs,payload_sha=digest(req),mode='NEW')
            require(a==expect[j],'request mismatch '+a['key']);done.append(a)
        if index%70==0:print('CPU images',index,'prepared',len(done),flush=True)
    done.sort(key=lambda a:a['rank']);require(done==expect,'incomplete')
    writel(d/'PREPARED.jsonl',done)
    require(fsha(d/'PREPARED.jsonl')==BIND['EXPECTED.jsonl'],'request ledger changed')
    writej(d/'PREFLIGHT.json',dict(status='CPU_PREPARED_NO_INFERENCE',images=len(f),task_images=384,requests=len(done),views=len(list(views.iterdir())),queries=len(q),K=l['K'],sha256=BIND,Qwen_calls=0,GT_reads=0))
def check_prepared(d):
    require(readj(d/'PREFLIGHT.json')['sha256']==BIND and fsha(d/'PREPARED.jsonl')==BIND['EXPECTED.jsonl'],'prepared identity')
    es=roster()[-1]
    for row in es:load_request(d,row)
    return es
