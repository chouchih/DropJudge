"""Label-blind deterministic provisional panel. Never reads GT, predictions or annotation counts."""
import argparse,re,collections,sys
from common import *
PAT=re.compile(r'^(DJI_\d{4})(?:_(?:frame_)?(\d+))?$')
IMAGE_FIELDS=['name','image_id','size','file_sha256','rgb_sha256','dhash64','width','height','mode','format','frames','audit_status','prefix','altitude_m','mapped','native_size_candidate']
PANEL_FIELDS=['image_id','name','candidate_group','prefix','frame_index','altitude_m','width','height','size','file_sha256','rgb_sha256','dhash64']
TASK_FIELDS=['id','image_id','candidate_group','row','col','cx','cy','radius','image_width','image_height']
def load_blind():
    rs=readcsv(REF/'blind/IMAGE_IDENTITY.csv')
    require(set(rs[0])==set(IMAGE_FIELDS),'unexpected fields in blind input')
    require(len(rs)==10049,'image count mismatch');unique(rs,'image_id');unique(rs,'name')
    require(len({x['file_sha256'] for x in rs})==len(rs) and len({x['rgb_sha256'] for x in rs})==len(rs),'exact repeat in prior metadata')
    return rs,readcsv(REF/'blind/VISUAL_DEPENDENCY_EDGES.csv')
def components(rs,edges):
    by=collections.defaultdict(list)
    for r in rs:
        m=PAT.fullmatch(r['image_id']);require(m is not None and (r['mapped']=='0' or m[1]==r['prefix']),'unexpected EVD ID')
        require(HEX.fullmatch(r['file_sha256']) and HEX.fullmatch(r['rgb_sha256']) and DH.fullmatch(r['dhash64']),'invalid identity')
        if r['mapped']=='1' and r['native_size_candidate']=='1' and r['audit_status']=='DECODED' and r['mode']=='RGB' and r['format']=='JPEG' and r['frames']=='1':
            by[r['prefix']].append(r)
    # multi-frame prefix only; do not pick on label availability, object count, split, quality or history-near flags.
    by={k:v for k,v in by.items() if len(v)>1}
    for k,v in by.items():
        idx=[PAT.fullmatch(r['image_id'])[2] for r in v]
        require(all(i is not None for i in idx) and len(set(map(int,idx)))==len(v),'ambiguous temporal indices')
        v.sort(key=lambda x:int(PAT.fullmatch(x['image_id'])[2]))
    parent={p:p for p in by}
    def root(p):
        while parent[p]!=p:p=parent[p]
        return p
    for e in edges:
        a,b=e['prefix_a'],e['prefix_b'];require(a in by and b in by and a!=b,'edge candidate missing')
        require(e['review_status'] in ('STRONG_VISUAL_MERGE_CANDIDATE','POSSIBLE_REVIEW_NOT_COUNTED'),'unexpected edge')
        # conservative: strong AND possible links merged for sampling, not proof of independence.
        parent[root(a)]=root(b)
    groups=collections.defaultdict(list)
    for p in by:groups[root(p)].append(p)
    gmap={'EVD_COMP_'+min(v):sorted(v) for v in groups.values()}
    return by,gmap
def allocate(total,ids,caps):
    require(total>=len(ids) and sum(caps.values())>=total,'insufficient group/clip capacity')
    ids=sorted(ids,key=lambda x:(key('ALLOC',x),x));a=dict.fromkeys(ids,0)
    for _ in range(total):
        eligible=[x for x in ids if a[x]<caps[x]]
        require(eligible,'capacity exhausted')
        a[min(eligible,key=lambda x:(a[x],ids.index(x)))]+=1
    require(all(a[x]>0 for x in ids),'omitted group/clip')
    return a
def pick_clip(v,n):
    require(len(v)>=2*n,'need >=2 ordered images per draw to avoid adjacent ranks')
    picked=[]
    for j in range(n):
        lo=j*len(v)//n;hi=(j+1)*len(v)//n
        # deterministic center rank of each contiguous bin; no label/score dependence.
        picked.append(v[(lo+hi-1)//2])
    idx=[int(PAT.fullmatch(x['image_id'])[2]) for x in picked]
    require(all(b-a>=2 for a,b in zip(idx,idx[1:])),'adjacent indexed frames')
    return picked
def plan(rs,edges,total=400):
    by,groups=components(rs,edges)
    cap={g:sum(len(by[p])//2 for p in ps) for g,ps in groups.items()}
    quota=allocate(total,list(groups),cap);panel=[];summary=[]
    for g,ps in sorted(groups.items()):
        q=allocate(quota[g],ps,{p:len(by[p])//2 for p in ps})
        for p in ps:
            for r in pick_clip(by[p],q[p]):
                panel.append(dict(image_id=r['image_id'],name=r['name'],candidate_group=g,prefix=p,frame_index=int(PAT.fullmatch(r['image_id'])[2]),altitude_m=r['altitude_m'],width=r['width'],height=r['height'],size=r['size'],file_sha256=r['file_sha256'],rgb_sha256=r['rgb_sha256'],dhash64=r['dhash64']))
        summary.append(dict(candidate_group=g,prefixes=';'.join(ps),available=sum(len(by[p]) for p in ps),allocated=quota[g],status='DEPENDENCY_COMPONENT_NOT_VERIFIED_INDEPENDENT'))
    require(len(panel)==total and len({r['image_id'] for r in panel})==total,'panel size/uniqueness')
    return panel,summary
def circles(i,w,h,g):
    return [dict(id=f'{i}-r{r}c{c}',image_id=i,candidate_group=g,row=r,col=c,cx=(c+.5)*w/6,cy=(r+.5)*h/4,radius=.08*min(w,h),image_width=w,image_height=h) for r in range(4) for c in range(6)]
def geometry_check():
    rs=readcsv(REF/'contracts/HISTORICAL_GEOMETRY_CHECK.csv');require(len(rs)==2299,'historic geometry check size')
    for r in rs:
        m=re.search(r'-r([0-3])c([0-5])$',r['id']);require(m,'historic id format')
        x=circles(r['id'][:m.start()],int(r['image_width']),int(r['image_height']),'')[int(m[1])*6+int(m[2])]
        require(all(abs(float(r[k])-x[k])<1e-9 for k in ['cx','cy','radius']),'historical geometry mismatch')
    return len(rs)
def write_plan(out):
    # verify only blind/contract reference identities, without accessing annotation or label files.
    for r in load(REF/'PROVENANCE.json'):
        if r['bundled'].startswith(('reference/blind/','reference/contracts/')):
            require(sha(ROOT/r['bundled'])==r['bundled_sha256'],'blind reference mismatch')
    rs,edges=load_blind();panel,groups=plan(rs,edges);geometry=geometry_check()
    require(len(groups)==14 and sum(len(x['prefixes'].split(';')) for x in groups)==33,'unexpected component roster')
    out.mkdir(parents=True,exist_ok=False)
    writecsv(out/'PROVISIONAL_PANEL.csv',panel,PANEL_FIELDS);writecsv(out/'GROUP_ALLOCATION.csv',groups,list(groups[0]))
    tasks=[t for r in panel for t in circles(r['image_id'],int(r['width']),int(r['height']),r['candidate_group'])]
    require(len(tasks)==9600 and len({r['id'] for r in tasks})==9600,'task size/uniqueness')
    writecsv(out/'PROVISIONAL_REGIONS.csv',tasks,TASK_FIELDS)
    dump(out/'PLAN_STATUS.json',dict(status='PROVISIONAL_DETERMINISTIC_NOT_ADMITTED_NOT_TASK_LOCKED',seed=SEED,images=400,regions=9600,filename_clips=33,candidate_components=14,verified_independent_groups=0,geometry_reference_checks=geometry,logical_per_arm_cap=960,unique_union_cap=1920,panel_sha256=sha(out/'PROVISIONAL_PANEL.csv'),regions_sha256=sha(out/'PROVISIONAL_REGIONS.csv'),label_or_prediction_inputs=0,**zero()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();write_plan(a.out)
if __name__=='__main__':
    try:main()
    except Exception as e:print('BLOCKED:',e,file=sys.stderr);sys.exit(2)
