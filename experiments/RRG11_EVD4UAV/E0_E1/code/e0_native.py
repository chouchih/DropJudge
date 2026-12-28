"""Audit selected native images and original annotation assets, no coordinate labels generated."""
import argparse,collections,math,io,warnings,xml.etree.ElementTree as ET,sys
from common import *
from e0_replay import selected_plan,C
XML='EVD4UAV/mask_attribute.xml'
def member_index():return unique(readcsv(C/'MEMBER_SHA256.csv'),'name')
def selected_members():
    m=member_index();wanted={XML}
    for r in selected_plan():
        wanted.add(r['name'])
        for folder in ['bb','rotated_bb']:
            n=f"EVD4UAV/{folder}/{r['image_id']}.txt"
            if n in m:wanted.add(n)
    require(wanted<=set(m),'reference member missing')
    return {n:m[n] for n in wanted}
def verify_file(root,n,m):
    p=confined(root,n);require(p.is_file(),'missing expected member: '+n)
    require(p.stat().st_size==int(m['size']) and sha(p)==m['sha256'],'member SHA/size mismatch: '+n);return p
def image_sig(p):
    from PIL import Image
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with Image.open(p) as im:
            require(im.mode=='RGB' and im.format=='JPEG' and im.size==(1920,1080) and getattr(im,'n_frames',1)==1,'native image identity mismatch')
            im.load();rgb=hashlib.sha256(im.tobytes()).hexdigest()
            a=list(im.convert('L').resize((9,8),Image.Resampling.LANCZOS).getdata())
            dh=f"{sum(int(a[y*9+x]>a[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8)):016x}"
            return rgb,dh
def text_diagnostic(s,rotated=False):
    counts=collections.Counter();bad=0;rows=0
    for line in s.splitlines():
        if not line.strip():continue
        rows+=1
        try:
            t=line.split();require(len(t)==(6 if rotated else 5),'wrong field count')
            c=int(t[0]);require(c in [0,1,2],'unknown class ID')
            v=list(map(float,t[1:]));require(all(map(math.isfinite,v)),'nonfinite')
            counts[str(c)]+=1
            if rotated:
                x,y,w,h,theta=v;require(0<=x<=1920 and 0<=y<=1080 and w>0 and h>0 and 0<=theta<=180,'RBB literal geometry anomaly')
            else:
                x1,y1,x2,y2=v;require(0<=x1<x2<=1920 and 0<=y1<y2<=1080,'HBB bounds/area')
        except (ValueError,IndexError,OverflowError):bad+=1
    return rows,dict(counts),bad
def xml_diagnostic(p,ids):
    # Entire official XML member identity checked first; do not materialize per-object GT.
    with p.open('rb') as f:
        if b'<!DOCTYPE' in f.read(65536).upper():raise ValueError('DOCTYPE forbidden')
    seen=set();out={}
    for ev,e in ET.iterparse(p,events=('end',)):
        if e.tag!='image':continue
        n=PurePosixPath(e.get('name','')).stem;require(n not in seen,'duplicate XML image ID');seen.add(n)
        if n in ids:
            require(int(e.get('width'))==1920 and int(e.get('height'))==1080,'XML dimensions')
            types=collections.Counter();bad=0;unknown=0
            for obj in list(e):
                if obj.tag!='polygon':bad+=1;continue
                attrs={x.get('name'):x.text for x in obj.findall('attribute')};t=attrs.get('type','MISSING')
                types[t]+=1;unknown+=t not in ('car','bus','truck')
                try:
                    pts=[tuple(map(float,z.split(','))) for z in obj.get('points','').split(';')]
                    require(len(pts)>=3 and all(len(q)==2 and all(map(math.isfinite,q)) for q in pts),'invalid polygon')
                    require(all(0<=x<=1920 and 0<=y<=1080 for x,y in pts),'polygon bounds')
                    area=abs(sum(x1*y2-x2*y1 for (x1,y1),(x2,y2) in zip(pts,pts[1:]+pts[:1])))/2
                    require(area>0,'polygon zero area')
                except (ValueError,TypeError):bad+=1
            out[n]=dict(xml_polygons=sum(types.values()),xml_bad=bad,xml_unknown_types=unknown,xml_types=json.dumps(types,sort_keys=True))
        e.clear()
    require(len(seen)==10049 and set(out)==set(ids),'XML roster mismatch')
    return out
def audit(root,out):
    verify_reference();pan=selected_plan();m=member_index();members=selected_members()
    out.mkdir(parents=True,exist_ok=False)
    paths={n:verify_file(root,n,v) for n,v in sorted(members.items())}
    xml=xml_diagnostic(paths[XML],{r['image_id'] for r in pan});result=[]
    for r in pan:
        rid=r['image_id'];rgb,dh=image_sig(paths[r['name']])
        require(rgb==r['rgb_sha256'] and dh==r['dhash64'],'RGB/dHash mismatch '+rid)
        rec=dict(image_id=rid,candidate_group=r['candidate_group'],image_identity='VERIFIED',file_sha256=r['file_sha256'],rgb_sha256=rgb,dhash64=dh)
        parts={}
        for folder in ('bb','rotated_bb'):
            n=f'EVD4UAV/{folder}/{rid}.txt'
            # An absent publisher member is not a missing local file or negative.
            if n in paths:
                parts[folder]=text_diagnostic(paths[n].read_text(encoding='utf-8-sig'),folder=='rotated_bb')
            else:parts[folder]=None
            rec[folder+'_present']=int(parts[folder] is not None)
            rec[folder+'_rows']='' if parts[folder] is None else parts[folder][0]
            rec[folder+'_bad']='' if parts[folder] is None else parts[folder][2]
        h,rot=parts['bb'],parts['rotated_bb'];x=xml[rid];rec.update(x)
        flags=[]
        if h is None or rot is None:flags.append('MISSING_PUBLISHER_TXT')
        if h and rot and h[:2]!=rot[:2]:flags.append('HBB_RBB_COUNT_CLASS_MISMATCH')
        if h and h[0]!=x['xml_polygons']:flags.append('HBB_XML_COUNT_MISMATCH')
        if (h and h[2]) or (rot and rot[2]) or x['xml_bad']:flags.append('GEOMETRY_ANOMALY')
        if x['xml_unknown_types']:flags.append('UNKNOWN_XML_CLASS')
        if x['xml_polygons']==0:flags.append('EMPTY_XML_NOT_NEGATIVE')
        rec['flags']=';'.join(flags) or 'STRUCTURE_ONLY_COVERAGE_UNPROVEN'
        rec['coverage']='PENDING_BLINDED_REVIEW';result.append(rec)
    writecsv(out/'CUSTODIAN_NATIVE_AUDIT.csv',result,list(result[0]))
    dump(out/'SUMMARY.json',dict(status='SELECTED_NATIVE_BYTES_AND_STRUCTURE_VERIFIED_NOT_ADMITTED',images=400,verified_members=len(paths),xml_records_scanned=10049,flags=dict(collections.Counter(x['flags'] for x in result)),coverage_verified=0,formal_admitted_groups=0,**zero()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();audit(a.data_root,a.out)
if __name__=='__main__':
    try:main()
    except Exception as e:print('BLOCKED:',e,file=sys.stderr);sys.exit(2)
