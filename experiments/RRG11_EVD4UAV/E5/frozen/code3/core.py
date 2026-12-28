"""Code3 0.3.0: fixed preprocessing, explicit grounding and fail-closed decisions.
No model imports or network operations in this module.
"""
from __future__ import annotations
import hashlib, json, math, io
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import cv2

VERSION = '0.3.0'
REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
WEIGHTS_SHA = '88fc906bfa1fb77f3e027f1ba6914d5b716e230f546ecee2d0a04b6e48d0a304'
TRAIN_SHA = '8b5e2beceaf787f8253a3a000c5a266e381f37be205d6cc90d67e4fe5df4b50c'
ROUTER_SHA = '9f5075b1fe16d0f8527c67bb51004a729c0483451d23fe2bda973865b68b06ac'
THRESHOLD = 0.1524452418088913
CLAHE = {'clipLimit': 2.0, 'tileGridSize': (8,8)}
ARMS = ('R00','R01','R10','R11')
CLASSES = ['person','bicycle','car','van','truck','tricycle','awning_tricycle','bus','motorcycle','vehicle_other']
VEHICLES = set(CLASSES)-{'person'}
DETECTOR_CLASS = {1:'person',2:'person',3:'bicycle',4:'car',5:'van',6:'truck',7:'tricycle',8:'awning_tricycle',9:'bus',10:'motorcycle'}

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def canonical(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def digest(x): return sha_bytes(canonical(x).encode())
def strict_load(s):
    def pairs(ps):
        d={}
        for k,v in ps:
            if k in d: raise ValueError('duplicate JSON key '+k)
            d[k]=v
        return d
    def bad(x): raise ValueError('nonfinite JSON '+x)
    return json.loads(s,object_pairs_hook=pairs,parse_constant=bad)
def read_rows(p): return [strict_load(s) for s in Path(p).read_text().splitlines() if s.strip()]
def num(x):
    if type(x) not in (int,float) or not math.isfinite(x): raise ValueError('expected finite numeric value')
    return float(x)
def box4(b, *, allow_zero=False):
    if not isinstance(b,list) or len(b)!=4: raise ValueError('xyxy must be four numbers')
    a,c,d,e=map(num,b)
    if d<a or e<c or (not allow_zero and (d==a or e==c)): raise ValueError('invalid bbox ordering/area')
    return [a,c,d,e]
def intersects(b,q):
    a,c,d,e=box4(b); x,y,r=map(num,q)
    if r<=0: raise ValueError('nonpositive radius')
    return math.hypot(max(a-x,0.,x-d),max(c-y,0.,y-e))<=r

def iou(a,b):
    a=box4(a);b=box4(b)
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); v=x*y
    return v/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-v)

def rgb_sha(im): return sha_bytes(f'RGB|{im.width}|{im.height}|'.encode()+im.tobytes())

def enhance(im):
    """Native crop, luminance only (LAB L), fixed default; before resizing/drawing."""
    a=np.asarray(im.convert('RGB'),dtype=np.uint8); lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB)
    lab[:,:,0]=cv2.createCLAHE(**CLAHE).apply(lab[:,:,0]); return Image.fromarray(cv2.cvtColor(lab,cv2.COLOR_LAB2RGB))

def jpeg(im):
    b=io.BytesIO(); im.convert('RGB').save(b,format='JPEG',quality=90); return b.getvalue()

def render(im,q):
    """Historical P1 window/resize/marker, with exact per-axis affine for mapped boxes.
    Marker uses historical nominal isotropic scale (rounding difference documented).
    D1 crop is a separate frozen baseline, NOT this clipped P1-style view.
    """
    if im.mode!='RGB': raise ValueError('RGB required')
    W,H=im.size; x,y,r=map(num,q)
    if not (r>0 and x-r>=0 and y-r>=0 and x+r<=W and y+r<=H): raise ValueError('query not wholly observable')
    k=min(1.,1280/max(W,H)); ow,oh=max(1,round(W*k)),max(1,round(H*k))
    base=im.resize((ow,oh),Image.Resampling.BICUBIC)
    # Exact historic clipping/truncation; reject a clipped query rather than invent pixels.
    window=[int(max(x-2*r,0)),int(max(y-2*r,0)),int(min(x+2*r,W)),int(min(y+2*r,H))]
    crop=im.crop(tuple(window)); s=640/max(crop.size); lw,lh=max(1,round(crop.width*s)),max(1,round(crop.height*s))
    if not (window[0]<=x-r and window[1]<=y-r and window[2]>=x+r and window[3]>=y+r): raise ValueError('query clipped by integer window')
    output={}
    def add(key,source,win,scale,marker_width,marked):
        view=source.copy(); xx=(x-win[0])*scale; yy=(y-win[1])*scale
        if marked: ImageDraw.Draw(view).ellipse([xx-r*scale,yy-r*scale,xx+r*scale,yy+r*scale],outline=(255,0,0),width=marker_width)
        data=jpeg(view); output[key]=(data,{'source_window':win,'size':list(view.size),'marker':marked,'sha256':sha_bytes(data)})
    for marked in (False,True):
        m='marked' if marked else 'clean'; add('overview_'+m,base,[0,0,W,H],k,max(2,round(3*max(base.size)/1280)),marked)
        for variant,native in [('raw',crop),('enh',enhance(crop))]:
            add('local_'+variant+'_'+m,native.resize((lw,lh),Image.Resampling.BICUBIC),window,s,3,marked)
    return output

def backmap(box,meta, normalized=True):
    a=box4(box); W,H=map(num,meta['size']); x0,y0,x1,y1=box4(meta['source_window'])
    X,Y=(1000.,1000.) if normalized else (W,H)
    if not (0<=a[0]<a[2]<=X and 0<=a[1]<a[3]<=Y): raise ValueError('bbox outside declared view')
    return [x0+a[0]/X*(x1-x0),y0+a[1]/Y*(y1-y0),x0+a[2]/X*(x1-x0),y0+a[3]/Y*(y1-y0)]

def view_keys(arm,marked=True):
    if arm not in ARMS: raise ValueError('unknown arm')
    m='marked' if marked else 'clean';return ('overview_'+m,'local_'+('enh' if arm[1]=='1' else 'raw')+'_'+m)

def schema(arm):
    if arm not in ARMS: raise ValueError('unknown arm')
    if arm[2]=='0':return {'type':'object','properties':{'answer':{'type':'string','enum':['yes','no','unsure']}},'required':['answer'],'additionalProperties':False}
    box={'type':'object','properties':{'view':{'type':'string','enum':['overview','local']},'label':{'type':'string','enum':CLASSES},'bbox_2d':{'type':'array','items':{'type':'number'}}},'required':['view','label','bbox_2d'],'additionalProperties':False}
    return {'type':'object','properties':{'status':{'type':'string','enum':['complete','uncertain']},'objects':{'type':'array','items':box}},'required':['status','objects'],'additionalProperties':False}

COMMON=('Two images from the same aerial frame: Image 1 overview and Image 2 zoom. The red circle marks the query area. '
        'Consider people and vehicles (pedestrians, bicycles, cars, vans, trucks, tricycles, buses, motorcycles and other vehicles). '
        'Use pixels only; partial overlap counts. Do not assess terrain or landing safety. ')
BINARY='Is any person or vehicle at least partly inside the red circle? Return only JSON answer yes, no, or unsure if the area cannot be assessed.'
GROUNDING=('Locate visible people and vehicles in and near the red circle, including any partially overlapping object. '
           'List tight bounding boxes, with view overview (Image 1) or local (Image 2). Each bbox_2d is [x_min,y_min,x_max,y_max] normalized to [0,1000] separately in THAT image; coordinates are not original pixels. '
           'Prefer local for objects seen there, and use overview for relevant objects not visible in local. Do not invent boxes. '
           'Return status complete only if the query area can be assessed and all relevant visible objects are listed; otherwise uncertain. An empty list is valid when no relevant object is visible; use uncertain if unable to tell. Return only JSON.')
def prompt(arm): return COMMON+(BINARY if arm[2]=='0' else GROUNDING)

def parse_answer(arm,raw,views,q):
    """Invalid output never passes; valid empty list with complete is a legitimate PASS."""
    try:
        obj=strict_load(raw)
        if not isinstance(obj,dict): raise ValueError('expected object')
        if arm[2]=='0':
            if set(obj)!={'answer'} or obj['answer'] not in ('yes','no','unsure'): raise ValueError('invalid binary response')
            return {'valid':True,'action':{'yes':'NONPASS','no':'PASS','unsure':'CONFIRM'}[obj['answer']],'answer':obj['answer'],'boxes':[],'reason':'binary'}
        if set(obj)!={'status','objects'} or obj['status'] not in ('complete','uncertain') or not isinstance(obj['objects'],list) or len(obj['objects'])>128: raise ValueError('invalid grounding response')
        mapped=[]; keys=view_keys(arm)
        for b in obj['objects']:
            if not isinstance(b,dict) or set(b)!={'view','label','bbox_2d'} or b['view'] not in ('overview','local') or b['label'] not in CLASSES: raise ValueError('invalid object')
            global_box=backmap(b['bbox_2d'],views[keys[0 if b['view']=='overview' else 1]])
            mapped.append({**b,'xyxy_global':global_box,'intersects':intersects(global_box,q)})
        hit=any(b['intersects'] for b in mapped)
        return {'valid':True,'action':'NONPASS' if hit else ('PASS' if obj['status']=='complete' else 'CONFIRM'),'status':obj['status'],'boxes':mapped,'reason':'geometry_hit' if hit else ('no_hit' if obj['status']=='complete' else 'uncertain')}
    except (ValueError,TypeError,KeyError,OverflowError) as e:
        return {'valid':False,'action':'CONFIRM','boxes':[],'reason':str(e)}

def detector_boxes(raw,meta,q):
    """Zero area recorded+quarantined, never auto-pass affected comparison.
    Negative/nonfinite/OOB/unknown class => abort (not auto-repair)."""
    mapped=[]; anomalies=[]; W,H=meta['size']
    for b in raw:
        a=box4(b['xyxy'],allow_zero=True); conf=num(b['confidence']); cls=b['class_id']
        if type(cls)!=int or cls not in DETECTOR_CLASS or not 0<=conf<=1: raise ValueError('invalid detector class/confidence')
        if not (0<=a[0]<=a[2]<=W and 0<=a[1]<=a[3]<=H): raise ValueError('detector bbox outside view')
        if a[0]==a[2] or a[1]==a[3]: anomalies.append(dict(b,reason='ZERO_AREA',action='QUARANTINE_AND_CONFIRM'));continue
        g=backmap(a,meta,normalized=False);mapped.append(dict(b,xyxy_global=g,intersects=intersects(g,q)))
    return mapped,anomalies

def compose(base, review, chosen):
    if base not in ('PASS','NONPASS','CONFIRM'): raise ValueError('invalid D1')
    if base!='PASS' or not chosen:return base
    return review if review in ('PASS','NONPASS','CONFIRM') else 'CONFIRM'
