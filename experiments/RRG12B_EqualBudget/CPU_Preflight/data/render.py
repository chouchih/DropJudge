import io,json,hashlib,base64
def need(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(x):
    return sha(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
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
