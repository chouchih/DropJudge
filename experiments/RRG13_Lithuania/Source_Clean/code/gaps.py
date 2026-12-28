from visual import *
def iou(a,b):
 l,t,r,v=a;x,y,w,h=b
 s=max(0,min(r,w)-max(l,x))*max(0,min(v,h)-max(t,y))
 return s/((r-l)*(v-t)+(w-x)*(h-y)-s)
def holes(f,out,dest):
 stems=sorted(s[:-4] for s in f if s.endswith('.jpg'))
 box={s:[r for i,c,v,r in parse(raw(f,s+'.txt')) if c!='3'] for s in stems}
 res=[]
 for u,s,w in zip(stems,stems[1:],stems[2:]):
  if u[:6]!=w[:6] or int(w[-4:])-int(u[-4:])>55:continue
  for a in box[u]:
   if any(iou(a,r)>.12 for r in box[s]):continue
   if not box[w]:continue
   b=max(box[w],key=lambda r:iou(a,r))
   if iou(a,b)<.36 or any(iou(b,r)>.12 for r in box[s]):continue
   x,y=[round((a[i]+a[i+2]+b[i]+b[i+2])/4) for i in range(2)]
   res.append(dict(stem=s,prev=u,after=w,x=x,y=y,iou=round(iou(a,b),4)))
 print('gaps',len(res))
 save(out/'bracketed_gaps.csv',res,['stem','prev','after','x','y','iou'])
 for start in range(0,len(res),60):
  subset=res[start:start+60];im=Image.new('RGB',(1080,math.ceil(len(subset)/6)*124),'white');d=ImageDraw.Draw(im)
  for i,r in enumerate(subset):
   x=i%6*180;y=i//6*124
   im.paste(render(f,r['stem'],(r['x'],r['y']),180,104),(x,y+20));d.text((x,y+2),str(i+1+start)+' '+r['stem'],fill='black')
  im.save(dest/f'gap{start}.jpg',quality=95)
if __name__=='__main__':holes(inputs(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
