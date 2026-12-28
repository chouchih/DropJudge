from visual import *
def priority(f,out,dest):
 stems=sorted(s[:-4] for s in f if s.endswith('.jpg'))
 cnt=Counter(r['stem'] for r in read(out/'bracketed_gaps.csv'));ss=[s for s in sorted(cnt,key=cnt.get,reverse=True) if cnt[s]>=5]
 comp=Image.new('RGB',(1320,len(ss)*272),'white');draw=ImageDraw.Draw(comp)
 for j,s in enumerate(ss):
  index=stems.index(s)
  for k,name in enumerate(stems[index-1:index+2]):
   frame=render(f,name,(640,360),1280,720).resize((440,248))
   u=k*440;v=j*272
   text=name+'  n='+str(len(parse(raw(f,name+'.txt'))))
   if k==1:text+=f'  flags={cnt[s]}'
   draw.text((u+4,v+4),text,fill='#9C2D18' if k==1 else '#143754')
   comp.paste(frame,(u,v+21))
 comp.save(dest/'priority7.jpg',quality=95)
if __name__=='__main__':priority(inputs(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
