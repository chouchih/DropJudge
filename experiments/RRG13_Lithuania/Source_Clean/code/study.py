from visual import *
def review(f,out,dest):
 rr=read(out/'frames.csv')
 for pre in sorted({r['prefix'] for r in rr}):
  sub=[float(r['peak']) for r in rr if r['prefix']==pre];print(pre,len(sub),np.percentile(sub,[50,90,95,99,100]),sum(t>=75 for t in sub))
 g=sorted(rr,key=lambda r:-float(r['peak']))
 group=defaultdict(list)
 for r in g:group[r['prefix']].append(r)
 tops=[r for r in g if float(r['peak'])>=85 or r in group[r['prefix']][:6]]
 print('to_review',len(tops));save(out/'change_review.csv',tops)
 for i in range(0,len(tops),60):contact(f,tops[i:i+60],dest/f'change_{i//60}.jpg')
def inspectpairs(f,dest):
 pairs=read(REF/'iou80.csv')
 result=Image.new('RGB',(1200,8*149),'white');d=ImageDraw.Draw(result)
 for i,row in enumerate(pairs):
  s=row['stem'];a,b=[int(row[k]) for k in ['line1','line2']]
  boxes=parse(raw(f,s+'.txt'));l,t,r,B=boxes[a-1][3];x=(l+r)/2;y=(t+B)/2
  im=openim(f,s);draw=ImageDraw.Draw(im)
  for idx,col in [(a,'cyan'),(b,'#ff9900')]:draw.rectangle(boxes[idx-1][3],outline=col,width=1)
  z=max(80,r-l+25,(B-t+25)*1.22)
  crop=im.crop((x-z/2,y-z*.41,x+z/2,y+z*.41)).resize((150,123))
  X=i%8*150;Y=i//8*298
  result.paste(crop,(X,Y+20));d.text((X+2,Y+2),s,fill='black')
  result.paste(openim(f,s).crop((x-z/2,y-z*.41,x+z/2,y+z*.41)).resize((150,123)),(X,Y+144))
  d.text((X+2,Y+268),f'#{a} vs #{b}',fill='black')
 result.save(dest/'overlap32.jpg',quality=95)
if __name__=='__main__':
 f=inputs(sys.argv[1]);dest=Path(sys.argv[3]);review(f,Path(sys.argv[2]),dest);inspectpairs(f,dest)
def mark(f,rows,out):
 im=Image.new('RGB',(6*200,math.ceil(len(rows)/6)*143),'white');d=ImageDraw.Draw(im)
 for i,r in enumerate(rows):
  X=int(r['focus_x']);Y=int(r['focus_y']);x=max(100,min(1180,X));y=max(61,min(659,Y))
  src=render(f,r['stem'],(x,y),200,122);u=i%6*200;v=i//6*143
  d.text((u+2,v+2),str(i+1)+' '+r['stem'],fill='black');im.paste(src,(u,v+18))
  q=u+X-x+100;l=v+18+Y-y+61;d.rectangle([q-5,l-5,q+5,l+5],outline='magenta',width=1)
 im.save(out,quality=94)
if __name__=='__main__':
 rr=read(Path(sys.argv[2])/'change_review.csv')
 for i in range(0,len(rr),60):mark(f,rr[i:i+60],dest/f'marked{i//60}.jpg')
