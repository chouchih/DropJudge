from visual import *
def verify_views(f,dest):
 pp=read(REF/'proposals.csv');img=Image.new('RGB',(1200,len(pp)*154),'white');d=ImageDraw.Draw(img)
 stems=sorted(s[:-4] for s in f if s.endswith('.jpg'))
 for i,row in enumerate(pp):
  s=row['stem'];l,t,r,b=[int(row[k]) for k in ('left','top','right','bottom')];idx=stems.index(s)
  x=max(150,min(1130,(l+r)//2));y=max(65,min(655,(t+b)//2))
  for k,(stem,marks) in enumerate([(stems[idx-1],1),(s,0),(s,2),(stems[idx+1],1)]):
   need(stem[:6]==s[:6],'neighbour')
   u,v=k*300,i*154
   im=render(f,stem,(x,y),300,130,False,bool(marks))
   if marks==2:ImageDraw.Draw(im).rectangle((l-x+150,t-y+65,r-x+150,b-y+65),outline='#00f5ff',width=2)
   img.paste(im,(u,v+20));d.text((u+3,v+1),stem+[' prev',' image',' proposed',' next'][k],fill='black')
 img.save(dest/'proposals.jpg',quality=96)
if __name__=='__main__':verify_views(inputs(sys.argv[1]),Path(sys.argv[2]))
