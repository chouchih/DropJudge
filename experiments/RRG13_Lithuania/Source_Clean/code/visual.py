from scan import *
def render(f,s,center,w,h,grid=False,drawbox=True):
 x,y=center;x=max(w//2,min(1280-w//2,x));y=max(h//2,min(720-h//2,y))
 im=openim(f,s)
 d=ImageDraw.Draw(im)
 if drawbox:
  for idx,c,v,r in parse(raw(f,s+'.txt')):d.rectangle(r,outline=('red','yellow','cyan','lime')[int(c)],width=1)
 if grid:
  for X in range((x-w//2+9)//10*10,x+w//2,10):
   for Y in range((y-h//2+9)//10*10,y+h//2,10):d.point((X,Y),fill='red')
 im=im.crop((x-w//2,y-h//2,x+w//2,y+h//2))
 return im
def cases(f,dest):
 cases=[('L24575_frame_1463',1000,300),('L24575_frame_2687',1000,300),('L39060_frame_1191',660,360)]
 comp=Image.new('RGB',(1200,446),'white');d=ImageDraw.Draw(comp)
 for i,(s,x,y) in enumerate(cases):
  im=render(f,s,(x,y),200,200,True,False).resize((400,400),Image.Resampling.NEAREST)
  comp.paste(im,(i*400,24));d.text((i*400+5,3),s,fill='black')
  for j in range(0,200,20):
   d.text((i*400+j*2,424),str(x-100+j),fill='black');d.text((i*400,24+j*2),str(y-100+j),fill='red')
 comp.save(dest/'grid.png')
if __name__=='__main__':cases(inputs(sys.argv[1]),Path(sys.argv[2]))
