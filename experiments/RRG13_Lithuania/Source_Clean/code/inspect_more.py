from visual import *
def more(f,dest,out):
 rr=read(out/'change_review.csv')
 for page,indices in enumerate([[8,32,69,122,132,145,125,30,77],[41,48,81,83,88,135,139,143,56]]):
  comp=Image.new('RGB',(1200,1170),'white');d=ImageDraw.Draw(comp)
  for i,idx in enumerate(indices):
   row=rr[idx-1];s=row['stem'];x,y=[max(100,min(m,10*round(int(row[k])/10))) for k,m in [('focus_x',1180),('focus_y',620)]]
   im=render(f,s,(x,y),200,170,True,True).resize((400,340),Image.Resampling.NEAREST)
   u=i%3*400;v=i//3*390
   comp.paste(im,(u,v+24));d.text((u+8,v+4),str(idx)+' '+s+' '+str((x-100,y-85)),fill='black')
   for j in range(0,200,20):
    d.text((u+j*2,v+364),str(x-100+j),fill='black')
    if j<170:d.text((u,v+24+j*2),str(y-85+j),fill='red')
  comp.save(dest/f'more{page}.png')
if __name__=='__main__':more(inputs(sys.argv[1]),Path(sys.argv[3]),Path(sys.argv[2]))
