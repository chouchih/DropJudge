"""Rebuild review tiles with IDs above circles, so no central image pixels are covered."""
from pathlib import Path
import argparse,collections,io,zipfile,math
from PIL import Image,ImageDraw
from build_geometry import rows,sha,bsha,font,EXPECTED_REVIEW,PANEL,REGIONS
def main(review,panel,geo,out):
 assert sha(review)==EXPECTED_REVIEW and sha(panel)==PANEL
 out.mkdir(exist_ok=False,parents=True);(out/'all').mkdir();(out/'empty').mkdir()
 p=rows(panel);g=collections.defaultdict(list)
 for r in rows(geo):g[r['image_id']].append(r)
 z=zipfile.ZipFile(review);seq=[];empties=[]
 colors={'NO_ANNOTATION_CONTACT':'#76ecff','CENTER_SUPPORTED':'#c5ff58','CENTER_UNSUPPORTED':'#ffb347','PARTIAL_OR_UNKNOWN':'#ffb347','EMPTY_BOTH':'#c9d0d7'}
 for idx,r in enumerate(p):
  k=r['image_id'];raw=z.read('frames/'+k+'/original.jpg');assert bsha(raw)==r['file_sha256']
  im=Image.open(io.BytesIO(raw)).convert('RGB').resize((960,540),Image.Resampling.LANCZOS);d=ImageDraw.Draw(im)
  for q in g[k]:
   x,y,rad=[float(q[f])/2 for f in ('cx','cy','radius')];c=colors[q['candidate']]
   d.ellipse((x-rad,y-rad,x+rad,y+rad),outline=c,width=2)
   d.text((x,y-rad-3),q['row']+q['col'],font=font(12),fill=c,stroke_width=1,stroke_fill='#101820',anchor='ms')
  fname=out/f'{idx:03}.jpg';im.save(fname,quality=93);seq.append((idx,k,fname))
  if g[k][0]['candidate']=='EMPTY_BOTH':empties.append((idx,k,fname))
 for name,v in [('all',seq),('empty',empties)]:
  for start in range(0,len(v),4):
   batch=v[start:start+4];sheet=Image.new('RGB',(1928,math.ceil(len(batch)/2)*568),'white');d=ImageDraw.Draw(sheet)
   for i,(ix,k,f) in enumerate(batch):
    x=(i%2)*964;y=(i//2)*568;d.text((x+4,y+2),f'{ix:03d} {k}',font=font(18),fill='#17243c');sheet.paste(Image.open(f),(x,y+25))
   sheet.save(out/name/f'{start//4+1:03}.jpg',quality=94)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('review','panel','geo','out'):p.add_argument('--'+k,type=Path,required=True)
 a=p.parse_args();main(a.review,a.panel,a.geo,a.out)
