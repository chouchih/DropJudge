"""Package only allowlisted CPU preflight receipts, never labels/images/weights."""
import argparse,hashlib,zipfile
from pathlib import Path
from preflight import ROOT,load,need,fsha,safe_file
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--blind',type=Path,required=True);a.add_argument('--server-report',type=Path,required=True);a.add_argument('--zip',type=Path,required=True);x=a.parse_args()
 p=x.blind/'PROJECTION_RECEIPT.json';r=x.server_report/'SERVER_PREFLIGHT.json'
 need(safe_file(p) and safe_file(r),'missing receipt')
 for file in (p,r):
  d=load(file);need(d.get('inference_authorized') is False,'unexpected authorization in preflight')
 need(not x.zip.exists() and not x.zip.with_suffix('.zip.sha256').exists(),'refuse overwrite')
 files={'PROJECTION_RECEIPT.json':p.read_bytes(),'SERVER_PREFLIGHT.json':r.read_bytes(),'CPU_TESTS.txt':(ROOT/'validation/CPU_TESTS.txt').read_bytes()}
 m=''.join(hashlib.sha256(b).hexdigest()+'  '+n+'\n' for n,b in sorted(files.items())).encode()
 with zipfile.ZipFile(x.zip,'x',zipfile.ZIP_DEFLATED) as z:
  for n,b in files.items():z.writestr(n,b)
  z.writestr('PACKAGE_SHA256SUMS',m)
 with zipfile.ZipFile(x.zip) as z:
  need(z.testzip() is None,'CRC fail')
  for l in z.read('PACKAGE_SHA256SUMS').decode().splitlines():
   h,n=l.split('  ',1);need(hashlib.sha256(z.read(n)).hexdigest()==h,'internal hash mismatch')
 side=x.zip.with_suffix('.zip.sha256');side.write_text(fsha(x.zip)+'  '+x.zip.name+'\n')
 print(x.zip,side)
