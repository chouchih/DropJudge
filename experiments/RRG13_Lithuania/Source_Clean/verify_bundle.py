from pathlib import Path
from hashlib import sha256
import sys
base=Path(__file__).resolve().parent
if len(sys.argv)>1:
 actual=Path(sys.argv[1]);records=[(sha256(p.read_bytes()).hexdigest(),actual/p.name) for p in sorted((base/'output').glob('*')) if p.is_file()]
else:
 records=[]
 for line in (base/'MANIFEST.sha256').read_text().splitlines():
  h,n=line.split('  ',1);records.append((h,base/n))
for h,p in records:
 if sha256(p.read_bytes()).hexdigest()!=h:raise SystemExit('Mismatch: '+p.name)
print('Verified',len(records),'files.')
