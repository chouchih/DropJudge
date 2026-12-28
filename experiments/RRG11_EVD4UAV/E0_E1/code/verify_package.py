from common import *
seen=set()
for l in (ROOT/'MANIFEST.sha256').read_text().splitlines():
    h,n=l.split('  ',1);p=confined(ROOT,n)
    require(n not in seen and HEX.fullmatch(h) and p.is_file() and sha(p)==h,'manifest failure '+n);seen.add(n)
actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and p.name!='MANIFEST.sha256' and '__pycache__' not in p.parts}
require(seen==actual,'manifest coverage mismatch')
print('Verified',len(seen),'entries')
