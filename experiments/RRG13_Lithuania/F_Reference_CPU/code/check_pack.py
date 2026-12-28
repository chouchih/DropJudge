"""Read-only verification and optional fresh rebuild. No inference."""
from verify import *
import sys,tempfile
root=Path(__file__).resolve().parents[1]
def verify():
    need(manifest(root)==(root/'MANIFEST.sha256').read_text(),'private manifest')
    need(digest(root/'panel/PANEL_LOCK.json')==digest(root/'inputs/PANEL_LOCK.json'),'panel')
    need(digest(root/'panel/QUERIES.csv')==json.loads((root/'inputs/PANEL_LOCK.json').read_text())['queries'],'grid')
    print('Private manifest OK')
if __name__=='__main__':
    verify()
    if len(sys.argv)==2:
        import sample,reference,crosscheck
        src=Path(sys.argv[1])
        with tempfile.TemporaryDirectory() as tmp:
            b=Path(tmp)/'blind';d=Path(tmp)/'derived'
            sample.run(src,b);check(b)
            need(digest(b/'MANIFEST.sha256')==digest(root/'panel/BLIND_PACKAGE_MEMBERS.sha256'),'blind drift')
            reference.run(b,d);need(manifest(d)==manifest(root/'results'),'reference drift')
            crosscheck.run(src)
            print('Reproduction OK')
