#!/usr/bin/env python3
"""Pack locked output records only, never images or authority/reference files."""
import argparse, hashlib, json, zipfile
from pathlib import Path

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def package(root, target):
    root=root.resolve(); target=target.resolve()
    manifest=root/"RESULT_SHA256SUMS"
    if target.exists() or target.is_relative_to(root) or not manifest.is_file():
        raise ValueError("new ZIP outside result tree and valid manifest required")
    members=[]
    for line in manifest.read_text().splitlines():
        sha,name=line.split("  ",1)
        p=root/name
        if Path(name).is_absolute() or ".." in Path(name).parts or not p.resolve().is_relative_to(root) or p.is_symlink() or not p.is_file() or digest(p)!=sha:
            raise ValueError("invalid/mismatching locked result: "+name)
        if p.suffix.lower() in (".jpg",".jpeg",".png",".pt",".safetensors") or name in members:
            raise ValueError("invalid result member: "+name)
        members.append(name)
    if "RUN_STATUS.json" not in members:raise ValueError("missing run status")
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in [*members,"RESULT_SHA256SUMS"]:
            z.write(root/name,name)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise ValueError("result ZIP CRC failed")
    side=Path(str(target)+".sha256")
    with side.open("x") as f:f.write(digest(target)+"  "+target.name+"\n")
    print(json.dumps({"zip":str(target),"sidecar":str(side),"status":json.loads((root/"RUN_STATUS.json").read_text())["status"]}))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--zip",type=Path,required=True)
    a=p.parse_args();package(a.run,a.zip)
