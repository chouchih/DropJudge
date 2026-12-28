"""Pack exact generated output plus actual execution log; no dataset discovery."""
from pathlib import Path
import argparse, zipfile, hashlib, shutil
from review import ROOT, require, sha, verify_manifest, load

def pack(run,out,log,intake):
    require(not out.exists() and not out.with_name(out.name+".sha256").exists(),"output exists")
    require(not out.resolve().is_relative_to(run.resolve()),"archive cannot be inside result directory")
    require(log.is_file(),"actual server log missing")
    n=verify_manifest(run)
    s=load(run/"SUMMARY.json")
    require(s["status"]=="CUSTODIAN_REVIEW_MATERIALS_READY_NOT_ADMITTED" and s["frame_pages"]==400 and s["pair_sheets"]==48 and s["component_sheets"]==14 and not s["inference_authorized"],"incomplete results")
    entries=[(p,p.relative_to(run).as_posix()) for p in sorted(run.rglob("*")) if p.is_file()]
    require(load(intake/"STATUS.json")["status"]=="REVIEW_INTAKE_STRUCTURE_ONLY_NO_LOCK","intake status missing")
    entries+=[(log,"execution_logs/ACTUAL_RUN.log"),(ROOT/"MANIFEST.sha256","execution_logs/FIXED_CODE_MANIFEST.sha256"),(intake/"STATUS.json","blank_intake/STATUS.json"),(intake/"REVIEW_INTAKE.csv","blank_intake/REVIEW_INTAKE.csv")]
    seen=set();manifest=[]
    with zipfile.ZipFile(out,"x",allowZip64=True) as z:
        for p,name in entries:
            require(name not in seen and not p.is_symlink(),"duplicate or symlink")
            seen.add(name);manifest.append(f"{sha(p)}  {name}\n");z.write(p,name,compress_type=zipfile.ZIP_STORED if p.suffix.lower() in {".jpg",".png",".jpeg"} else zipfile.ZIP_DEFLATED,compresslevel=4)
        z.writestr("PACKAGE_SHA256SUMS","".join(manifest),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(out) as z:
        require(z.testzip() is None,"ZIP CRC fail")
        require(len(z.namelist())==len(seen)+1,"ZIP member count")
        for l in manifest:
            h,name=l.rstrip("\n").split("  ",1)
            with z.open(name) as f:require(hashlib.file_digest(f,"sha256").hexdigest()==h,"ZIP member identity "+name)
    out.with_name(out.name+".sha256").write_text(f"{sha(out)}  {out.name}\n")
    print("PACK VERIFIED",n,"generated files",out.stat().st_size,"bytes")
def main():
    p=argparse.ArgumentParser();p.add_argument("--run-dir",required=True,type=Path);p.add_argument("--out",required=True,type=Path);p.add_argument("--log",required=True,type=Path);p.add_argument("--intake-dir",required=True,type=Path);a=p.parse_args();pack(a.run_dir,a.out,a.log,a.intake_dir)
if __name__=="__main__":
    try:main()
    except Exception as e:raise SystemExit("BLOCKED: "+str(e))
