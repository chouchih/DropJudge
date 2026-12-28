"""One CPU execution as the same nonroot user as D1; package/receipt only, no model."""
import argparse,hashlib,json,os,shutil,subprocess,sys,traceback,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
UID=64211
def need(x,msg):
    if not x:raise ValueError(msg)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def verify(root,filename):
    roster={}
    for line in (root/filename).read_text().splitlines():
        h,n=line.split("  ",1);p=root/n
        need(n not in roster and p.resolve().is_relative_to(root) and p.is_file() and not p.is_symlink() and sha(p)==h,"member "+n);roster[n]=h
    need({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()}==set(roster)|{filename},"member roster")
def run(a):
    need(os.geteuid()==0,"root coordinator only; actual CPU runs as UID 64211")
    verify(ROOT,"PACKAGE_SHA256SUMS")
    stage=a.stage.resolve();need(a.stage.is_absolute() and not stage.exists() and stage.is_relative_to(Path("/var/tmp")) and not stage.is_relative_to(ROOT),"use fresh /var/tmp stage")
    stage.mkdir(mode=0o755);stage.chmod(0o755)
    report={"status":"BLOCKED","gpu_calls":0,"detector_calls":0,"vlm_calls":0,"gt_reads":0}
    try:
        # Reuse already-successful nonroot runtime and original blind images; no new relocation.
        rt=json.loads(a.runtime_receipt.read_text())
        need(rt["status"]=="HOST_RUNTIME_RELOCATION_PASS_NO_INFERENCE" and rt["comparison"]["isolated_and_normal_numpy_match"] is True,"runtime receipt")
        python=Path(rt["python"]);need(python.is_file() and sha(python)==rt["relocated_identity"]["exe_sha256"],"runtime binary")
        package=stage/"package";shutil.copytree(ROOT,package)
        for p in [package,*package.rglob("*")]:
            need(not p.is_symlink(),"symlink package");os.chmod(p,0o755 if p.is_dir() else 0o644)
        verify(package,"PACKAGE_SHA256SUMS")
        work=stage/"work";work.mkdir(mode=0o700);os.chown(work,UID,UID)
        home=work/"home";home.mkdir(mode=0o700);os.chown(home,UID,UID)
        env={k:v for k,v in os.environ.items() if k not in ("PYTHONPATH","PYTHONHOME","PYTHONSTARTUP","LD_PRELOAD")}
        env.update(HOME=str(home),PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",YOLO_AUTOINSTALL="false")
        if rt["ld_library_path"] is None:env.pop("LD_LIBRARY_PATH",None)
        else:env["LD_LIBRARY_PATH"]=rt["ld_library_path"]
        result=work/"E4_RESULT"
        with (stage/"CPU_ACTUAL.log").open("x") as log:
            p=subprocess.run([sys.executable,"-B",str(package/"drop_exec.py"),str(python),"-B",str(package/"freeze_e4.py"),"--images",str(a.images.resolve()),"--out",str(result)],env=env,cwd=home,stdout=log,stderr=subprocess.STDOUT)
        need(p.returncode==0,"CPU stage returned "+str(p.returncode))
        verify(result,"RESULT_SHA256SUMS")
        summary=json.loads((result/"SUMMARY.json").read_text());need(summary["status"]=="M1_AND_SV_ROUTE_TASKS_LOCKED_NO_VLM" and summary["gt_reads"]==summary["vlm_calls"]==0,"result scope")
        output=stage/"DropJudge_RRG11E4_Route_Freeze_Results.zip"
        with zipfile.ZipFile(output,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(result.iterdir()):z.write(f,f.name)
        with zipfile.ZipFile(output) as z:need(z.testzip() is None,"result ZIP CRC")
        (stage/(output.name+".sha256")).write_text(sha(output)+"  "+output.name+"\n")
        report.update(status="COMPLETE_LOCKED",result_zip=str(output),K=summary["K_per_arm"],unique_union=summary["unique_union"])
    except Exception as e:
        report["error"]=str(e);(stage/"ERROR.log").write_text(traceback.format_exc())
    finally:
        (stage/"HOST_RUN_RECEIPT.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,indent=2))
    return 0 if report["status"]=="COMPLETE_LOCKED" else 2
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stage",type=Path,required=True);p.add_argument("--runtime-receipt",type=Path,default=Path("/var/tmp/DropJudge_RRG11E3_Runtime_Relocated_V2/RUNTIME_RELOCATION.json"));p.add_argument("--images",type=Path,default=Path("/var/tmp/DropJudge_RRG11E3_CustodyHost_Run_V2/blind/images"));raise SystemExit(run(p.parse_args()))
