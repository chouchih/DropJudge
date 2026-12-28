"""Replay aggregate decisions and stage the paper figures without model access."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream, delimiter="\t"))

def csv_out(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)

def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def stage(work):
    manifest = read_tsv(ROOT / "manifest.tsv")[1:]
    for name, digest in manifest:
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Changed input: " + name)
    shutil.copytree(ROOT / "src", work)
    for f in (ROOT / "data").rglob("*.tsv"):
        csv_out(work / f.relative_to(ROOT / "data").with_suffix(".csv"), read_tsv(f))
    for f in (work / "table_styles").glob("*.txt"):
        f.with_suffix(".template").write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    for name in ("UAVDT", "EVD4UAV"):
        draws = read_tsv(ROOT / "draws" / (name + ".tsv"))
        raw = bytes(int(i) for row in draws for i in row)
        (work / "RRG12AB/05_Replay" / (name + "_draws.bin")).write_bytes(raw)

def percentile(values, p):
    x = sorted(values)
    pos = p * (len(x)-1)
    k = int(pos)
    return x[k] + (x[k+1]-x[k])*(pos-k)

def external(work):
    data = work / "Lithuania"
    groups = records(data / "by_group.csv")
    totals = records(work / "inputs/LT_five_methods.csv")
    loo = records(data / "leave_one_out.csv")
    pairs = records(data / "paired.csv")
    weights = [list(map(int,r)) for r in read_tsv(ROOT / "draws/Lithuania.tsv")]
    assert len(weights)==2000 and all(len(w)==7 and min(w)>=0 and sum(w)==7 for w in weights)
    assert len(groups)==21 and len(loo)==21 and len(pairs)==3 and len(totals)==15
    for model in ("Risk","Original","Score"):
        assert sum(int(r[model+"_selected"]) for r in groups)==993
    for pair in pairs:
        endpoint = pair["endpoint"]
        part = sorted((r for r in groups if r["endpoint"]==endpoint), key=lambda r:r["group_hint"])
        assert [r["group_hint"] for r in part]==["L"+str(i) for i in range(1,8)]
        n = [int(r["n"]) for r in part]
        delta = [int(r["Risk_pass"])-int(r["Score_pass"]) for r in part]
        assert delta==[int(r["risk_only_pass"])-int(r["score_only_pass"]) for r in part]
        assert sum(n)==int(pair["n"]) and sum(delta)==int(pair["Risk_minus_Score_pass_count"])
        for model in ("D1","M1","Original","Score","Risk"):
            row, = [r for r in totals if r["method"]==model and r["proxy"]==endpoint]
            assert sum(int(r[model+"_pass"]) for r in part)==int(row["PASS"])
            assert sum(int(row[s]) for s in ("PASS","NONPASS","CONFIRM"))==sum(n)==int(row["n"])
        values = [100*sum(i*j for i,j in zip(w,delta))/sum(i*j for i,j in zip(w,n)) for w in weights]
        assert int(pair["valid_draws"])==len(values)
        for key,value in (("lo",percentile(values,.025)),("hi",percentile(values,.975)),("delta_pp",100*sum(delta)/sum(n))):
            assert math.isclose(value,float(pair[key]),abs_tol=1e-10)
        for i,r in enumerate(part):
            line, = [x for x in loo if x["endpoint"]==endpoint and x["removed"]==r["group_hint"]]
            assert sum(n)-n[i]==int(line["n"]) and sum(delta)-delta[i]==int(line["delta_count"])
            assert math.isclose(100*int(line["delta_count"])/int(line["n"]),float(line["delta_pp"]),abs_tol=1e-10)
        print("Lithuania", endpoint, "Risk minus Score:", sum(delta), "of", sum(n))
    print("Verified 3 Lithuania contrasts and 21 leave-one-group-out rows.")

def photos(work, val):
    # Recreate center-in-circle labels from user-supplied, unmodified STVD v1 files.
    dst = work / "cases"
    meta = json.loads((dst / "Zenodo_members.json").read_text(encoding="utf8"))
    hashes = {}
    for member,digest,_,compressed_size in meta:
        source = val / Path(member).parent.name / Path(member).name
        if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
            raise ValueError("Expected the original STVD validation member: "+member)
        hashes[source.name] = digest
        shutil.copyfile(source, dst/source.name)
    def circle(frame,i,j):
        width,height = 1920,1080
        cx,cy,r = (j+.5)*width/6,(i+.5)*height/4,.08*min(width,height)
        boxes = []
        for line,txt in enumerate((dst/(frame+".txt")).read_text(encoding="utf-8-sig").splitlines(),1):
            cls,x,y,w,h = map(float,txt.split())
            if int(cls) in (0,1,2) and math.hypot(x*width-cx,y*height-cy)<=r:
                xyxy = [(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height]
                boxes.append(dict(category=str(int(cls)),line=line,xyxy=xyxy))
        return dict(dataset="STVD",frame=frame,id=f"STVD:val:{frame}:{i}:{j}",width=width,height=height,
                    cx=cx,cy=cy,radius=r,label="positive" if boxes else "negative",targets=len(boxes),
                    reference_boxes=json.dumps(boxes))
    display = json.loads((dst/"figure1_display.json").read_text(encoding="utf8"))
    cases = []
    for item in display:
        row = circle(item["frame"],*map(int,item["grid"]))
        # All three displayed historical examples went from PASS to NONPASS.
        row.update(D1="PASS",review="NONPASS",selected="1",u_answer=item["display_answer"])
        cases.append(dict(row=row,sha256=hashes[item["frame"]+".jpg"],veto=item["veto"]))
    assert [c["row"]["label"] for c in cases]==["positive","negative","positive"]
    (dst/"records.json").write_text(json.dumps(cases),encoding="utf8")
    second = work/"stvd2/inputs"
    frame = display[0]["frame"]
    shutil.copyfile(dst/(frame+".jpg"),second/(frame+".jpg"))
    disks = [circle(frame,i,j) for i in range(4) for j in range(6)]
    csv_out(second/"STVD_queries.csv",[list(disks[0])]+[list(d.values()) for d in disks])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,help="Write six table fragments to a new directory outside the checkout.")
    parser.add_argument("--figures",action="store_true",help="Also draw Figures 3 to 7.")
    parser.add_argument("--stvd-val",type=Path,help="Add Figures 1 and 2 using the STVD val folder containing images and labels.")
    opt = parser.parse_args()
    if not __debug__:
        parser.error("Disable Python optimization to keep validation active.")
    if (opt.figures or opt.stvd_val) and not opt.out:
        parser.error("Use --out with figure requests.")
    if opt.out and (opt.out.exists() or opt.out.resolve().is_relative_to(ROOT.parent)):
        parser.error("Use a new output folder outside the project checkout.")
    with tempfile.TemporaryDirectory(prefix="dropjudge_") as temp:
        work = Path(temp)/"src"
        stage(work)
        def run(script):
            subprocess.run([sys.executable,"-B","-X","utf8",str(work/script)],cwd=work,check=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/"development/check_summary.py")],check=True)
        run("RRG12AB/05_Replay/verify.py")
        external(work)
        run("make_tables.py")
        tables = list((work/"tables").glob("*.tex"))
        assert len(tables)==6
        print("Rebuilt all six tables.")
        results = tables.copy()
        if opt.figures or opt.stvd_val:
            run("charts.py")
            run("figure5_02.py")
            if opt.stvd_val:
                photos(work,opt.stvd_val)
                run("historical_photo.py")
                run("stvd2/draw_figure2.py")
            for directory in (work/"figures",work/"stvd2/figures"):
                results.extend(directory.glob("Figure*.*"))
        if opt.out:
            opt.out.mkdir(parents=True,exist_ok=False)
            for f in results:
                shutil.copyfile(f,opt.out/f.name)
            print("Wrote",len(results),"files to",opt.out)

if __name__=="__main__":
    main()
