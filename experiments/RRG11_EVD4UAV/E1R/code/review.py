"""Offline custodian-only RRG-11E1-R evidence renderer. No GT, inference or approvals."""
from __future__ import annotations
import argparse, collections, csv, hashlib, html, io, json, math, re, shutil, sys, warnings, zipfile
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from PIL import Image, ImageDraw, ImageOps
ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/"reference"
FORMS={"DATASET_REVIEW.csv":"gate_id","FRAME_REVIEW.csv":"image_id","PAIR_REVIEW.csv":"pair_id","COMPONENT_REVIEW.csv":"candidate_group"}
PANEL_SHA="70302903009caf8242f9054777e68dfdcdba0a1e86a4e39ff46cc2fbfa0ac826"
REGION_SHA="5dd4520b89aa07d08db3ebf9dbb5bfd2733069531270e02d7957f13276fbf03a"
XML="EVD4UAV/mask_attribute.xml"
ZERO=dict(gpu_calls=0,detector_calls=0,vlm_calls=0,training_calls=0,fit_calls=0,paid_api_calls=0,network_calls=0,hazydet_sealed_test_reads=0,inference_authorized=False,gt_locked=False,formal_admitted_groups=0)
HEX=re.compile(r"[0-9a-f]{64}")
ID=re.compile(r"[A-Za-z0-9_-]+")
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
def rows(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(p,rs,fields=None):
    if fields is None:fields=list(rs[0])
    with Path(p).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rs)
def keyed(rs,k):
    d={r[k]:r for r in rs};require(len(d)==len(rs),"duplicate "+k);return d
def confined(root,n):
    p=PurePosixPath(n)
    require(n and str(p)==n and not p.is_absolute() and ".." not in p.parts and "\\" not in n and ":" not in n,"unsafe path: "+n)
    x=root.joinpath(*p.parts).resolve();require(x.is_relative_to(root.resolve()),"path escape");return x
def safe_id(s):
    require(ID.fullmatch(s) is not None,"unsafe ID");return s
def manifest(root,name="MANIFEST.sha256"):
    files=sorted(p for p in root.rglob("*") if p.is_file() and p.name!=name and "__pycache__" not in p.parts)
    require(all(not p.is_symlink() and p.resolve().is_relative_to(root.resolve()) for p in files),"symlink in package")
    (root/name).write_text("".join(f"{sha(p)}  {p.relative_to(root).as_posix()}\n" for p in files),encoding="utf-8")
    return len(files)
def verify_manifest(root,name="MANIFEST.sha256"):
    seen=set()
    for l in (root/name).read_text(encoding="utf-8").splitlines():
        h,n=l.split("  ",1);p=confined(root,n)
        require(n not in seen and HEX.fullmatch(h) and p.is_file() and sha(p)==h,"manifest mismatch "+n);seen.add(n)
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name!=name and "__pycache__" not in p.parts}
    require(seen==actual,"manifest membership mismatch");return len(seen)
def dist(a,b):return (int(a,16)^int(b,16)).bit_count()
def signatures(im):
    rgb=digest(im.tobytes()); small=im.convert("L").resize((9,8),Image.Resampling.LANCZOS)
    a=list(small.get_flattened_data() if hasattr(small,"get_flattened_data") else small.getdata())
    dh=f"{sum(int(a[y*9+x]>a[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8)):016x}"
    return rgb,dh
def decode(b,r):
    require(digest(b)==r["file_sha256"],"file SHA mismatch "+r["image_id"])
    with warnings.catch_warnings():
        warnings.simplefilter("error",Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(b)) as im:
            require(im.format=="JPEG" and im.mode=="RGB" and getattr(im,"n_frames",1)==1 and im.size==(int(r["width"]),int(r["height"])),"native image mismatch "+r["image_id"])
            im.load();require(signatures(im)==(r["rgb_sha256"],r["dhash64"]),"pixel/dHash mismatch "+r["image_id"])
            return im.copy()
def load_inputs():
    rec=load(REF/"INPUT_RECEIPT.json")
    for n,h in rec["reference_members"].items():require(sha(confined(REF,n))==h,"reference SHA mismatch "+n)
    require(sha(REF/"PROVISIONAL_PANEL.csv")==PANEL_SHA and sha(REF/"PROVISIONAL_REGIONS.csv")==REGION_SHA,"frozen roster changed")
    panel=keyed(rows(REF/"PROVISIONAL_PANEL.csv"),"image_id");regions=rows(REF/"PROVISIONAL_REGIONS.csv");pairs=rows(REF/"PAIR_REVIEW_QUEUE.csv");native=keyed(rows(REF/"CUSTODIAN_NATIVE_AUDIT.csv"),"image_id");mem=keyed(rows(REF/"SELECTED_MEMBER_SHA256.csv"),"name");history=keyed(rows(REF/"HISTORY_WITNESS_IDENTITIES.csv"),"image_id")
    require(len(panel)==400 and len(regions)==9600 and len(keyed(regions,"id"))==9600 and len(keyed(pairs,"pair_id"))==48 and len(mem)==1139 and len(history)==7,"frozen input cardinality changed")
    require(set(panel)==set(native) and len({r["candidate_group"] for r in panel.values()})==14 and len({r["prefix"] for r in panel.values()})==33,"roster mismatch")
    by=collections.defaultdict(list)
    for r in regions:
        x=panel[r["image_id"]];row,col=int(r["row"]),int(r["col"]);w,h=int(x["width"]),int(x["height"])
        require(0<=row<4 and 0<=col<6 and r["id"]==f'{r["image_id"]}-r{row}c{col}' and r["candidate_group"]==x["candidate_group"] and int(r["image_width"])==w and int(r["image_height"])==h and all(math.isclose(float(r[k]),v,rel_tol=0,abs_tol=1e-9) for k,v in zip(("cx","cy","radius"),((col+.5)*w/6,(row+.5)*h/4,.08*min(w,h)))),"frozen circle mismatch")
        by[r["image_id"]].append(r)
    require(set(by)==set(panel) and all(len(x)==24 for x in by.values()),"region membership")
    for key,r in panel.items():
        safe_id(key);safe_id(r["prefix"]);safe_id(r["candidate_group"])
        require(r["name"]==f"EVD4UAV/images/{key}.jpg" and r["name"] in mem and mem[r["name"]]["sha256"]==r["file_sha256"] and native[key]["image_identity"]=="VERIFIED" and all(r[k]==native[key][k] for k in ("file_sha256","rgb_sha256","dhash64","candidate_group")),"native binding mismatch")
    require(collections.Counter(r["scope"] for r in pairs)=={"KNOWN_HISTORY":8,"CROSS_CANDIDATE_COMPONENT":40},"pair split")
    require({r["image_b"] for r in pairs if r["scope"]=="KNOWN_HISTORY"}==set(history),"history scope")
    for r in pairs:
        safe_id(r["pair_id"]);a=panel[r["image_a"]];b=history[r["image_b"]] if r["scope"]=="KNOWN_HISTORY" else panel[r["image_b"]]
        require(r["group_a"]==a["candidate_group"] and (r["scope"]=="KNOWN_HISTORY" and r["dataset_b"]=="UAVDT" or r["scope"]=="CROSS_CANDIDATE_COMPONENT" and r["group_b"]==b["candidate_group"] and a["candidate_group"]!=b["candidate_group"]),"pair identity")
        require(dist(a["dhash64"],b["dhash64"])==int(r["distance"]) and r["exact"]=="0" and not (a["file_sha256"]==b["file_sha256"] or a["rgb_sha256"]==b["rgb_sha256"]),"pair identity/distance drift")
    for r in history.values():
        require(r["official_split"]=="test" and r["image_member"]==f"UAV-benchmark-M/{r['sequence_id']}/img{int(r['frame_number']):06}.jpg","history member mismatch")
    for f,k in FORMS.items():
        a=keyed(rows(REF/f),k);expected={"DATASET_REVIEW.csv":7,"FRAME_REVIEW.csv":400,"PAIR_REVIEW.csv":48,"COMPONENT_REVIEW.csv":14}[f]
        require(len(a)==expected and all(r["decision"]=="PENDING" for r in a.values()),"review template altered")
    require(set(keyed(rows(REF/"FRAME_REVIEW.csv"),"image_id"))==set(panel) and set(keyed(rows(REF/"PAIR_REVIEW.csv"),"pair_id"))=={x["pair_id"] for x in pairs},"review form membership")
    return panel,by,pairs,native,mem,history
def verify_members(root,mem):
    paths={}
    for n,r in sorted(mem.items()):
        p=confined(root,n);require(p.is_file() and p.stat().st_size==int(r["size"]) and sha(p)==r["sha256"],"missing/different original member: "+n);paths[n]=p
    return paths
def parse_txt(s,rot=False):
    out=[]
    for i,l in enumerate(s.splitlines(),1):
        if not l.strip():continue
        t=l.split()
        try:
            require(len(t)==(6 if rot else 5),"wrong columns");c=int(t[0]);v=[float(x) for x in t[1:]]
            require(c in (0,1,2) and all(map(math.isfinite,v)),"unknown/nonfinite TXT")
            if rot:
                x,y,w,h,theta=v;require(0<=x<=1920 and 0<=y<=1080 and w>0 and h>0 and 0<=theta<=180,"RBB literal range")
            else:
                x,y,w,h=v;require(0<=x<w<=1920 and 0<=y<h<=1080,"HBB coordinates")
            out.append(dict(line=i,class_id=str(c),values=v,raw=l,valid=True))
        except (ValueError,OverflowError):out.append(dict(line=i,raw=l,valid=False))
    return out
def parse_polygon(obj):
    attrs={x.get("name"):x.text or "" for x in obj.findall("attribute")}
    try:
        require(obj.tag=="polygon","nonpolygon")
        pts=[tuple(map(float,s.split(","))) for s in obj.get("points","").split(";")]
        require(len(pts)>=3 and all(len(t)==2 and all(map(math.isfinite,t)) and 0<=t[0]<=1920 and 0<=t[1]<=1080 for t in pts),"invalid polygon")
        area=abs(sum(x1*y2-x2*y1 for (x1,y1),(x2,y2) in zip(pts,pts[1:]+pts[:1])))/2
        require(area>0,"zero area")
        return dict(type=attrs.get("type","MISSING"),points=pts,valid=True)
    except (ValueError,TypeError):return dict(type=attrs.get("type","MISSING"),valid=False)
def parse_xml(p,ids,expected=10049):
    with p.open("rb") as f:require(b"<!DOCTYPE" not in f.read(65536).upper(),"DOCTYPE forbidden")
    d={};seen=set()
    for _,e in ET.iterparse(p,events=("end",)):
        if e.tag!="image":continue
        n=PurePosixPath(e.get("name","")).stem;require(n not in seen,"duplicate XML record");seen.add(n)
        if n in ids:
            require((int(e.get("width")),int(e.get("height")))==(1920,1080),"XML dimensions");d[n]=[parse_polygon(o) for o in e]
        e.clear()
    require(len(seen)==expected and set(d)==set(ids),"XML roster mismatch");return d
def text_overlay(size,objects,kind):
    im=Image.new("RGBA",size);d=ImageDraw.Draw(im)
    colors={"0":"#32e8ff","1":"#ffbc42","2":"#ff71cf","car":"#32e8ff","bus":"#ffbc42","truck":"#8bff65"}
    for ob in objects:
        if not ob["valid"]:continue
        if kind=="HBB":
            x1,y1,x2,y2=ob["values"];d.rectangle((x1,y1,x2,y2),outline=colors[ob["class_id"]],width=3)
        else:
            pts=ob["points"];typ=ob["type"];d.line(pts+[pts[0]],fill=colors.get(typ,"#ff287f"),width=3)
    return im
def circle_overlay(size,regions):
    out=Image.new("RGBA",size);d=ImageDraw.Draw(out)
    for r in regions:
        x,y,v=(float(r[k]) for k in ("cx","cy","radius"));d.ellipse((x-v,y-v,x+v,y+v),outline="#ffffff",width=3);d.text((x+5,y+5),f'r{r["row"]}c{r["col"]}',fill="white",stroke_width=2,stroke_fill="black")
    return out
def esc(x):return html.escape(str(x),quote=True)
CSS="""body{font:16px system-ui,sans-serif;margin:24px auto;max-width:1600px;padding:0 18px;background:#f5f7fa;color:#152a3a}h1{font-size:26px}a{color:#135d9d}table{border-collapse:collapse;width:100%;background:white}td,th{padding:9px;border-bottom:1px solid #dbe4ec;text-align:left;vertical-align:top}small,.muted{color:#526477}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,650px),1fr));gap:14px}.panel{padding:10px;background:white;border:1px solid #dbe4ec}.layer{position:relative;width:100%;line-height:0}.layer img{width:100%;height:auto}.layer img.overlay{position:absolute;top:0;left:0}img{max-width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}code{overflow-wrap:anywhere}.warn{background:#fff2d7;padding:12px;border-left:4px solid #e79a24}.full .grid{grid-template-columns:1fr}.full{max-width:1960px}"""
def page(title,body,full=False):
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title><style>{CSS}</style><body class="{"full" if full else ""}"><h1>{esc(title)}</h1>{body}</body></html>'
def panel_html(title,raw,overlay=None):
    return f'<div class="panel"><b>{esc(title)}</b><div class="layer"><img src="{esc(raw)}" loading="lazy" alt="Original image">'+(f'<img class="overlay" src="{esc(overlay)}" loading="lazy" alt="Diagnostic overlay">' if overlay else "")+'</div></div>'
def table(headers,rs):
    return '<table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rs)+'</tbody></table>'
def link(path,label):return f'<a href="{esc(path)}">{esc(label)}</a>'
def make_frame(out,r,regions,native,paths,polys):
    k=r["image_id"]; raw=paths[r["name"]].read_bytes();im=decode(raw,r)
    p=out/"frames"/k;p.mkdir()
    (p/"original.jpg").write_bytes(raw)
    n_h=f"EVD4UAV/bb/{k}.txt";n_r=f"EVD4UAV/rotated_bb/{k}.txt"
    htxt=paths[n_h].read_text(encoding="utf-8-sig") if n_h in paths else None;rtxt=paths[n_r].read_text(encoding="utf-8-sig") if n_r in paths else None
    h=parse_txt(htxt or "");rot=parse_txt(rtxt or "",True)
    for n,ob,source in (("bb",h,htxt),("rotated_bb",rot,rtxt)):
        require((source is not None)==(native[n+"_present"]=="1"),"native TXT presence mismatch "+k)
        if source is not None:require(len(ob)==int(native[n+"_rows"]) and sum(not x["valid"] for x in ob)==int(native[n+"_bad"]),"native TXT count mismatch "+k)
    require(len(polys)==int(native["xml_polygons"]) and sum(not x["valid"] for x in polys)==int(native["xml_bad"]) and dict(collections.Counter(x["type"] for x in polys))==json.loads(native["xml_types"]),"native XML count mismatch "+k)
    for n,overlay in (("hbb.png",text_overlay(im.size,h,"HBB")),("xml.png",text_overlay(im.size,polys,"XML")),("queries.png",circle_overlay(im.size,regions))):
        overlay.save(p/n,compress_level=4)
    for name,n,text in (("hbb_original.txt",n_h,htxt),("rbb_original.txt",n_r,rtxt)):
        if text is not None:shutil.copyfile(paths[n],p/name)
    facts=dict(image_id=k,candidate_group=r["candidate_group"],prefix=r["prefix"],native_flags=native["flags"],hbb_present=htxt is not None,rbb_present=rtxt is not None,hbb_rows=len(h) if htxt is not None else None,rbb_rows=len(rot) if rtxt is not None else None,xml_polygons=len(polys),hbb_literal_classes=dict(collections.Counter(x["class_id"] for x in h if x["valid"])),rbb_literal_classes=dict(collections.Counter(x["class_id"] for x in rot if x["valid"])),xml_types=dict(collections.Counter(x["type"] for x in polys)),xml_unknown_types=int(native["xml_unknown_types"]),rbb_drawn=False,coverage="PENDING_BLINDED_REVIEW",region_count=len(regions),diagnostic_only=True)
    dump(p/"diagnostics.json",facts)
    body=f'<p>{link("../../index.html","Back to review index")} | {link("original.jpg","Native-resolution original")}</p><p class="warn">CUSTODIAN ONLY — no prediction or GT decision. {esc(native["flags"])}. Empty annotations are NOT verified negatives.</p>'
    body+="<p>HBB colors represent literal IDs (0 cyan / 1 amber / 2 magenta); XML colors represent literal attributes (car cyan / bus amber / truck green / other pink). No numeric-to-semantic mapping has been approved.</p>"
    body+='<div class="grid">'+panel_html("Original","original.jpg")+panel_html("HBB literal boxes — "+("present" if htxt is not None else "missing"),"original.jpg","hbb.png")+panel_html("XML publisher polygons","original.jpg","xml.png")+panel_html("Frozen 24 query circles — no truth labels","original.jpg","queries.png")+'</div>'
    body+="<h2>Rotated boxes (literal rows only)</h2><p>Angle and axis conventions have not been authenticated. No rotated geometry is guessed or used. Compare original values if present.</p>"+(f'<pre>{esc(rtxt)}</pre>' if rtxt is not None else '<p>Publisher TXT absent.</p>')+f'<h2>Diagnostic counts</h2><pre>{esc(json.dumps(facts,indent=2))}</pre>'
    (p/"index.html").write_text(page(k,body,True),encoding="utf-8")
    dump(p/"EVIDENCE.json",dict(status="UNREVIEWED_VISUAL_EVIDENCE_NOT_ADMISSION",image_id=k,original_file_sha256=r["file_sha256"],files={q.name:sha(q) for q in sorted(p.iterdir()) if q.is_file()}))
    return facts
def history_data(archive,history,out):
    """Reads only the seven exact frozen JPEG members, never opens GT entries."""
    result={};receipt={"requested_unique":len(history),"archive_used":False,"status":"HISTORY_ORIGINALS_NOT_PROVIDED"}
    if archive is None or not archive.is_file():
        return result,receipt
    identity=load(REF/"UAVDT_ARCHIVE_IDENTITY.json")
    if archive.stat().st_size!=int(identity["bytes"]) or sha(archive)!=identity["sha256"]:
        receipt["status"]="BLOCKED_HISTORY_ARCHIVE_IDENTITY_MISMATCH";return result,receipt
    receipt.update(archive_used=True,status="HISTORY_ARCHIVE_VERIFIED",archive_sha256=identity["sha256"])
    with zipfile.ZipFile(archive) as z:
        for k,r in sorted(history.items()):
            try:
                info=z.getinfo(r["image_member"]);require(info.file_size<=20_000_000,"history JPEG too large")
                b=z.read(info);decode(b,r)
                p=out/"history"/(safe_id(k)+".jpg");p.write_bytes(b);result[k]=p
            except (KeyError,ValueError,zipfile.BadZipFile,OSError) as e:
                print("HISTORY BLOCKED",k,str(e),flush=True)
    receipt["verified_unique"]=len(result)
    if len(result)!=len(history):receipt["status"]="HISTORY_PARTIAL_MEMBER_VERIFICATION"
    return result,receipt
def thumb(path,dim):
    with Image.open(path) as im:return ImageOps.contain(im.convert("RGB"),dim)
def pair_sheet(out,r,hfiles):
    a=out/"frames"/r["image_a"]/"original.jpg";hist=r["scope"]=="KNOWN_HISTORY"
    b=hfiles.get(r["image_b"]) if hist else out/"frames"/r["image_b"]/"original.jpg"
    outp=out/"pairs"/(r["pair_id"]+".jpg")
    canvas=Image.new("RGB",(1960,630),"#f1f5f8");d=ImageDraw.Draw(canvas)
    d.text((12,8),f'PAIR {r["pair_id"]} | {r["scope"]} | dHash distance {r["distance"]} (lead only)',fill="#203246")
    for x,f,k in ((10,a,r["image_a"]),(990,b,r["image_b"])):
        d.text((x,31),k,fill="#203246")
        if f is not None:
            im=thumb(f,(960,540));canvas.paste(im,(x+(960-im.width)//2,55+(540-im.height)//2))
        else:
            d.rectangle((x,55,x+959,594),fill="#dbe3e9");d.text((x+22,270),"HISTORICAL ORIGINAL NOT VERIFIED / MISSING",fill="#203246")
    d.text((12,608),"UNREVIEWED: similarity does not establish duplication, distinct sites, or independence.",fill="#203246")
    canvas.save(outp,quality=88)
    return dict(**r,visual_status="BOTH_ORIGINALS_VERIFIED_REVIEW_PENDING" if b is not None else "BLOCKED_HISTORY_ORIGINAL_NOT_VERIFIED",sheet=outp.relative_to(out).as_posix(),sheet_sha256=sha(outp),decision="PENDING")
def group_sheet(out,group,rs):
    rs=sorted(rs,key=lambda r:(r["prefix"],int(r["frame_index"])))
    cols=4;w,h=390,248;canvas=Image.new("RGB",(cols*w,42+math.ceil(len(rs)/cols)*h),"#f1f5f8");d=ImageDraw.Draw(canvas);d.text((12,10),f"{group} | {len(rs)} selected frames | CANDIDATE COMPONENT, NOT VERIFIED SITE",fill="#203246")
    for i,r in enumerate(rs):
        x=(i%cols)*w;y=42+(i//cols)*h
        im=thumb(out/"frames"/r["image_id"]/"original.jpg",(380,214));canvas.paste(im,(x+5+(380-im.width)//2,y+3))
        d.text((x+5,y+220),r["image_id"],fill="#203246")
    p=out/"groups"/(group+".jpg");canvas.save(p,quality=86);return p.relative_to(out).as_posix()
def source_outputs(out,panel,pairs,history_receipt):
    groupby=collections.defaultdict(list);prefixby=collections.defaultdict(list)
    for r in panel.values():groupby[r["candidate_group"]].append(r);prefixby[r["prefix"]].append(r)
    ps=[]
    for k,rs in sorted(prefixby.items()):
        ps.append(dict(prefix=k,candidate_group=rs[0]["candidate_group"],selected_frames=len(rs),min_filename_index=min(int(r["frame_index"]) for r in rs),max_filename_index=max(int(r["frame_index"]) for r in rs),mapped_altitudes=";".join(sorted({r["altitude_m"] for r in rs})),site="UNKNOWN",flight_session="UNKNOWN",source_status="FILENAME_METADATA_ONLY_PENDING"))
    write(out/"PREFIX_SOURCE_QUEUE.csv",ps)
    gs=[]
    for k,rs in sorted(groupby.items()):
        sheet=group_sheet(out,k,rs)
        gs.append(dict(candidate_group=k,prefixes=";".join(sorted({r["prefix"] for r in rs})),selected_frames=len(rs),history_leads=sum(r["scope"]=="KNOWN_HISTORY" and r["group_a"]==k for r in pairs),cross_component_leads=sum(r["scope"]=="CROSS_CANDIDATE_COMPONENT" and k in (r["group_a"],r["group_b"]) for r in pairs),sheet=sheet,sheet_sha256=sha(out/sheet),source_status="CONSERVATIVE_COMPONENT_NOT_VERIFIED_INDEPENDENT",decision="PENDING"))
    write(out/"COMPONENT_SOURCE_QUEUE.csv",gs)
    gateinfo=[
        ("LICENSE_RESEARCH_USE","Publisher README names research applications/citation; no explicit license verified","Find terms or separate permission/evidence; do not infer permission from public download"),
        ("PUBLISHER_VERSION_NATIVE_NO_PATCH","Selected member hashes and RGB identity verified against recovered user archive; publisher official digest unverified","Authenticate dataset version/natural-image status; no claim of patch absence from filename"),
        ("KNOWN_PROJECT_HISTORY_NONUSE","1200 prior signatures were screened; history completeness not established; 8 selected historical leads","Enumerate actual completed historical scopes; document non-use and adjudicate each history pair"),
        ("DETECTOR_TRAINING_EXPOSURE_DOCUMENTED","No verified training corpus non-exposure established","Document detector revision and known data exposure, remaining unknowns; no negative proof by hash alone"),
        ("STRICT_TARGET_TAXONOMY_AND_ANNOTATION_COVERAGE_RULE","Publisher README lists Car/Bus/Truck; XML literal attributes shown; TXT mapping and RBB angle convention not authenticated","Authenticate class mapping, geometry contract, ignore/coverage policy; adjudicate all 400 images"),
        ("BLIND_CUSTODIAN_SEPARATION","This output is custodian-only and has no model predictions or regional GT","Designate real blinded reviewers, seal evidence and isolate outcome access"),
        ("SUPPLEMENTARY_ONLY_PROTOCOL_APPROVAL","Frozen 400 x 24 descriptive protocol, not original RRG10 confirmation","Research lead must separately approve scope; do not modify frozen protocol or authorize inference"),
    ]
    write(out/"DATASET_GATE_GUIDE.csv",[dict(gate_id=g,existing_evidence=e,required_review=r,decision="PENDING") for g,e,r in gateinfo])
    for f in ("PUBLISHER_README.md","A3_REPORT.md","EVD_ARCHIVE_IDENTITY.json","PROTOCOL_E11.json","VISUAL_DEPENDENCY_EDGES.csv","INPUT_RECEIPT.json"):
        shutil.copyfile(REF/f,out/"evidence_reference"/f)
    return gs
def index_page(out,fr,prs,gs,receipt):
    ordered=sorted(fr,key=lambda r:(r["native_flags"]=="STRUCTURE_ONLY_COVERAGE_UNPROVEN",r["image_id"]))
    body=f'<p class="warn">CUSTODIAN ONLY. No predictions, no GT labels, no admissions. 400 frozen frames / 9,600 regions / 48 leads. Historical status: {esc(receipt["status"])}. Reviewers must work independently before reconciliation.</p>'
    body+='<p>'+link("DATASET_GATE_GUIDE.csv","Dataset gate guide")+" | "+link("PREFIX_SOURCE_QUEUE.csv","33 prefix source queue")+" | "+link("forms/FRAME_REVIEW.csv","Frame review form (blank)")+'</p>'
    body+="<h2>Frame review (52 flagged frames first; all 400 retained)</h2>"+table(["Image","Component","Native diagnostic","HBB rows","XML polygons"],[[link(f'frames/{r["image_id"]}/index.html',r["image_id"]),esc(r["candidate_group"]),esc(r["native_flags"]),esc(r["hbb_rows"]),esc(r["xml_polygons"])] for r in ordered])
    body+="<h2>48 similarity leads</h2>"+table(["Pair","A","B","Distance","Evidence status"],[[link(r["sheet"],r["pair_id"]),esc(r["image_a"]),esc(r["image_b"]),esc(r["distance"]),esc(r["visual_status"])] for r in prs])
    body+="<h2>14 conservative components (not independent sites)</h2>"+table(["Component","Frames","Prefixes","History leads","Cross component leads"],[[link(r["sheet"],r["candidate_group"]),esc(r["selected_frames"]),esc(r["prefixes"]),esc(r["history_leads"]),esc(r["cross_component_leads"])] for r in gs])
    (out/"index.html").write_text(page("RRG-11E1-R blinded custodian review",body),encoding="utf-8")
def build(data,out,archive=None):
    panel,by,pairs,native,mem,history=load_inputs()
    require(not out.exists(),"output already exists; do not overwrite")
    require(not out.resolve().is_relative_to(data.resolve()) and not out.resolve().is_relative_to(ROOT.resolve()),"output must be separate from input/code")
    paths=verify_members(data,mem);xml=parse_xml(paths[XML],set(panel))
    out.mkdir(parents=True)
    for d in ("frames","pairs","groups","history","forms","evidence_reference"):(out/d).mkdir()
    for f in FORMS:shutil.copyfile(REF/f,out/"forms"/f)
    fr=[]
    for i,(k,r) in enumerate(panel.items(),1):
        fr.append(make_frame(out,r,by[k],native[k],paths,xml[k]))
        if i%50==0: print(f"Frames rendered {i}/400",flush=True)
    frrows=[dict(**r,review_page=f'frames/{r["image_id"]}/index.html',evidence_index=f'frames/{r["image_id"]}/EVIDENCE.json',evidence_sha256=sha(out/"frames"/r["image_id"]/"EVIDENCE.json")) for r in fr]
    for r in frrows:
        for key in ("hbb_literal_classes","rbb_literal_classes","xml_types"):r[key]=json.dumps(r[key],sort_keys=True)
    write(out/"FRAME_DIAGNOSTIC_QUEUE.csv",frrows)
    hfiles,receipt=history_data(archive,history,out)
    prs=[pair_sheet(out,r,hfiles) for r in pairs];write(out/"PAIR_EVIDENCE_QUEUE.csv",prs)
    gs=source_outputs(out,panel,prs,receipt)
    index_page(out,fr,prs,gs,receipt)
    s=dict(status="CUSTODIAN_REVIEW_MATERIALS_READY_NOT_ADMITTED",frozen_panel_sha256=PANEL_SHA,frozen_regions_sha256=REGION_SHA,verified_native_members=len(paths),frame_pages=len(fr),original_images=len(fr),flagged_frames=sum(x["native_flags"]!="STRUCTURE_ONLY_COVERAGE_UNPROVEN" for x in fr),regions_preserved=9600,query_ground_truth_rows_generated=0,pair_sheets=len(prs),two_verified_image_pairs=sum(x["visual_status"]=="BOTH_ORIGINALS_VERIFIED_REVIEW_PENDING" for x in prs),blocked_history_pairs=sum(x["visual_status"]!="BOTH_ORIGINALS_VERIFIED_REVIEW_PENDING" for x in prs),history=receipt,component_sheets=len(gs),filename_prefixes=33,coverage_verified=0,review_decisions_completed=0,review_defaults="ALL_PENDING",independent_source_groups_verified=0,original_RRG10_unchanged=True,**ZERO)
    dump(out/"SUMMARY.json",s);print(json.dumps(s,indent=2),flush=True)
    print("Output manifest entries:",manifest(out),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data-root",required=True,type=Path);p.add_argument("--out",required=True,type=Path);p.add_argument("--history-uavdt-zip",type=Path);a=p.parse_args()
    verify_manifest(ROOT);build(a.data_root,a.out,a.history_uavdt_zip)
if __name__=="__main__":
    try:main()
    except Exception as e:print("BLOCKED:",e,file=sys.stderr);sys.exit(2)
