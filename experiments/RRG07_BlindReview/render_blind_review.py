#!/usr/bin/env python3
"""Deterministic operator-only rendering of exact source images for RRG07 review.
No model calls. The reviewer ZIP contains only anonymous views and blank forms.
"""
import argparse,csv,hashlib,io,json,math,zipfile
from pathlib import Path
from PIL import Image,ImageDraw
FIELDS=['review_code','center_car_truck_bus','any_vehicle_partial_overlap','visibility','boundary_uncertainty','notes']
INSTRUCTIONS="""# RRG-07 双口径盲审（每位审阅者独立填写）

此包为诊断性人工复核材料，不包含真实标签、预测动作、场景编号或漏检类别。
每个编号是一张同源全图与局部放大图，红圈均表示同一个查询区域；全图为原像素尺寸，局部为最近邻放大（仅便于观察）。人工查看图不等同于历史 Qwen 原请求像素。

请独立填写 reviewer_A.csv 或 reviewer_B.csv，不参考另一位的答案，不使用检测器或外部预测。每个样本都填写：
- center_car_truck_bus：可识别的汽车、卡车、公交车的视觉中心是否在红圈内？yes / no / unsure。
- any_vehicle_partial_overlap：自行车、汽车、厢式车、卡车、三轮车、摩托、公交等任意车辆，是否有部分进入红圈？yes / no / unsure。
- visibility：clear（清楚）/ difficult（困难但可判断）/ unassessable（无法可靠判断）。
- boundary_uncertainty：是否因边界、遮挡或目标中心难以确定而不确定？yes / no / unsure。
- notes：可选，记录小目标、模糊、遮挡、边缘或类别不确定等可观察现象。不猜测模型内部原因。

看不清不能填 no；不确定填 unsure。两项占用口径分别作答，不把部分重叠当成中心在圈。
不要判断地形、降落安全、模型正确与否。保留所有编号，不修改样本；可分批完成。
请返回填写好的 CSV；分析者将保留两份原始答案并记录分歧，不用本轮诊断覆写真值或声明独立性能验证。
"""
def sha(b):return hashlib.sha256(b).hexdigest()
def check(x,m):
    if not x:raise ValueError(m)
def verified(path,row):
    check(path.is_file(),'missing image '+str(path))
    b=path.read_bytes();check(sha(b)==row['image_sha256'],'file SHA mismatch '+path.name)
    with Image.open(io.BytesIO(b)) as p:rgb=p.convert('RGB')
    check(rgb.size==(int(row['image_width']),int(row['image_height'])) and sha(rgb.tobytes())==row['image_rgb_sha256'],'RGB SHA/size mismatch '+path.name)
    return rgb
def verify_manifest(rows,expected):
    check(len(rows)==expected and len({r['review_code'] for r in rows})==expected,'sample roster')
    images={}
    for r in rows:
        n=r['image_name'];code=r['review_code']
        check(Path(n).name==n and n.lower().endswith('.jpg') and code.startswith('R07-') and code[4:].isdigit(),'unsafe id/path')
        w,h=map(int,[r['image_width'],r['image_height']]);x,y,rad=map(float,[r['cx'],r['cy'],r['radius']])
        check(w>0 and h>0 and 0<=x<=w and 0<=y<=h and rad>0 and all(map(math.isfinite,(x,y,rad))),'geometry')
        for k in ['image_sha256','image_rgb_sha256']:check(len(r[k])==64 and all(c in '0123456789abcdef' for c in r[k]),'SHA syntax')
        if n in images:check(all(r[k]==images[n][k] for k in ['image_width','image_height','image_sha256','image_rgb_sha256']),'image metadata duplicate mismatch')
        else:images[n]=r
    return images
def draw_case(rgb,row):
    # Native original full view; relative crop coordinates mapped analytically.
    x,y,rad=map(float,[row['cx'],row['cy'],row['radius']]);w,h=rgb.size
    color=(255,35,35)
    full=rgb.copy();ImageDraw.Draw(full).ellipse((x-rad,y-rad,x+rad,y+rad),outline=color,width=2)
    x0=max(0,math.floor(x-2*rad));y0=max(0,math.floor(y-2*rad));x1=min(w,math.ceil(x+2*rad));y1=min(h,math.ceil(y+2*rad))
    crop=rgb.crop((x0,y0,x1,y1));q=3
    crop=crop.resize((crop.width*q,crop.height*q),Image.Resampling.NEAREST)
    ImageDraw.Draw(crop).ellipse(((x-x0-rad)*q,(y-y0-rad)*q,(x-x0+rad)*q,(y-y0+rad)*q),outline=color,width=3)
    out=Image.new('RGB',(full.width+crop.width+24,max(full.height,crop.height)+42),(25,28,31))
    d=ImageDraw.Draw(out);d.text((8,8),row['review_code']+' | Overview',fill='white');d.text((full.width+18,8),'Zoom (3x nearest)',fill='white')
    out.paste(full,(8,30));out.paste(crop,(full.width+16,30));return out
def form(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=FIELDS);wr.writeheader()
        wr.writerows({'review_code':r['review_code']} for r in rows)
def run(manifest,images,out,expected=170):
    out.mkdir(parents=True,exist_ok=False)
    state={'status':'PREFLIGHT','verified_images':0,'rendered_cases':0,'new_inference_calls':0}
    def status(): (out/'RENDER_STATUS.json').write_text(json.dumps(state,indent=2,ensure_ascii=False)+'\n')
    status()
    try:
        with manifest.open(newline='') as f:rows=list(csv.DictReader(f))
        unique=verify_manifest(rows,expected)
        for n,r in sorted(unique.items()):verified(images/n,r);state['verified_images']+=1
        state['status']='IMAGE_PREFLIGHT_PASS';status()
        reviewer=out/'reviewer_only';(reviewer/'cases').mkdir(parents=True)
        for row in rows:
            rgb=verified(images/row['image_name'],row)
            draw_case(rgb,row).save(reviewer/'cases'/(row['review_code']+'.png'),format='PNG')
            state['rendered_cases']+=1
        (reviewer/'INSTRUCTIONS.md').write_text(INSTRUCTIONS,encoding='utf-8')
        for name in ['reviewer_A.csv','reviewer_B.csv']:form(reviewer/name,rows)
        zpath=out/'RRG07_Blind_Review_Reviewer_Only.zip'
        with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(reviewer.rglob('*')):
                if p.is_file():z.write(p,str(p.relative_to(reviewer)))
        with zipfile.ZipFile(zpath) as z:
            check(z.testzip() is None and set(z.namelist())=={'INSTRUCTIONS.md','reviewer_A.csv','reviewer_B.csv'}|{'cases/'+r['review_code']+'.png' for r in rows},'reviewer ZIP roster')
        digest=sha(zpath.read_bytes());(out/(zpath.name+'.sha256')).write_text(digest+'  '+zpath.name+'\n')
        state.update(status='REVIEWER_ZIP_READY_HUMAN_REVIEW_PENDING',reviewer_zip_sha256=digest);status()
    except Exception as e:
        state.update(status='BLOCKED',error=str(e));status();raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path);p.add_argument('--images',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();run(a.manifest,a.images,a.out)
