"""Structural review intake only; never writes a lock or adjudicates reviewer evidence."""
import argparse, collections, shutil
from pathlib import Path
from review import REF, FORMS, HEX, require, rows, keyed, write, dump, sha, confined, ZERO
ALLOWED={
 "DATASET_REVIEW.csv":{"ACCEPT_SUPPLEMENTARY_WITH_DOCUMENTED_LIMITATIONS"},
 "FRAME_REVIEW.csv":{"COVERAGE_ADJUDICATED","UNRESOLVED_ONLY"},
 "PAIR_REVIEW.csv":{"DISTINCT_EVIDENCED","MERGE_EVIDENCED"},
 "COMPONENT_REVIEW.csv":{"REVIEWED_CONSERVATIVE_COMPONENT"},
}
def assess(filled,evidence,out):
    require(not out.exists(),"output exists")
    records=[];tables={}
    for f,k in FORMS.items():
        original=keyed(rows(REF/f),k);current=keyed(rows(filled/f),k)
        require(set(original)==set(current),"form row membership drift: "+f)
        require(list(next(iter(original.values())))==list(next(iter(current.values()))),"form columns drift: "+f)
        tables[f]=current
        for id,r in current.items():
            template=original[id]
            immutable=set(r)-{"reviewer1","reviewer2","evidence_path","evidence_sha256","decision","notes","analysis_group"}
            require(all(r[c]==template[c] for c in immutable),"immutable form values changed "+id)
            reasons=[];decision=r["decision"]
            if decision=="PENDING":reasons.append("PENDING_HUMAN_REVIEW")
            elif decision not in ALLOWED[f]:reasons.append("NONADMISSIBLE_OR_UNKNOWN_DECISION")
            if f=="PAIR_REVIEW.csv" and r["scope"]=="KNOWN_HISTORY" and decision!="DISTINCT_EVIDENCED" and decision!="PENDING":reasons.append("HISTORY_NOT_DISTINCT_EVIDENCED")
            if decision!="PENDING":
                if not r["reviewer1"].strip() or not r["reviewer2"].strip() or r["reviewer1"].strip()==r["reviewer2"].strip():reasons.append("TWO_DIFFERENT_REAL_REVIEWERS_REQUIRED")
                if not r["notes"].strip():reasons.append("REVIEW_NOTES_REQUIRED")
                try:
                    p=confined(evidence,r["evidence_path"]);require(p.is_file() and HEX.fullmatch(r["evidence_sha256"]) and sha(p)==r["evidence_sha256"],"evidence SHA")
                except (ValueError,OSError):reasons.append("EVIDENCE_FILE_OR_SHA_INVALID")
            records.append(dict(form=f,row_id=id,decision=decision,status="PENDING_OR_BLOCKED" if reasons else "STRUCTURE_ONLY_REQUIRES_RESEARCHER_ADJUDICATION",reasons=";".join(reasons)))
    gs=tables["COMPONENT_REVIEW.csv"];mapg={k:r["analysis_group"] for k,r in gs.items()}
    require(all(g in mapg and mapg[g]==g for g in mapg.values()),"component mapping must use existing canonical representatives, cannot split or chain")
    q=keyed(rows(REF/"PAIR_REVIEW_QUEUE.csv"),"pair_id")
    for k,r in tables["PAIR_REVIEW.csv"].items():
        if r["decision"]=="MERGE_EVIDENCED":
            z=q[k];require(z["scope"]=="CROSS_CANDIDATE_COMPONENT" and mapg[z["group_a"]]==mapg[z["group_b"]],"merge not represented")
    out.mkdir(parents=True)
    write(out/"REVIEW_INTAKE.csv",records)
    dump(out/"STATUS.json",dict(status="REVIEW_INTAKE_STRUCTURE_ONLY_NO_LOCK",counts=dict(collections.Counter(r["status"] for r in records)),form_rows=len(records),verified_independent_groups=0,**ZERO))
def main():
    p=argparse.ArgumentParser();p.add_argument("--filled",required=True,type=Path);p.add_argument("--evidence-root",required=True,type=Path);p.add_argument("--out",required=True,type=Path);a=p.parse_args();assess(a.filled,a.evidence_root,a.out)
if __name__=="__main__":
    try:main()
    except Exception as e:raise SystemExit("BLOCKED: "+str(e))
