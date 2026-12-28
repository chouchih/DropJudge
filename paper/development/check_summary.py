"""Verify development results from released fold summaries. Does not fit models."""
import csv
import math
from pathlib import Path

DATA=Path(__file__).resolve().parent/"summary"
def rows(name):
    with (DATA/(name+".tsv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def verify():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    folds=rows("fold_metrics")
    totals={r["method"]:r for r in rows("summary_metrics")}
    assert len(folds)==30 and len(totals)==6
    endpoints=("positive_withdrawn","negative_lost","unresolved_withdrawn","extra_confirm")
    for model,row in totals.items():
        part=[r for r in folds if r["method"]==model]
        assert sorted(r["fold"] for r in part)==list("12345")
        for k in endpoints:
            assert sum(int(r["holdout_"+k]) for r in part)==int(row[k])
        assert int(row["positive_withdrawn"])+int(row["remaining_positive_pass"])==277
    by_fold={(r["method"],r["fold"]):r for r in folds}
    for omit in rows("leave_fold_descriptive"):
        for model in ("M1","M3"):
            r=by_fold[model,omit["excluded_fold"]]
            for field,key in zip(endpoints[:2],("positive","negative")):
                assert int(totals[model][field])-int(r["holdout_"+field])==int(omit[model+"_"+key])
    parts=[r for r in rows("within_image_pair_metrics") if r["subset"]=="all" and r["fold"]!="all"]
    assert len(parts)==5 and sum(int(r["images"]) for r in parts)==108
    assert sum(int(r["pairs"]) for r in parts)==3221
    ranking={r["method"]:r for r in rows("ranking_metrics")}
    for model in ("M1","M3"):
        macro=sum(int(r["images"])*float(r[model+"_macro"]) for r in parts)/108
        assert math.isclose(macro,float(ranking[model]["within_image_macro"]),abs_tol=1e-10)
        print("HazyDet",model,"positive withdrawals",totals[model]["positive_withdrawn"],
              "negative clearances lost",totals[model]["negative_lost"],"within-image concordance %.2f%%"%(macro*100))
    print("Verified 6 development summaries, 5 folds and 3,221 within-image pairs from 108 images.")

if __name__=="__main__":
    verify()
