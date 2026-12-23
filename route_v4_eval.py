"""V4: matched answer-key/exam intent and line-segment consistency; no GPU."""
import hashlib,json,pathlib,random,time,resource
import numpy as np
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from pilot import stress,TOPICS as OLD_TOPICS
from route_v2_corpus import LABELS,TOPICS as V2_TOPICS
from route_v2_eval import model
from route_v3_eval import data as v3_data
from route_v3_corpus import TOPICS as V3_TOPICS
from portable_route_v3 import PortableRouterV3
from route_v4_corpus import contrasts,TOPICS as V4_TOPICS
HERE=pathlib.Path(__file__).parent

def new_data():
    know,_,_,va,vm,vo=v3_data()
    ct=contrasts("train");cv=contrasts("validation")
    extra=[(r[0],r[1]) for r in ct]
    know=know+extra+[(y,stress(x,16811+i)) for i,(y,x) in enumerate(extra) if i%3==0]
    validation=va+cv
    # independently generated mixed-function validation, include interleaved lines.
    rng=random.Random(22163);new=[]
    while len(new)<300:
        a,b=rng.sample(validation,2)
        if a[0]==b[0]:continue
        if len(new)%4==0:
            aa=a[1].splitlines();bb=b[1].splitlines()
            lines=[]
            for i in range(max(len(aa),len(bb))):
                if i<len(aa):lines.append(aa[i])
                if i<len(bb):lines.append(bb[i])
            new.append("\n".join(lines))
        else:new.append(a[1]+"\n"+b[1])
    vm=list(dict.fromkeys(vm+new))
    assert not set(x for _,x in know)&({r[1] for r in validation}|set(vm)|set(vo))
    return know,validation,vm,vo

def fit_known(know):
    k=model(False);k.fit([x for _,x in know],[y for y,_ in know]);return k

def split_pairs(text):
    lines=[s for s in text.splitlines() if s.strip()]
    if len(lines)<2:return []
    # Consider ordinary line boundaries and even/odd line grouping for interleaved pages.
    candidates=[]
    for i in range(1,len(lines)):
        a="\n".join(lines[:i]);b="\n".join(lines[i:])
        if min(len(a),len(b))>=45:candidates.append((a,b))
    a="\n".join(lines[::2]);b="\n".join(lines[1::2])
    if min(len(a),len(b))>=45:candidates.append((a,b))
    # Limit inference costs deterministically; retain first/middle/last boundaries.
    if len(candidates)>7:
        inds=np.linspace(0,len(candidates)-1,7).round().astype(int)
        candidates=[candidates[i] for i in sorted(set(inds))]
    return candidates

def segment_scores(km,xs):
    all_segments=[];owners=[]
    for j,s in enumerate(xs):
        for a,b in split_pairs(s):
            owners.append(j);all_segments.extend([a,b])
    scores=np.zeros(len(xs))
    if not all_segments:return scores
    # Batch to bound memory and avoid thousands of repeated transforms.
    for offset in range(0,len(all_segments),1024):
        batch=all_segments[offset:offset+1024]
        p=km.predict_proba(batch)
        for i in range(0,len(batch),2):
            pa,pb=p[i:i+2];ia=int(pa.argmax());ib=int(pb.argmax())
            if ia!=ib:
                # Confidence of the weaker contradictory segment; same-class pages score zero.
                score=float(min(pa[ia],pb[ib]))
                j=owners[(offset+i)//2];scores[j]=max(scores[j],score)
    return scores

def raws(km,old,xs):
    p=km.predict_proba(xs);order=np.argsort(p,axis=1)
    pred=km.classes_[order[:,-1]];conf=p.max(axis=1)
    margin=conf-np.take_along_axis(p,order[:,-2:-1],axis=1).ravel()
    prev=[old.predict(s) for s in xs]
    mix=np.array([r["mixed_probability"] for r in prev]);ood=np.array([r["ood_probability"] for r in prev])
    seg=segment_scores(km,xs)
    return pred,conf,margin,mix,ood,seg

def decide(raw,cut):
    pred,conf,margin,mix,ood,seg=raw
    keep=(conf>=cut["confidence"])&(margin>=cut["margin"])&(mix<=cut["mixed_max"])&(ood<=cut["ood_max"])&(seg<=cut["segment_max"])
    return pred,keep

def select(km,old,val,vm,vo):
    y=np.array([r[0] for r in val]);xs=[r[1] for r in val]
    vc=raws(km,old,xs);vs=raws(km,old,[stress(s,18171+i) for i,s in enumerate(xs)])
    mc=raws(km,old,vm);ms=raws(km,old,[stress(s,18181+i) for i,s in enumerate(vm)])
    oc=raws(km,old,vo);os=raws(km,old,[stress(s,18191+i) for i,s in enumerate(vo)])
    def known(r,c):
        p,k=decide(r,c);return float(k.mean()),float((p[k]==y[k]).mean()) if k.any() else 0.,float((k&(p==y)).mean())
    candidates=[]
    for conf in (.35,.45,.55,.65):
        for gap in (0.,.10,.20):
            for mixed_max in (.55,.65,.75,.85,.95):
                for ood_max in (.20,.25,.35):
                    for seg in (.45,.55,.65,.75,.85,1.0):
                        cut={"confidence":conf,"margin":gap,"mixed_max":mixed_max,"ood_max":ood_max,"segment_max":seg}
                        cc,ca,cr=known(vc,cut);sc,sa,sr=known(vs,cut)
                        mr=float(min((~decide(mc,cut)[1]).mean(),(~decide(ms,cut)[1]).mean()))
                        orej=float(min((~decide(oc,cut)[1]).mean(),(~decide(os,cut)[1]).mean()))
                        utility=.5*(cr+sr)+.45*mr+.3*orej-.6*((cc-cr)+(sc-sr))
                        candidates.append(dict(cut,cov_clean=cc,acc_clean=ca,correct_clean=cr,cov_stress=sc,acc_stress=sa,correct_stress=sr,min_mixed_reject=mr,min_ood_reject=orej,utility=utility))
    strict=[r for r in candidates if min(r["cov_clean"],r["cov_stress"])>=.85 and min(r["acc_clean"],r["acc_stress"])>=.92 and r["min_mixed_reject"]>=.80 and r["min_ood_reject"]>=.85]
    fallback=[r for r in candidates if min(r["cov_clean"],r["cov_stress"])>=.80 and min(r["acc_clean"],r["acc_stress"])>=.90 and r["min_ood_reject"]>=.80]
    return max(strict or fallback or candidates,key=lambda r:r["utility"]),bool(strict)

def known_metrics(pred,keep,y):
    y=np.array(y)
    return {"macro_f1":float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0)),
            "coverage":float(keep.mean()),"accepted_accuracy":float((pred[keep]==y[keep]).mean()) if keep.any() else None,
            "accepted_correct_rate":float((keep&(pred==y)).mean()),
            "class_report":classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y,pred,labels=LABELS).tolist()}
def main():
    for line in (HERE/"route-v4-freeze.sha256").read_text().splitlines():
        h,p=line.split(maxsplit=1);assert hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h,p
    start=time.perf_counter()
    # Verify V3 data artifact hashes; retain gates without training or retuning their weights.
    art=HERE/"route-v3-portable";parity=json.loads((art/"parity.json").read_text())
    for f,h in parity["files"].items():assert hashlib.sha256((art/f).read_bytes()).hexdigest()==h
    old=PortableRouterV3(art)
    know,val,vm,vo=new_data();km=fit_known(know)
    chosen,strict=select(km,old,val,vm,vo)
    sel={"threshold":chosen,"strict_validation_targets_met":strict,
         "counts":{"train_known_augmented":len(know),"validation_known":len(val),"validation_mixed":len(vm),"validation_ood":len(vo)}}
    (HERE/"route-v4-selection.json").write_text(json.dumps(sel,indent=2))
    # New lockbox is imported only after selection. Existing prior lockboxes are never used here.
    from route_v4_lockbox import make_lockbox,TOPICS as LOCK_TOPICS
    known,ood,mixed=make_lockbox()
    assert not set(LOCK_TOPICS)&set().union(*OLD_TOPICS.values(),*V2_TOPICS.values(),*V3_TOPICS.values(),*V4_TOPICS.values())
    assert not (set(x for _,x in know)|{r[1] for r in val}|set(vm)|set(vo)) & ({r[1] for r in known}|set(mixed)|set(ood))
    xs=[r[1] for r in known];ys=[r[0] for r in known]
    dirty=[stress(s,18201+i) for i,s in enumerate(xs)]
    def old_decide(x):
        r=[old.predict(s) for s in x]
        return np.array([a["suggested_label"] for a in r]),np.array([a["accepted"] for a in r])
    def new_decide(x):return decide(raws(km,old,x),chosen)
    result={"selection":sel,"lockbox":{"known_n":len(known),"mixed_n":len(mixed),"ood_n":len(ood),"topics":LOCK_TOPICS},"metrics":{}}
    for name,f in (("V3",old_decide),("V4",new_decide)):
        pred,k=f(xs);r={"clean":known_metrics(pred,k,ys)}
        pred,k=f(dirty);r["stress"]=known_metrics(pred,k,ys)
        for key,rows in (("mixed",mixed),("ood",ood)):
            r[key+"_reject"]=float((~f(rows)[1]).mean())
            r[key+"_stress_reject"]=float((~f([stress(s,18211+i) for i,s in enumerate(rows)])[1]).mean())
        times=[]
        for s in xs[:60]:
            t=time.perf_counter();f([s]);times.append((time.perf_counter()-t)*1000)
        r["warm_ms"]={"p50":float(np.percentile(times,50)),"p95":float(np.percentile(times,95))}
        result["metrics"][name]=r
    result.update(elapsed_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (HERE/"route-v4-results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(sel,indent=2))
    for name,r in result["metrics"].items():
        print(name,{k:v for k,v in r.items() if k not in ("clean","stress")})
        for k in ("clean","stress"):print(k,{a:r[k][a] for a in ("macro_f1","coverage","accepted_accuracy","accepted_correct_rate")})
if __name__=="__main__":main()
