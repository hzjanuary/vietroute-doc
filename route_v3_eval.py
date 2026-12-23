"""V3 matched-function known head plus separate mixed and unrelated-OOD gates."""
import hashlib,json,pathlib,random,time,resource
import numpy as np
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from pilot import dataset,stress,TOPICS as OLD_TOPICS
from improved import unknowns
from route_v2_corpus import corpus,open_set,LABELS,TOPICS as V2_TOPICS
from route_v2_eval import model
from route_v3_corpus import contrasts,extra_ood,TOPICS as V3_TOPICS
from portable_route_v2 import PortableRouter
HERE=pathlib.Path(__file__).parent

def mix_rows(rows,n,seed):
    rng=random.Random(seed);x=[]
    while len(x)<n:
        a,b=rng.sample(rows,2)
        if a[0]!=b[0]:x.append(a[1]+"\n"+b[1])
    return list(dict.fromkeys(x))
def pa(rows,seed):
    # Clean mostly retained; deterministic augmentation adds a second stressed view
    # of one third of rows. Never augment using test/validation text for fitting.
    out=list(rows)
    out.extend([(y,stress(x,seed+i)) for i,(y,x) in enumerate(rows) if i%3==0])
    return out

def data():
    tr=corpus("train");old=dataset("train");ct=contrasts("train")
    va=corpus("validation");cv=contrasts("validation")
    ut=open_set("train",tr);uv=open_set("validation",va)
    known_raw=tr+old+ct
    known=pa([(r[0],r[1]) for r in known_raw],71051)
    # Explicitly separate mixed function documents from unrelated unknown.
    mx=[x for x,t in ut if t=="mixed"]+mix_rows(known_raw,2000,71061)
    od=[x for x,t in ut if t=="other"]+extra_ood("train")
    mrows=pa([("mixed",s) for s in dict.fromkeys(mx)],71071)
    orows=pa([("ood",s) for s in dict.fromkeys(od)],71081)
    # Validation: original separate source, plus unseen matched formats.
    val=va+cv
    vm=[x for x,t in uv if t=="mixed"]+mix_rows(val,300,71091)
    vo=[x for x,t in uv if t=="other"]+extra_ood("validation")
    assert not ({x for _,x in known}|{x for _,x in mrows}|{x for _,x in orows}) & ({r[1] for r in val}|set(vm)|set(vo))
    return known,mrows,orows,val,list(dict.fromkeys(vm)),list(dict.fromkeys(vo))

def fit(known,mrows,orows):
    km=model(False);mm=model(False);om=model(False)
    kx=[x for _,x in known];ky=[y for y,_ in known]
    km.fit(kx,ky)
    mm.fit(kx+[x for _,x in mrows],["known"]*len(kx)+["mixed"]*len(mrows))
    om.fit(kx+[x for _,x in orows],["known"]*len(kx)+["ood"]*len(orows))
    return km,mm,om

def raw(models,texts):
    km,mm,om=models
    p=km.predict_proba(texts);order=np.argsort(p,axis=1);pred=km.classes_[order[:,-1]]
    conf=p.max(axis=1);margin=conf-np.take_along_axis(p,order[:,-2:-1],axis=1).ravel()
    mix=mm.predict_proba(texts)[:,list(mm.classes_).index("mixed")]
    ood=om.predict_proba(texts)[:,list(om.classes_).index("ood")]
    return pred,conf,margin,mix,ood
def decide(r,cut):
    pred,conf,margin,mix,ood=r
    return pred,(conf>=cut["confidence"])&(margin>=cut["margin"])&(mix<=cut["mixed_max"])&(ood<=cut["ood_max"])
def evaluate_known(r,y,cut):
    pred,keep=decide(r,cut); y=np.asarray(y)
    return {"macro_f1":float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0)),
            "coverage":float(keep.mean()),"accepted_accuracy":float((pred[keep]==y[keep]).mean()) if keep.any() else None,
            "accepted_correct_rate":float((keep&(pred==y)).mean()),
            "class_report":classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y,pred,labels=LABELS).tolist()}
def select(models,va,mix,ood):
    y=np.array([r[0] for r in va]);xs=[r[1] for r in va]
    vc=raw(models,xs);vs=raw(models,[stress(s,71099+i) for i,s in enumerate(xs)])
    mc=raw(models,mix);ms=raw(models,[stress(s,71101+i) for i,s in enumerate(mix)])
    oc=raw(models,ood);os=raw(models,[stress(s,71111+i) for i,s in enumerate(ood)])
    opts=[]
    def known(r,c):
        p,k=decide(r,c)
        return float(k.mean()),float((p[k]==y[k]).mean()) if k.any() else 0.,float((k&(p==y)).mean())
    for c in np.linspace(.25,.80,12):
        for g in np.linspace(0,.40,9):
            for m in np.linspace(.25,.95,8):
                for o in np.linspace(.25,.95,8):
                    cut={"confidence":float(c),"margin":float(g),"mixed_max":float(m),"ood_max":float(o)}
                    cc,ca,cr=known(vc,cut);sc,sa,sr=known(vs,cut)
                    mr=float(min((~decide(mc,cut)[1]).mean(),(~decide(ms,cut)[1]).mean()))
                    orej=float(min((~decide(oc,cut)[1]).mean(),(~decide(os,cut)[1]).mean()))
                    utility=.5*(cr+sr)+.3*mr+.3*orej-.5*((cc-cr)+(sc-sr))
                    opts.append(dict(cut,coverage_clean=cc,accepted_acc_clean=ca,accepted_correct_clean=cr,coverage_stress=sc,
                                     accepted_acc_stress=sa,accepted_correct_stress=sr,minimum_mixed_rejection=mr,minimum_ood_rejection=orej,utility=utility))
    strict=[r for r in opts if min(r["coverage_clean"],r["coverage_stress"])>=.80 and min(r["accepted_acc_clean"],r["accepted_acc_stress"])>=.92 and r["minimum_mixed_rejection"]>=.75 and r["minimum_ood_rejection"]>=.60]
    relaxed=[r for r in opts if min(r["coverage_clean"],r["coverage_stress"])>=.80 and min(r["accepted_acc_clean"],r["accepted_acc_stress"])>=.90]
    fallback=[r for r in opts if min(r["coverage_clean"],r["coverage_stress"])>=.80]
    return max(strict or relaxed or fallback or opts,key=lambda r:r["utility"]),bool(strict)

def v2_rows(router,texts):
    r=[router.predict(s) for s in texts]
    return np.array([x["suggested_label"] for x in r]),np.array([x["accepted"] for x in r])
def old_known(router,xs,y):
    pred,k=v2_rows(router,xs);y=np.array(y)
    return {"macro_f1":float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0)),
            "coverage":float(k.mean()),"accepted_accuracy":float((pred[k]==y[k]).mean()) if k.any() else None,
            "accepted_correct_rate":float((k&(pred==y)).mean()),
            "class_report":classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y,pred,labels=LABELS).tolist()}
def main():
    for line in (HERE/"route-v3-freeze.sha256").read_text().splitlines():
        h,p=line.split(maxsplit=1);assert hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h,p
    t=time.perf_counter()
    know,mrows,orows,va,vm,vo=data();models=fit(know,mrows,orows)
    chosen,strict=select(models,va,vm,vo)
    selection={"threshold":chosen,"strict_validation_targets_met":strict,
               "counts":{"train_known_augmented":len(know),"train_mixed_augmented":len(mrows),"train_ood_augmented":len(orows),"validation_known":len(va),"validation_mixed":len(vm),"validation_ood":len(vo)}}
    (HERE/"route-v3-selection.json").write_text(json.dumps(selection,indent=2))
    # Fresh locked corpus imported only after calibration has finished.
    from route_v3_lockbox import make_lockbox,TOPICS as LOCK_TOPICS
    known,ood,mixed=make_lockbox()
    assert not set(LOCK_TOPICS)&(set().union(*OLD_TOPICS.values(),*V2_TOPICS.values(),*V3_TOPICS.values()))
    assert not (set(x for _,x in know+mrows+orows)|{r[1] for r in va}|set(vm)|set(vo))&(set(r[1] for r in known)|set(ood)|set(mixed))
    ys=[r[0] for r in known];xs=[r[1] for r in known];stressed=[stress(s,71121+i) for i,s in enumerate(xs)]
    old=PortableRouter(HERE/"route-v2-portable")
    result={"selection":selection,"lockbox":{"known_n":len(xs),"mixed_n":len(mixed),"ood_n":len(ood),"topics":LOCK_TOPICS},"metrics":{}}
    for name in ("V2","V3"):
        if name=="V2":
            r={"clean":old_known(old,xs,ys),"stress":old_known(old,stressed,ys)}
            decide_text=lambda a:v2_rows(old,a)
        else:
            r={"clean":evaluate_known(raw(models,xs),ys,chosen),"stress":evaluate_known(raw(models,stressed),ys,chosen)}
            decide_text=lambda a:decide(raw(models,a),chosen)
        for key,rows in (("mixed",mixed),("ood",ood)):
            r[key+"_reject"]=float((~decide_text(rows)[1]).mean())
            r[key+"_stress_reject"]=float((~decide_text([stress(s,71131+i) for i,s in enumerate(rows)])[1]).mean())
        times=[]
        for s in xs[:70]:
            start=time.perf_counter();decide_text([s]);times.append((time.perf_counter()-start)*1000)
        r["warm_ms"]={"p50":float(np.percentile(times,50)),"p95":float(np.percentile(times,95))}
        result["metrics"][name]=r
    result.update(elapsed_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (HERE/"route-v3-results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(selection,indent=2))
    for name,r in result["metrics"].items():
        print(name,{k:v for k,v in r.items() if k not in ("clean","stress")})
        for k in ("clean","stress"):print(k,{a:r[k][a] for a in ("macro_f1","coverage","accepted_accuracy","accepted_correct_rate")})
if __name__=="__main__":main()
