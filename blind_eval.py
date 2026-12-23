"""Frozen evaluation. No threshold search and no model selection on new holdout."""
import hashlib,json,pathlib,time,resource
import numpy as np
from sklearn.metrics import f1_score,classification_report,confusion_matrix
from pilot import dataset,stress,LABELS,TOPICS
from improved import classifier,unknowns,probs
from blind_corpus import make_blind,TOPICS as BLIND_TOPICS
HERE=pathlib.Path(__file__).parent
def main():
    # Refuse evaluation on silently altered corpus or model-selection scripts/results.
    for line in (HERE/"blind-freeze.sha256").read_text().splitlines():
        digest, filename=line.split(maxsplit=1)
        assert hashlib.sha256((HERE/filename).read_bytes()).hexdigest()==digest, filename
    train=dataset("train")
    valid=dataset("validation")
    prior=dataset("test")
    uqtr=unknowns("train",train)
    uqva=unknowns("validation",valid)
    known,unknown,mixed=make_blind()
    prior_text={r[1] for r in train+valid+prior}|set(uqtr)|set(uqva)
    assert not (set(x for _,x,_ in known)|set(unknown)|set(mixed)) & prior_text
    assert not set(BLIND_TOPICS)&set().union(*TOPICS.values())
    assert len(set(x for _,x,_ in known))==len(known)
    old_base=json.loads((HERE/"results.json").read_text())
    old_imp=json.loads((HERE/"improved-results.json").read_text())
    assert old_imp["winner"]=="all_features"
    # Same model code + exact training configuration used before creating holdout.
    baseline=classifier(False,False)
    baseline.fit([r[1] for r in train],[r[0] for r in train])
    improved=classifier(True,True)
    improved.fit([r[1] for r in train]+uqtr,[r[0] for r in train]+["unknown"]*len(uqtr))
    thresholds={"baseline":(old_base["threshold_validation_only"],0.0),
                "improved":(old_imp["variants_validation_only"]["all_features"]["selection"]["confidence"],
                            old_imp["variants_validation_only"]["all_features"]["selection"]["margin"])}
    def scores(model,xs,cut):
        p,m,pred,reject=probs(model,xs)
        return pred,(p>=cut[0])&(m>=cut[1])&~reject
    y=np.array([r[0] for r in known])
    clean=[r[1] for r in known]
    dirty=[stress(s,55551+i) for i,s in enumerate(clean)]
    outputs={}
    for name,model in (("baseline",baseline),("improved",improved)):
        cut=thresholds[name]; result={"threshold_confidence":cut[0],"threshold_margin":cut[1]}
        for key,xs in (("clean",clean),("stressed",dirty)):
            pred,keep=scores(model,xs,cut)
            result[key]={"macro_f1_forced_known":float(f1_score(y,pred,average="macro")),
                         "coverage":float(keep.mean()), "accepted_accuracy":float((y[keep]==pred[keep]).mean()) if any(keep) else None,
                         "accepted_correct_rate":float((keep&(y==pred)).mean()),
                         "report":classification_report(y,pred,output_dict=True,zero_division=0),
                         "confusion_matrix":confusion_matrix(y,pred,labels=list(LABELS)).tolist()}
        for key,xs in (("unknown",unknown),("mixed",mixed)):
            _,keep=scores(model,xs,cut)
            result[key+"_rejection"] = float((~keep).mean())
            _,keep=scores(model,[stress(s,9991+i) for i,s in enumerate(xs)],cut)
            result[key+"_stress_rejection"] = float((~keep).mean())
        times=[]
        for txt in clean[:100]:
            t=time.perf_counter();model.predict_proba([txt]);times.append((time.perf_counter()-t)*1000)
        result["warm_ms"]={"p50":float(np.percentile(times,50)),"p95":float(np.percentile(times,95))}
        outputs[name]=result
    result={"design":"New synthetic blind holdout authored before evaluation; both previously selected models frozen. No new tuning.", "known_n":len(known),"unknown_n":len(unknown),"mixed_n":len(mixed),"template_families_known":24,"topics":BLIND_TOPICS,"class_order":LABELS,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"results":outputs}
    (HERE/"blind-results.json").write_text(json.dumps(result,indent=2))
    for name,r in outputs.items():
        print(name,{k:v for k,v in r.items() if k not in ("clean","stressed")})
        for k in ("clean","stressed"):
            print(k,{key: r[k][key] for key in ["macro_f1_forced_known","coverage","accepted_accuracy","accepted_correct_rate"]})
if __name__=="__main__":main()
