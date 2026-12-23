"""Export frozen three-head V3 with safe numeric arrays and exact parity check."""
import hashlib,json,pathlib
import numpy as np
from pilot import stress
from route_v3_eval import data,fit,raw,decide
from portable_route_v3 import PortableRouterV3
HERE=pathlib.Path(__file__).parent
def main():
    for line in (HERE/"route-v3-freeze.sha256").read_text().splitlines():
        h,p=line.split(maxsplit=1);assert hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h
    known,mixed,ood,va,vm,vo=data();models=fit(known,mixed,ood)
    chosen=json.loads((HERE/"route-v3-selection.json").read_text())["threshold"]
    dest=HERE/"route-v3-portable";dest.mkdir(exist_ok=True)
    if (dest/"metadata.json").exists() or (dest/"weights.npz").exists():
        raise FileExistsError("Refusing to overwrite an existing model export.")
    meta={"schema":"vietroute-lexical-triple-v1","threshold":{k:chosen[k] for k in ("confidence","margin","mixed_max","ood_max")},"heads":{}}
    arrays={}
    for name,clf in zip(("known","mixed","ood"),models):
        lin=clf["clf"];head={"classes":list(lin.classes_),"binary":len(lin.classes_)==2,"features":{}}
        arrays[name+"_coef"]=lin.coef_;arrays[name+"_intercept"]=lin.intercept_
        for kind,tf in clf["features"].transformer_list:
            head["features"][kind]={"vocab":{k:int(v) for k,v in tf.vocabulary_.items()},"count":len(tf.vocabulary_),"weight":float(clf["features"].transformer_weights[kind])}
            arrays[name+"_"+kind+"_idf"]=tf.idf_
        meta["heads"][name]=head
    (dest/"metadata.json").write_text(json.dumps(meta,ensure_ascii=False,separators=(",",":")))
    np.savez_compressed(dest/"weights.npz",**arrays)
    p=PortableRouterV3(dest)
    import route_v3_lockbox
    locked,other,mx=route_v3_lockbox.make_lockbox()
    texts=[r[1] for r in va[:40]]+[r[1] for r in locked[:100]]+other[:40]+mx[:40]+[stress(r[1],i) for i,r in enumerate(locked[100:150])]+["","\t\n","  Câu\t\t hỏi  ","Ký hiệu Đ/đ."]
    kpr,mpr,opr=[model.predict_proba(texts) for model in models]
    pred,keep=decide(raw(models,texts),chosen)
    errors=[]
    for i,s in enumerate(texts):
        for name,ref in (("known",kpr),("mixed",mpr),("ood",opr)):
            errors.append(float(abs(p._head_scores(s,name)-ref[i]).max()))
        r=p.predict(s)
        assert r["suggested_label"]==pred[i] and r["accepted"]==bool(keep[i]),(i,r)
    err=max(errors);assert err<1e-8,err
    report={"schema":meta["schema"],"parity_cases":len(texts),"decision_parity":1.0,"max_probability_abs_error":err,
            "metadata_bytes":(dest/"metadata.json").stat().st_size,"weights_bytes":(dest/"weights.npz").stat().st_size,
            "files":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (dest/"metadata.json",dest/"weights.npz")}}
    (dest/"parity.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
