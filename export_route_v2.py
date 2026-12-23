"""Re-fit frozen selected lexical heads and export non-executable artifacts.

No tuning; parity verifies probabilities/decisions on independent examples only.
"""
import hashlib,json,pathlib
import numpy as np
from pilot import dataset,stress
from improved import unknowns
from route_v2_corpus import corpus,open_set
from route_v2_eval import model,predict,apply
from portable_route_v2 import PortableRouter
HERE=pathlib.Path(__file__).parent
def main():
    for line in (HERE/"route-v2-freeze.sha256").read_text().splitlines():
        h,p=line.split(maxsplit=1)
        assert hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h
    sel=json.loads((HERE/"route-v2-selection.json").read_text())
    assert sel["winner"]=="lexical_dual"
    threshold=sel["variants"]["lexical_dual"]["threshold"]
    tr=corpus("train");ut=open_set("train",tr);old=dataset("train");old_u=unknowns("train",old)
    train=[(r[0],stress(r[1],81313+i) if i%3==0 else r[1]) for i,r in enumerate(tr+old)]
    gate_x=[x for _,x in train]+[stress(x,9293+i) if i%3==0 else x for i,(x,_) in enumerate(ut)]+old_u
    gate_y=["known"]*len(train)+["unknown"]*(len(ut)+len(old_u))
    km=model(False);gm=model(False);km.fit([x for _,x in train],[y for y,_ in train]);gm.fit(gate_x,gate_y)
    # Freeze already selected architecture and thresholds.
    dest=HERE/"route-v2-portable";dest.mkdir(exist_ok=True)
    if (dest/"metadata.json").exists() or (dest/"weights.npz").exists():
        raise FileExistsError("Refusing to overwrite an existing model export.")
    meta={"schema":"vietroute-lexical-dual-v1","threshold":{k:threshold[k] for k in ("confidence","margin","unknown_max")},"heads":{}}
    arrays={}
    for name,clf in [("known",km),("gate",gm)]:
        lin=clf["clf"];head={"classes":list(lin.classes_),"binary":len(lin.classes_)==2,"features":{}}
        arrays[name+"_coef"]=lin.coef_
        arrays[name+"_intercept"]=lin.intercept_
        for kind,tf in clf["features"].transformer_list:
            head["features"][kind]={"vocab":{k:int(v) for k,v in tf.vocabulary_.items()},"count":len(tf.vocabulary_),"weight":float(clf["features"].transformer_weights[kind])}
            arrays[name+"_"+kind+"_idf"]=tf.idf_
        meta["heads"][name]=head
    (dest/"metadata.json").write_text(json.dumps(meta,ensure_ascii=False,separators=(",",":")))
    np.savez_compressed(dest/"weights.npz",**arrays)
    p=PortableRouter(dest)
    # Use independent validation examples and already-disclosed lockbox; parity only.
    from route_v2_lockbox import make_lockbox
    known,other,mixed=make_lockbox()
    va=corpus("validation")
    texts=[r[1] for r in va[:40]]+[r[1] for r in known[:80]]+other[:30]+mixed[:30]+[stress(r[1],i) for i,r in enumerate(known[80:120])]+["","\t\n","  câu\t\t hỏi  ","Trường hợp chữ Đ/đ "]
    sk_known=km.predict_proba(texts);sk_gate=gm.predict_proba(texts)
    sk_pred,sk_keep=apply(predict(km,gm,texts),threshold)
    err=[]
    for i,t in enumerate(texts):
        pp=p._head_scores(t,"known");pu=p._head_scores(t,"gate")
        err.append(max(abs(pp-sk_known[i]).max(),abs(pu-sk_gate[i]).max()))
        r=p.predict(t)
        assert r["suggested_label"]==sk_pred[i] and r["accepted"]==bool(sk_keep[i]),(i,r,sk_pred[i],sk_keep[i])
    max_error=float(max(err));assert max_error<1e-8,max_error
    result={"schema":meta["schema"],"parity_cases":len(texts),"decision_parity":1.0,"max_probability_abs_error":max_error,
            "metadata_bytes":(dest/"metadata.json").stat().st_size,"weights_bytes":(dest/"weights.npz").stat().st_size,
            "files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest/"metadata.json",dest/"weights.npz")}}
    (dest/"parity.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
