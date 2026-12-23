"""Reproduce selected known head, copy verified frozen V3 gates, check parity."""
import hashlib,json,pathlib
import numpy as np
from pilot import stress
from route_v4_eval import new_data,fit_known,raws,decide
from portable_route_v3 import PortableRouterV3
from portable_route_v4 import PortableRouterV4
HERE=pathlib.Path(__file__).parent

def main():
    for line in (HERE/"route-v4-freeze.sha256").read_text().splitlines():
        h,p=line.split(maxsplit=1);assert hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h
    olddir=HERE/"route-v3-portable"
    for f,h in json.loads((olddir/"parity.json").read_text())["files"].items():assert hashlib.sha256((olddir/f).read_bytes()).hexdigest()==h
    old=PortableRouterV3(olddir);know,val,vm,vo=new_data();km=fit_known(know)
    chosen=json.loads((HERE/"route-v4-selection.json").read_text())["threshold"]
    dest=HERE/"route-v4-portable";dest.mkdir(exist_ok=True)
    if (dest/"metadata.json").exists() or (dest/"weights.npz").exists():
        raise FileExistsError("Refusing to overwrite an existing model export.")
    meta={"schema":"vietroute-lexical-segment-v1","threshold":{k:chosen[k] for k in ("confidence","margin","mixed_max","ood_max","segment_max")},
          "heads":{k:old.heads[k] for k in ("mixed","ood")}}
    arrays={k:v for k,v in old.arrays.items() if k.startswith(("mixed_","ood_"))}
    lin=km["clf"];head={"classes":list(lin.classes_),"binary":False,"features":{}}
    arrays["known_coef"]=lin.coef_;arrays["known_intercept"]=lin.intercept_
    for kind,tf in km["features"].transformer_list:
        head["features"][kind]={"vocab":{k:int(v) for k,v in tf.vocabulary_.items()},"count":len(tf.vocabulary_),"weight":float(km["features"].transformer_weights[kind])}
        arrays["known_"+kind+"_idf"]=tf.idf_
    meta["heads"]["known"]=head
    (dest/"metadata.json").write_text(json.dumps(meta,ensure_ascii=False,separators=(",",":")));np.savez_compressed(dest/"weights.npz",**arrays)
    portable=PortableRouterV4(dest)
    from route_v4_lockbox import make_lockbox
    k,o,m=make_lockbox()
    texts=[r[1] for r in val[:40]]+[r[1] for r in k[:80]]+o[:40]+m[:40]+[stress(r[1],i) for i,r in enumerate(k[80:130])]+["","\t\n"," Câu\t\thỏi ","Đ/đ"]
    reference=raws(km,old,texts);pred,keep=decide(reference,chosen);errors=[]
    prob=km.predict_proba(texts)
    for i,s in enumerate(texts):
        p=portable.predict(s)
        assert p["suggested_label"]==pred[i] and p["accepted"]==bool(keep[i]),(i,p)
        pp=np.array(list(p["probabilities"].values()))
        errors.append(float(abs(pp-prob[i]).max()))
        errors.append(max(abs(p["confidence"]-reference[1][i]),abs(p["margin"]-reference[2][i]),abs(p["mixed_probability"]-reference[3][i]),abs(p["ood_probability"]-reference[4][i]),abs(p["segment_disagreement"]-reference[5][i])))
    err=max(errors);assert err<1e-8,err
    report={"schema":meta["schema"],"parity_cases":len(texts),"decision_parity":1.0,"max_probability_abs_error":float(err),"metadata_bytes":(dest/"metadata.json").stat().st_size,"weights_bytes":(dest/"weights.npz").stat().st_size,"files":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (dest/"metadata.json",dest/"weights.npz")}}
    (dest/"parity.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
