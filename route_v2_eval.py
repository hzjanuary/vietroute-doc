"""CPU experiment, with validation-only selection and frozen new lockbox evaluation."""
import hashlib,json,pathlib,re,time,resource,random
import numpy as np
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import FunctionTransformer,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from pilot import dataset, stress, TOPICS as OLD_TOPICS
from improved import classifier,layout_features,unknowns
from route_v2_corpus import corpus,open_set,LABELS,TOPICS
HERE=pathlib.Path(__file__).parent

# Generic intent cues defined from class-function definitions; not source labels or topics.
PATTERNS={
 "request":r"\b(hãy|yêu cầu|nêu|trình bày|xác định|tính|chọn|khoanh|so sánh|đề xuất|chứng minh|trả lời|viết)\b",
 "student":r"\b(thí sinh|học viên|em|bài làm|nộp)\b",
 "evaluation":r"\b(chấp nhận|được tính|trừ|đạt|điểm|đối chiếu|chấm|kết quả chuẩn|đáp số|lời giải)\b",
 "pedagogy":r"\b(khái niệm|nguyên tắc|bài học|người học|kiến thức|giảng viên|giảng giải|học liệu|lý thuyết|minh họa|tiết học|thực hành)\b",
 "narrative":r"\b(hôm|tôi|chúng tôi|họ|mọi người|người dân|cuộc gặp|bản tin|phóng viên|câu chuyện|kể|chia sẻ|trao đổi)\b",
 "form":r"\b(họ tên|họ và tên|ngày ký|ký tên|chữ ký|ghi rõ|điện thoại|địa chỉ|người nộp|người khai|xác nhận)\b",
 "table":r"\b(số liệu|tỷ lệ|đơn vị|mức|tổng|giá trị|chỉ số|thống kê)\b",
}
def structure(texts):
    shaped=layout_features(texts)
    for s,row in zip(texts,shaped):
        lower=s.casefold(); n=max(len(s.split()),1);lines=s.splitlines()
        for key,pat in PATTERNS.items():
            count=len(re.findall(pat,lower))
            row["cue_"+key]=count/n*20
            row["cue_present_"+key]=float(count>0)
        # General line-level heterogeneity helps recognize mixtures, without
        # relying on a separator or a source-family ID.
        if len(lines)>1:
            line_vec=[]
            for line in lines:
                line_vec.append([bool(re.search(p,line.casefold())) for p in PATTERNS.values()])
            row["intent_line_std"]=float(np.asarray(line_vec,dtype=float).std(axis=0).mean())
    return shaped

def model(structural=False):
    feat=[
        ("char",TfidfVectorizer(analyzer="char",ngram_range=(2,5),min_df=2,sublinear_tf=True,max_features=50000)),
        ("word",TfidfVectorizer(analyzer="word",ngram_range=(1,3),min_df=2,sublinear_tf=True,max_features=30000))]
    weights={"char":1.0,"word":.8}
    if structural:
        feat.append(("shape",Pipeline([("extract",FunctionTransformer(structure,validate=False)),("vector",DictVectorizer()),("scale",StandardScaler(with_mean=False))])))
        weights["shape"]=.40
    return Pipeline([("features",FeatureUnion(feat,transformer_weights=weights)),("clf",LogisticRegression(C=2.0,random_state=42,max_iter=1200,class_weight="balanced"))])

def predict(known_model,gate_model,texts):
    p=known_model.predict_proba(texts); idx=np.argsort(p,axis=1); pred=known_model.classes_[idx[:,-1]]
    conf=p.max(axis=1);margin=conf-np.take_along_axis(p,idx[:,-2:-1],axis=1).ravel()
    if gate_model is None:unk=np.zeros(len(texts))
    else:unk=gate_model.predict_proba(texts)[:,list(gate_model.classes_).index("unknown")]
    return pred,conf,margin,unk

def apply(raw,cut):
    pred,conf,margin,unk=raw
    return pred,(conf>=cut["confidence"])&(margin>=cut["margin"])&(unk<=cut["unknown_max"])

def select(known_model,gate_model,va,ood):
    vy=np.array([r[0] for r in va]); vx=[stress(r[1],92833+i) for i,r in enumerate(va)]
    v=predict(known_model,gate_model,vx)
    mix=predict(known_model,gate_model,[x for x,t in ood if t=="mixed"])
    other=predict(known_model,gate_model,[x for x,t in ood if t=="other"])
    candidates=[]
    for c in np.linspace(.30,.90,13):
        for m in np.linspace(0,.50,11):
            for u in np.linspace(.25,.95,15):
                cut={"confidence":float(c),"margin":float(m),"unknown_max":float(u)}
                pred,keep=apply(v,cut);cov=keep.mean()
                acc=(pred[keep]==vy[keep]).mean() if keep.any() else 0
                mr=(~apply(mix,cut)[1]).mean();orr=(~apply(other,cut)[1]).mean()
                score=float(cov*acc-(1-acc)*cov+.40*mr+.35*orr)
                candidates.append(dict(cut,coverage=float(cov),accepted_accuracy=float(acc),mixed_rejection=float(mr),other_rejection=float(orr),utility=score))
    # Require good known coverage; gate optimization cannot win by rejecting all knowns.
    strict=[x for x in candidates if x["coverage"]>=.80 and x["mixed_rejection"]>=.60 and x["other_rejection"]>=.60]
    relaxed=[x for x in candidates if x["coverage"]>=.80]
    chosen=max(strict or relaxed or candidates,key=lambda x:x["utility"])
    return chosen,bool(strict)

def known_metrics(raw,labels,cut):
    pred,k=apply(raw,cut);y=np.array(labels)
    return {"macro_f1":float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0)),
            "coverage":float(k.mean()),"accepted_accuracy":float((pred[k]==y[k]).mean()) if k.any() else None,
            "accepted_correct_rate":float((k&(pred==y)).mean()),
            "class_report":classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y,pred,labels=LABELS).tolist()}
def main():
    for line in (HERE/"route-v2-freeze.sha256").read_text().splitlines():
        h,p=line.split(maxsplit=1); assert hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h,p
    tr=corpus("train");va=corpus("validation");ut=open_set("train",tr);uv=open_set("validation",va)
    # Use only earlier training rows to enhance diversity; no disclosed test or validation rows.
    old=dataset("train"); old_u=unknowns("train",old)
    train=[(r[0],stress(r[1],81313+i) if i%3==0 else r[1]) for i,r in enumerate(tr+old)]
    gate_x=[x for _,x in train]+[stress(x,9293+i) if i%3==0 else x for i,(x,_) in enumerate(ut)]+old_u
    gate_y=["known"]*len(train)+["unknown"]*(len(ut)+len(old_u))
    assert not (set(r[1] for r in tr)|set(x for x,_ in ut)|set(r[1] for r in old)|set(old_u)) & (set(r[1] for r in va)|set(x for x,_ in uv))
    assert not set(TOPICS["train"])&set(TOPICS["validation"])
    start=time.perf_counter();models={};variants={}
    for name,structural in [("lexical_dual",False),("lexical_structural_dual",True)]:
        t=time.perf_counter()
        km=model(structural);gm=model(structural)
        km.fit([x for _,x in train],[y for y,_ in train]);gm.fit(gate_x,gate_y)
        sel,strict=select(km,gm,va,uv)
        variants[name]={"threshold":sel,"met_validation_constraints":strict,"train_and_validation_seconds":time.perf_counter()-t}
        models[name]=(km,gm)
    eligible=[name for name,r in variants.items() if r["met_validation_constraints"]]
    win=max(eligible or variants,key=lambda n:variants[n]["threshold"]["utility"])
    selected=variants[win]["threshold"]
    # Persist model selection and cut before importing any fresh lockbox rows.
    selection={"winner":win,"variants":variants,"train_known_n":len(train),"training_new_known_n":len(tr),"train_gate_unknown_n":len(ut)+len(old_u),"validation_known_n":len(va),"validation_unknown_n":len(uv)}
    (HERE/"route-v2-selection.json").write_text(json.dumps(selection,indent=2))
    from route_v2_lockbox import make_lockbox,TOPICS as LOCK_TOPICS
    known,other,mixed=make_lockbox()
    assert not set(LOCK_TOPICS)&(set(TOPICS["train"])|set(TOPICS["validation"])|set().union(*OLD_TOPICS.values()))
    raw_train={r[1] for r in tr+old+va}|set(x for x,_ in ut+uv)|set(old_u)
    assert not (set(r[1] for r in known)|set(other)|set(mixed)) & raw_train
    assert not (set(r[1] for r in known)|set(other)|set(mixed)) & set(gate_x)
    # Previous lexical model and its original threshold. Compare on identical fresh data.
    base=classifier(False,False);base.fit([r[1] for r in old],[r[0] for r in old])
    bcut={"confidence":json.loads((HERE/"results.json").read_text())["threshold_validation_only"],"margin":0.0,"unknown_max":1.0}
    xs=[r[1] for r in known];y=[r[0] for r in known]
    stressed=[stress(s,15171+i) for i,s in enumerate(xs)]
    results={}
    for name,km,gm,cut in [("old_lexical",base,None,bcut),(win,*models[win],selected)]:
        r={"threshold":cut,"clean":known_metrics(predict(km,gm,xs),y,cut),
           "stressed":known_metrics(predict(km,gm,stressed),y,cut)}
        for typ,texts in [("mixed",mixed),("other",other)]:
            _,k=apply(predict(km,gm,texts),cut);r[typ+"_reject"]=float((~k).mean())
            _,k=apply(predict(km,gm,[stress(s,33171+i) for i,s in enumerate(texts)]),cut);r[typ+"_stress_reject"]=float((~k).mean())
        times=[]
        for s in xs[:80]:
            t=time.perf_counter();predict(km,gm,[s]);times.append((time.perf_counter()-t)*1000)
        r["warm_ms"]={"p50":float(np.percentile(times,50)),"p95":float(np.percentile(times,95))}
        results[name]=r
    result={"selection":selection,"lockbox":{"known_n":len(known),"mixed_n":len(mixed),"other_n":len(other),"topics":LOCK_TOPICS,"known_template_families":24},"metrics":results,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"elapsed_seconds":time.perf_counter()-start}
    (HERE/"route-v2-results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(selection,indent=2))
    for n,r in results.items():
        print(n,{k:v for k,v in r.items() if k not in ("clean","stressed")})
        for k in ("clean","stressed"):print(k,{a:r[k][a] for a in ("macro_f1","coverage","accepted_accuracy","accepted_correct_rate")})
if __name__=="__main__":main()
