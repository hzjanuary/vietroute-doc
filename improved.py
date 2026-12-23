"""Validation-only selection of a structural + lexical open-set classifier."""
import json, random, re, pathlib, time, resource
from collections import Counter
import numpy as np
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import joblib
from pilot import dataset, stress, LABELS

# Unknown templates authored independently; separate from known content
OOD = {
"train": ["Mã truy cập {a} được cấp cho thiết bị {b}.", "Hẹn gặp lại sau {a} giờ.", "Thông báo: dịch vụ tạm thời gián đoạn vào {a}.", "Ảnh {a}; đường dẫn {b}; tên tệp", "Trộn các nguyên liệu rồi đun thêm {a} phút.", "Trích đoạn chưa đầy đủ: {a} / {b}", "Gửi kèm tài liệu qua địa chỉ đã đăng ký.", "ID-{a}-{b}\nOK"],
"validation": ["Lấy hàng tại quầy trong vòng {a} phút.", "Hệ thống ghi nhận phiên đăng nhập {a}.", "Thay pin ở hộp phía sau khi cần.", "Chỉ còn {a} chỗ trống trong lịch.", "Không có văn bản đọc được.", "Mẩu giấy A-{a} / {b} rách.", "Tin nhắn mới: nhắc tôi về nhà đúng giờ.", "### {a} ? {b}"],
}
def unknowns(split, known):
    rng=random.Random(717 if split=="train" else 919)
    # Diverse short OOD patterns; multiple unknown examples from independently
    # authored template families, never using final test OOD.
    pool=[t.format(a=rng.randrange(1,999),b=rng.randrange(1,999)) for t in OOD[split] for _ in range(30 if split=="train" else 10)]
    # Mixed-class pages use only that split's known examples.
    size=600 if split=="train" else 180
    while len(pool)<size:
        a,b=rng.sample(known,2)
        if a[0]!=b[0]:pool.append(a[1]+"\n"+b[1])
    return pool

def layout_features(texts):
    out=[]
    for s in texts:
        lines=[l for l in s.splitlines() if l.strip()]
        n=max(len(s),1); k=max(len(lines),1)
        lengths=[len(l) for l in lines] or [0]
        numeric=[len(re.findall(r"\d+",l)) for l in lines] or [0]
        count=lambda pat:len(re.findall(pat,s,re.M))
        out.append({
            "chars":np.log1p(len(s)), "lines":np.log1p(len(lines)),
            "line_mean":np.log1p(np.mean(lengths)), "line_std":np.log1p(np.std(lengths)),
            "line_min":np.log1p(min(lengths)), "line_max":np.log1p(max(lengths)),
            "digit_density":count(r"\d")/n, "numeric_lines":sum(x>1 for x in numeric)/k,
            "numeric_line_variance":float(np.var(numeric)), "delimiter_density":count(r"[;|\t]")/k,
            "multi_space":count(r" {2,}")/k, "blank_marks":count(r"_{2,}|\.{3,}|\[\s*\]|□")/k,
            "questions":count(r"\?")/k, "colons":count(":")/k,
            "option_lines":count(r"^\s*(?:[A-Da-d][.)]|\([A-Da-d0-9]\))")/k,
            "numbered_lines":count(r"^\s*\d+\s*[.)]")/k,
            "upper_ratio":sum(c.isupper() for c in s)/n,
            "word_count":np.log1p(len(s.split())), "punctuation_ratio":count(r"[^\w\s]")/n,
            "short_lines":sum(x<20 for x in lengths)/k,
            "line_numeric_ratio":sum(bool(re.fullmatch(r"[\d\s;|.,%]+",l)) for l in lines)/k,
        })
    return out

def classifier(with_layout, with_unknown):
    tfidf=TfidfVectorizer(analyzer="char",ngram_range=(2,5),min_df=2,sublinear_tf=True,max_features=40000)
    if with_layout:
        shape=Pipeline([("extract",FunctionTransformer(layout_features,validate=False)),("vector",DictVectorizer()),("scale",StandardScaler(with_mean=False))])
        features=FeatureUnion([("text",tfidf),("layout",shape)],transformer_weights={"text":1.0,"layout":0.35})
    else:features=tfidf
    return Pipeline([("features",features),("clf",LogisticRegression(max_iter=1500,random_state=42,C=2.0,class_weight="balanced" if with_unknown else None))])

def probs(model,x):
    p=model.predict_proba(x); known=np.asarray([i for i,c in enumerate(model.classes_) if c in LABELS]); mag=p[:,known]
    order=np.argsort(mag,axis=1); maxp=mag.max(axis=1); margin=maxp-np.take_along_axis(mag,order[:,-2:-1],axis=1).ravel()
    pred=model.classes_[known[order[:,-1]]]
    reject=(model.classes_[p.argmax(axis=1)]=="unknown")
    return maxp,margin,pred,reject

def choose_threshold(model,known,unknown):
    xs=[stress(r[1],i) for i,r in enumerate(known)]
    y=np.array([r[0] for r in known])
    score,margin,pred,reject=probs(model,xs)
    us,um,_,ur=probs(model,unknown)
    candidates=[]
    for st in np.linspace(0,0.90,19):
        for mt in np.linspace(0,0.70,15):
            keep=(score>=st)&(margin>=mt)&~reject
            ureject=(us<st)|(um<mt)|ur
            cov=keep.mean(); acc=(pred[keep]==y[keep]).mean() if keep.any() else 0
            ood=ureject.mean()
            # Predetermined utility: correct coverage weighted, with penalty for accepting unknown.
            utility=(cov*acc)+0.75*ood - (1-acc)*cov
            candidates.append({"confidence":float(st),"margin":float(mt),"coverage":float(cov),"accepted_accuracy":float(acc),"unknown_rejection":float(ood),"utility":float(utility)})
    feasible=[c for c in candidates if c["coverage"]>=.75 and c["unknown_rejection"]>=.7]
    if not feasible:feasible=[c for c in candidates if c["coverage"]>=.75]
    chosen=max(feasible or candidates,key=lambda c:c["utility"])
    # Report representative uncertainty/coverage frontier, not just one point.
    frontier=[max([c for c in candidates if c["coverage"]>=floor],key=lambda c:c["utility"],default=None) for floor in (0.50,.75,.90)]
    return chosen,frontier

def evaluate(model, rows, sel, noise=False):
    xs=[stress(r[1],idx) if noise else r[1] for idx,r in enumerate(rows)]
    y=np.array([r[0] for r in rows]); s,m,p,r=probs(model,xs)
    keep=(s>=sel["confidence"])&(m>=sel["margin"])&~r
    return {"n":len(xs),"forced_known_macro_f1":float(f1_score(y,p,average="macro")),"coverage":float(keep.mean()),"accepted_accuracy":float((p[keep]==y[keep]).mean()) if keep.any() else None,"accepted_correct_rate":float((keep&(p==y)).mean()),"class_report":classification_report(y,p,output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(y,p,labels=list(LABELS)).tolist()}
def main():
    out=pathlib.Path(__file__).parent
    data={s:dataset(s) for s in ("train","validation","test")}
    uq={s:unknowns(s,data[s]) for s in ("train","validation")}
    assert not set(uq["train"]) & set(uq["validation"])
    mixed=[data["test"][i][1]+"\n"+data["test"][i+1][1] for i in range(len(data["test"])-1) if data["test"][i][0]!=data["test"][i+1][0]][:100]
    other=["Xin vui lòng gửi lại thư vào ngày mai.","Công thức nấu món ăn: làm sạch, đun sôi rồi để nguội.","Câu này không đủ dữ liệu để phân loại.","", "2026 #ab42", "Thông báo bảo trì hệ thống lúc 19 giờ; kết thúc khi hoàn tất.","Hướng dẫn sử dụng: mở ứng dụng, bấm nút và kiểm tra kết quả."]
    assert not set(uq["train"]) & set(mixed)
    assert not set(uq["validation"]) & set(mixed)
    assert not set(uq["train"]) & set(other)
    assert not set(uq["validation"]) & set(other)
    # Select among variants ONLY by independent validation score.
    variants={}
    models={}
    for name,layout,unknown in [("lexical",False,False),("lexical_layout",True,False),("lexical_unknown",False,True),("all_features",True,True)]:
        model=classifier(layout,unknown)
        train_x=[r[1] for r in data["train"]]; train_y=[r[0] for r in data["train"]]
        if unknown:train_x+=uq["train"];train_y+=["unknown"]*len(uq["train"])
        t=time.perf_counter();model.fit(train_x,train_y);elapsed=time.perf_counter()-t
        chosen,frontier=choose_threshold(model,data["validation"],uq["validation"])
        variants[name]={"selection":chosen,"validation_frontier":frontier,"train_seconds":elapsed}
        models[name]=model
    winner=max(variants,key=lambda k:variants[k]["selection"]["utility"])
    model=models[winner]; sel=variants[winner]["selection"]
    def rejection(xs):
        s,m,_,r=probs(model,xs)
        return float(((s<sel["confidence"])|(m<sel["margin"])|r).mean())
    # Single selected variant is evaluated on final test data.
    times=[]
    for row in data["test"][:100]:
        st=time.perf_counter();model.predict_proba([row[1]]);times.append((time.perf_counter()-st)*1000)
    # layout transformer is a script-defined Python callable. Artifact pickle is not portable
    # unless imported with matching module name; serialize only when no custom transformer.
    artifact=out/"improved.joblib"
    if winner in ("lexical","lexical_unknown"):
        joblib.dump(model,artifact,compress=3);artifact_size=artifact.stat().st_size
    else:artifact_size=None
    result={"winner":winner,"variants_validation_only":variants,"unknown_counts":{s:len(x) for s,x in uq.items()},"clean_test":evaluate(model,data["test"],sel),"stress_test":evaluate(model,data["test"],sel,True),"mixed_rejection":rejection(mixed),"other_rejection":rejection(other),"mixed_n":len(mixed),"other_n":len(other),"warm_latency_ms":{"p50":float(np.percentile(times,50)),"p95":float(np.percentile(times,95))},"peak_rss_kib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"serialized_bytes":artifact_size,"warning":"Exploratory follow-up on an already disclosed test set; requires a fresh independently authored locked test before any public claim or release."}
    (out/"improved-results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v if k not in ("clean_test","stress_test") else {a:v[a] for a in ("n","forced_known_macro_f1","coverage","accepted_accuracy","accepted_correct_rate")} for k,v in result.items()},indent=2))
if __name__=="__main__":main()
