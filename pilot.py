"""Original synthetic Vietnamese document-type routing experiment. CPU only."""
import argparse, hashlib, json, random, re, time, unicodedata, pathlib, resource
from itertools import product
import numpy as np
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

LABELS = ("exam", "answer_key", "lecture", "form", "table", "prose")
# Independently named grammar families; all topics cross all labels.
TOPICS = {
    "train": ["mưa", "điện", "đất", "sông", "cây", "ánh sáng", "vận tốc", "lịch sử", "trái cây", "cửa hàng"],
    "validation": ["nước ngầm", "địa hình", "nông trại", "sản lượng", "âm thanh"],
    "test": ["sóng biển", "thư viện", "vật liệu", "nhiệt độ", "đô thị", "vườn thú"],
}
# A separate authoring grammar per split. Header and format vary independently.
TEMPLATES = {
"train": {
"exam": ["ĐỀ THỰC HÀNH\nChủ đề: {t}\nCâu {i}: Chọn nhận định đúng về {t}.\nA. {a}\nB. {b}\nC. {c}\nD. {d}",
"BÀI KIỂM TRA\nThời gian: {a} phút\n{t}\n{j}. Phát biểu nào phù hợp?\n(a) {b} (b) {c} (c) {d}\nGiải thích câu trả lời.",
"Phần I\n{i}) Hãy nêu nguyên nhân của {t}.\n{j}) Tính giá trị còn lại nếu ban đầu là {a}.\nKhông sử dụng tài liệu."],
"answer_key": ["HƯỚNG DẪN CHẤM\nNội dung {t}\nCâu {i}: B ({a} điểm)\nCâu {j}: C ({b} điểm)\nTổng điểm: {c}",
"ĐÁP ÁN\nMã {a}\n{i} — D; {j} — A; {k} — B\nĐúng mỗi ý được {b} điểm.",
"Biểu điểm {t}\nÝ {i}: nêu đủ nội dung chính ({a})\nÝ {j}: lập luận hợp lý ({b})\nCộng: {d}"],
"lecture": ["BÀI GIẢNG\n{t}\nMục tiêu: hiểu khái niệm và giải thích ví dụ.\nKhái niệm: {t} có nhiều đặc điểm.\nVí dụ minh họa: giá trị {a}.",
"CHƯƠNG {i}\n{t}\nI. Nội dung chính\nII. Phương pháp\nIII. Tóm tắt\nGhi nhớ và thực hành sau khi đọc.",
"Chủ đề học tập {t}\nSau bài học, người học có thể phân biệt hai trường hợp.\nHoạt động {i}: thảo luận.\nKết luận: ghi lại các bước."],
"form": ["PHIẾU ĐĂNG KÝ\nNội dung: {t}\nHọ và tên: __________\nNgày: ____ / ____ / ____\nChữ ký: __________",
"BIỂU MẪU\nMã số: {a}\nĐịa chỉ: ................\nThông tin liên hệ: ..............\nXác nhận của người lập: ..",
"Thông tin {t}\nTên đơn vị: ____\nMục đích: ____\n□ Đồng ý  □ Không đồng ý\nNgười nhận: ____"],
"table": ["BẢNG TỔNG HỢP {t}\nMục | Tháng | Số lượng\n{i} | {j} | {a}\n{k} | {i} | {b}\nTổng | | {c}",
"{t}\nSTT\tĐơn vị\tGiá trị\tGhi chú\n{i}\t{a}\t{b}\t-\n{j}\t{c}\t{d}\t-",
"Thống kê {t}\nNăm  Mức  Tỷ lệ\n{a}  {b}  {c}%\n{d}  {c}  {b}%\n{b}  {a}  {c}%"],
"prose": ["{t}\nMột buổi sáng, mọi người đến nơi rồi ngồi lại để nói về những điều đã xảy ra. Chuyện liên quan đến {t} khiến họ nhớ những ngày trước. Sau {a} ngày, câu chuyện dần lắng xuống.",
"Khi đi ngang qua khu vực ấy, tôi thấy {t} có một vẻ khác thường. Tôi dừng lại và nhìn mọi người đang làm việc. Có lẽ {a} người cũng nhận ra sự thay đổi.",
"Những ngày gần đây, chủ đề {t} được nhắc nhiều. Người dân có cách nhìn riêng, tùy theo trải nghiệm và điều kiện sống. Cuộc trao đổi kéo dài {a} phút rồi kết thúc."]
},
"validation": {
"exam": ["Phiên làm bài {i}\nNội dung {t}\nHãy khoanh một phương án.\n{j}. Kết quả nào chính xác?\n(1) {a} (2) {b} (3) {c}", "Yêu cầu {t}\n{i}. Vì sao lại có hiện tượng này?\n{j}. Trình bày cách tính khi số ban đầu là {a}."],
"answer_key": ["Lời giải và thang đánh giá\n{t}\nMục {i} lựa chọn 2: {a} đ\nMục {j} lựa chọn 1: {b} đ", "Phương án chính xác\n{i}: a\n{j}: b\n{k}: d\nChấp nhận lập luận tương đương."],
"lecture": ["Nội dung buổi học: {t}\nKiến thức trọng tâm gồm hai phần.\nQuan sát ví dụ {a} để tìm quy luật.\nCần nhớ nguyên tắc này.", "Chuyên đề {t}\nKết quả mong đợi: vận dụng kiến thức.\nPhần minh hoạ: làm theo từng bước."],
"form": ["Đơn đề nghị {t}\nNgười yêu cầu: .............\nSố hồ sơ: {a}\nĐã kiểm tra: □\nKý xác nhận: .............", "Mẫu khai thông tin\n{t}\nTên: __________\nNơi ở: __________\nNgày lập: __________"],
"table": ["Số liệu {t}\nKỳ,Sản phẩm,Khối lượng\n{i},{a},{b}\n{j},{c},{d}", "Bảng theo dõi {t}\n{a}\t{b}\t{c}\n{b}\t{c}\t{d}\n{d}\t{a}\t{c}"],
"prose": ["Họ từng nghĩ chuyện {t} sẽ không thay đổi, nhưng hôm nay họ nhận ra một điều khác. Suốt {a} giờ, những người có mặt chỉ im lặng.", "Mỗi lần tôi nghe nhắc đến {t}, những kỷ niệm cũ lại trở về. Không phải ai cũng kể lại cùng một câu chuyện. Chúng tôi gặp nhau sau {a} tháng."]
},
"test": {
"exam": ["{t}\nThí sinh trả lời tự luận.\nBài {i} — Tìm x nếu x + {a} = {b}.\nBài {j} — So sánh hai cách giải.", "Mã {a}\n{i}. Nhận định nào sai?\nI. {b}; II. {c}; III. {d}.\nChỉ đánh dấu một lựa chọn.", "Phiên kiểm tra về {t}\nTình huống {i}: hãy xác định số còn lại.\nChọn: đúng / sai.\nNêu cơ sở của quyết định."],
"answer_key": ["Kết quả đối chiếu {t}\n{i} = II; {j} = III; {k} = I.\nChấm đạt nếu đủ hai điều kiện.\nMỗi phần {a} điểm.", "Lời giải mẫu\nBài {i}: x = {a}.\nBài {j}: dùng cách thứ nhất.\nKhông trừ điểm nếu trình bày tương đương.", "Bảng phân bổ điểm {t}\nMục {i} — đúng: {a}; sai: 0\nMục {j} — đủ: {b}; thiếu: 0\nĐiểm tối đa: {c}."],
"lecture": ["{t}\nKhi xem xét vấn đề này, cần phân biệt nguyên lý và ứng dụng.\nĐịnh nghĩa: giá trị thay đổi theo điều kiện.\nHãy lưu ý trường hợp ngoại lệ.", "Tiết {i}: chuyên mục {t}\nÔn lại kiến thức cũ.\nKhảo sát ví dụ có giá trị {a}.\nThực hành nhóm rồi rút ra nhận xét.", "Tài liệu ôn tập {t}\n1. Cơ sở lý thuyết\n2. Cách áp dụng\n3. Những điểm dễ nhầm lẫn\nTóm lược: so sánh trước và sau."],
"form": ["Yêu cầu cung cấp {t}\nĐơn vị [             ]\nĐiện thoại [             ]\nMã yêu cầu: {a}\nKý tên [             ]", "BẢN KÊ\n{t}\nNgười chịu trách nhiệm: ........\nThời điểm: .... giờ ....\n□ Đã nhận □ Chưa nhận", "Xác nhận thông tin {t}\nHọ tên người nộp [ ]\nNội dung cần sửa [ ]\nNơi nhận [ ]\nNgày hoàn thành [ ]"],
"table": ["{t}\nChỉ tiêu         Q1        Q2\nNhóm {i}           {a}        {b}\nNhóm {j}           {c}        {d}\nTrung bình       {b}        {c}", "Mã;Đợt;Mức\n{i};{a};{b}\n{j};{c};{d}\n{k};{b};{c}", "{t}\n{a}   {b}   {c}   {d}\n{d}   {c}   {b}   {a}\n{b}   {a}   {d}   {c}\nNguồn: tổng hợp."],
"prose": ["Trong lúc quan sát {t}, chúng tôi nghe thấy tiếng động từ xa. Tôi quay lại, thấy vài người đi qua. Họ kể rằng {a} năm trước nơi đây yên tĩnh hơn nhiều.", "Người kể chuyện không chắc mình đã nhìn thấy gì. Dù vậy, cuộc gặp về {t} vẫn để lại ấn tượng lâu dài. Mọi người tản đi khi trời bắt đầu tối.", "Mãi đến hôm sau tôi mới hiểu vì sao mọi người quan tâm đến {t}. Họ chia sẻ những khó khăn và hy vọng. Sau {a} phút, chúng tôi quyết định ra về."]
}
}
def dataset(split):
    rng=random.Random({"train":314,"validation":617,"test":827}[split])
    rows=[]
    n={"train":15,"validation":10,"test":10}[split]
    for label, templates in TEMPLATES[split].items():
        for family, template in enumerate(templates):
            for topic in TOPICS[split]:
                for rep in range(n):
                    vals={q:rng.randrange(11,999) for q in "abcd"}
                    vals.update(t=topic,i=rng.randrange(1,8),j=rng.randrange(8,16),k=rng.randrange(16,25))
                    txt=template.format(**vals)
                    rows.append((label,txt,f"{split}/{label}/{family}/{topic}"))
    rng.shuffle(rows)
    return rows

def stress(text, seed):
    rng=random.Random(seed); lines=text.splitlines()
    if len(lines)>2 and rng.random() < 0.5: lines=lines[1:]
    text="\n".join(lines)
    chars=[]
    for ch in text:
        if rng.random()<0.18:
            ch="".join(c for c in unicodedata.normalize("NFD",ch) if unicodedata.category(c)!="Mn").replace("đ","d").replace("Đ","D")
        if ch in "lI1oO0" and rng.random()<0.20: ch=rng.choice("lI1oO0")
        if rng.random()>=0.015: chars.append(ch)
    return "".join(chars)

def evaluate(model, rows, threshold=None, noise=False):
    ys=[r[0] for r in rows]
    xs=[stress(r[1],idx) if noise else r[1] for idx,r in enumerate(rows)]
    p=model.predict_proba(xs); pred=model.classes_[np.argmax(p,axis=1)]
    keep=np.ones(len(xs),dtype=bool) if threshold is None else p.max(axis=1)>=threshold
    return {"n":len(xs),"macro_f1":float(f1_score(ys,pred,average="macro")),
            "coverage":float(keep.mean()),"accepted_accuracy":float(np.mean(pred[keep]==np.array(ys)[keep])) if keep.any() else None,
            "class_report":classification_report(ys,pred,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(ys,pred,labels=list(LABELS)).tolist()}
def main():
    import joblib
    out=pathlib.Path(__file__).parent
    data={s:dataset(s) for s in TOPICS}
    # Group and topic leak checks; text hash exact duplicates rejected across splits.
    for a,b in (("train","validation"),("train","test"),("validation","test")):
        for col in (1,2):
            assert not set(r[col] for r in data[a]) & set(r[col] for r in data[b])
        assert not set(TOPICS[a]) & set(TOPICS[b])
    model=make_pipeline(TfidfVectorizer(analyzer="char",ngram_range=(2,5),min_df=2,sublinear_tf=True,max_features=40000),LogisticRegression(max_iter=500,random_state=42,C=2.0))
    t=time.perf_counter(); model.fit([r[1] for r in data["train"]],[r[0] for r in data["train"]]); train_time=time.perf_counter()-t
    # Use validation only to find highest useful confidence keeping >=90% validation coverage.
    ps=model.predict_proba([stress(r[1],idx) for idx,r in enumerate(data["validation"])])
    threshold=float(np.quantile(ps.max(axis=1),.10))
    # Mixed/out-of-domain only used for evaluation (NOT threshold selection).
    mixed=[("mixed",data["test"][i][1]+"\n"+data["test"][i+1][1],"mixed") for i in range(len(data["test"])-1) if data["test"][i][0]!=data["test"][i+1][0]][:100]
    other=["Xin vui lòng gửi lại thư vào ngày mai.","Công thức nấu món ăn: làm sạch, đun sôi rồi để nguội.","Câu này không đủ dữ liệu để phân loại.","", "2026 #ab42", "Thông báo bảo trì hệ thống lúc 19 giờ; kết thúc khi hoàn tất.","Hướng dẫn sử dụng: mở ứng dụng, bấm nút và kiểm tra kết quả."]
    def reject_rate(xs):return float((model.predict_proba(xs).max(axis=1)<threshold).mean())
    times=[]
    for r in data["test"][:100]:
        start=time.perf_counter(); model.predict_proba([r[1]]); times.append((time.perf_counter()-start)*1000)
    artifact=out/"baseline.joblib"; joblib.dump(model,artifact,compress=3)
    results={"data_source":"Original synthetic Vietnamese grammar only; held out topics and template families","sklearn":sklearn.__version__,"counts":{s:len(r) for s,r in data.items()},"train_seconds":train_time,"threshold_validation_only":threshold,"clean_test":evaluate(model,data["test"],threshold),"stress_test":evaluate(model,data["test"],threshold,True),"mixed_test_n":len(mixed),"mixed_reject_rate":reject_rate([r[1] for r in mixed]),"other_reject_rate":reject_rate(other),"other_test_n":len(other),"warm_single_page_latency_ms":{q:float(np.percentile(times,p)) for q,p in (("p50",50),("p95",95))},"peak_rss_kib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"artifact_bytes":artifact.stat().st_size,"labels":LABELS}
    (out/"results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps({k:v if k not in ("clean_test","stress_test") else {a:v[a] for a in ("n","macro_f1","coverage","accepted_accuracy")} for k,v in results.items()},indent=2))
if __name__=="__main__":main()
