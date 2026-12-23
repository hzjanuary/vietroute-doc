"""Additional original matched exam/answer-key contrasts, independent validation."""
import random
TOPICS={
"train":["kiểm soát độ rung","nuôi cấy mô","bảo dưỡng thang máy","thủy văn","tổ chức giao hàng","thu hồi nhiệt","phân loại vật liệu","lưới điện thông minh","du lịch sinh thái","bảo vệ vùng bờ"],
"validation":["cảm biến ánh sáng","sấy thực phẩm lạnh","phân tích âm thanh","thực vật dược liệu","đo lưu lượng"]
}
FRAME=[
"{t} / mã {a}\n{i}. {first}\nA. {b}  B. {c}  C. {d}  D. {a}\n{j}. {second}\n{last}",
"Mục {i} — {t}\n{first}   [ ] A  [ ] B  [ ] C  [ ] D\nMục {j}: {second}\nGhi chú: {last}",
"Tài liệu số {a}: {t}\n{i}) {first}\nI. {b}; II. {c}; III. {d}.\n{j}) {second}\n{last}",
"{t} — phần {i}\nNội dung {j}: {first}\nNội dung {k}: {second}\n{last}",
]
PAIR={
"train":[
(("Chọn phương án phù hợp","Hãy nêu lý do em lựa chọn","Ghi đáp số vào tờ trả lời"),("Phương án B là kết quả đúng","Nêu đủ lý do được điểm tối đa","Ghi nhận cách giải tương đương")),
(("Điều nào sai với điều kiện đã cho?","Tìm kết luận từ dữ kiện","Tự tính và ghi đơn vị"),("Điều C là nhận định sai cần chọn","Kết luận chuẩn là {b}","Sai đơn vị trừ điểm thành phần")),
(("Xác định giá trị chưa biết","Lập luận để bác bỏ phương án khác","Không bỏ qua bước giải"),("Giá trị cần đối chiếu là {c}","Chấp nhận lập luận khác nếu tương đương","Không trừ nếu trình bày theo cách khác")),
(("Trả lời nhận định nào đúng","Mô tả phương pháp thực hiện","Học viên viết kết quả"),("Nhận định A được tính đúng","Mô tả đúng phương pháp đạt điểm tối đa","Cán bộ chấm đối chiếu đáp số")),
(("Hãy lựa chọn đáp án","So sánh hai biểu thức đã cho","Giải thích lựa chọn"),("Đáp án chuẩn: D","Hai biểu thức tương đương được công nhận","Nếu thiếu giải thích, giảm mức điểm")),
(("Chọn kết luận có căn cứ","Tính mức thay đổi","Ghi rõ cách tính"),("Kết luận B là chính xác","Mức thay đổi theo lời giải là {d}","Chấm cả hai cách tính phù hợp")),
(("Nêu điều kiện cần thiết","Chứng minh kết quả đúng","Viết câu trả lời của em"),("Điều kiện được chấp nhận gồm hai ý","Chứng minh đủ hai ý mới đạt tối đa","Cách viết khác không ảnh hưởng điểm")),
(("Mục {i} hãy khoanh một ô","Mục {j} tìm lời giải","Không ghi ký hiệu ngoài đáp án"),("Mục {i} khoanh ô C","Mục {j} đáp số {b}","Chấm theo thứ tự đề kiểm tra")),
(("Đọc tình huống và chọn ý hợp lý","Cho biết nguyên nhân của kết quả","Phần giải thích viết ngắn gọn"),("Ý hợp lý là mục A","Nguyên nhân đúng được công nhận","Thiếu một ý giảm điểm")),
(("Tìm đáp số cuối cùng","Viết lập luận dẫn đến đáp số","Nộp bài khi hết giờ"),("Đáp số cuối cùng {c}","Lập luận đúng vẫn được điểm nếu sai số","Kết thúc chấm khi đã cộng đủ mức"))
],
"validation":[
(("Hãy chọn nhận xét đúng","Xác định giá trị rồi giải thích","Nêu cách giải"),("Nhận xét III được xác nhận đúng","Giá trị chuẩn {c}, cách giải khác vẫn đạt","Phân bổ điểm theo ý")),
(("Bài {i} tìm kết luận","Bài {j} chỉ ra căn cứ","Thí sinh ghi vào phần bài làm"),("Bài {i} kết luận C","Bài {j} căn cứ đủ thì tính điểm","Chấp thuận lời giải khác")),
(("Chọn kết quả và lý giải","So sánh hai dữ kiện","Đáp số ghi cuối trang"),("Kết quả đúng là {d}","Giải thích đầy đủ hưởng mức tối đa","Đối chiếu theo đáp số đã cho"))
]}
def vals(r,t):
    d={x:r.randrange(41,995) for x in "abcd"};d.update(t=t,i=r.randrange(1,8),j=r.randrange(8,16),k=r.randrange(16,25));return d
def contrasts(split):
    rng=random.Random(46416 if split=="train" else 71419);out=[]
    fs=FRAME if split=="train" else ["Mã {a} / {t}\nCâu {i}: {first}\nA-{b}; B-{c}; C-{d}.\nCâu {j}: {second}\n{last}","Phiên {i} — chủ đề {t}\n{i}. {first}\n{j}. {second}\n{last}"]
    for f,fmt in enumerate(fs):
        for j,pair in enumerate(PAIR[split]):
            for topic in TOPICS[split]:
                for _ in range(3 if split=="train" else 5):
                    d=vals(rng,topic)
                    for label,slot in zip(("exam","answer_key"),pair):
                        v=dict(d);v.update(dict(zip(("first","second","last"),[x.format(**d) for x in slot])))
                        out.append((label,fmt.format(**v),f"{split}/pair/{f}/{j}/{topic}"))
    out=list({r[1]:r for r in out}.values());rng.shuffle(out);return out
