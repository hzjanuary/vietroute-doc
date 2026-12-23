"""Original lockbox V4; separate authorship grammar, topics and mixed patterns."""
import random
TOPICS=["điều tiết hồ chứa","hydro xanh","mạ kim loại","định vị vệ tinh","theo dõi côn trùng","xe điện đô thị","tái sử dụng bao bì","bảo tồn san hô"]
PAIR=[
("Nội dung {t} — tài liệu {a}\nMục {i}. {one}\nI. {b}; II. {c}; III. {d}.\nMục {j}. {two}\n{end}",
 ("Chọn kết luận dựa vào ví dụ","Tìm đại lượng chưa biết và trình bày lý do","Ghi lựa chọn trên phiếu trả lời"),
 ("Kết luận II được xác nhận đúng","Đại lượng đối chiếu {d}, đúng phương pháp ghi nhận điểm từng phần","Áp dụng hướng dẫn đánh giá này")),
("Phiên số {a} / {t}\n{i}. {one}\nA. {c}  B. {b}  C. {d}.\n{j}. {two}\n{end}",
 ("Điều kiện nào làm thay đổi kết quả?","Hãy nêu một cách chứng minh","Tự đưa ra đáp số thích hợp"),
 ("Điều kiện B là đáp án chuẩn","Chấp nhận cách chứng minh có căn cứ tương đương","Khi thiếu đơn vị, giảm điểm theo quy định")),
("{t}\n{i}) {one}\n{j}) {two}\n{end}",
 ("Học viên đọc tình huống sau rồi tự tìm kết quả","Nêu hai luận cứ để xác định phương án","Viết lời giải vào phần làm bài"),
 ("Học viên đạt nếu đưa ra giá trị {a}","Hai luận cứ phù hợp được tính đủ điểm","Không bắt buộc lời giải giống mẫu")),
("Tập {b}: {t}\nBài {i}. {one}\nBài {j}. {two}\n{end}",
 ("Giải bài toán trên; chọn ý có cơ sở","Trả lời bằng cách tính hoặc so sánh","Nộp câu trả lời khi hoàn thành"),
 ("Ý đúng ở phần thứ nhất là mục A","Lời giải cần có phép tính hoặc so sánh kết quả","Tổng điểm tính theo mức đã thống nhất")),
]
OTHER={
"lecture":[
"Chuyên đề học về {t}\nKhi tìm hiểu đặc tính cơ bản, cần mô tả điều kiện vận hành. Giảng viên dùng trường hợp {a} để minh họa điểm quan trọng.\nLưu ý: trên thực tế một số giả định không luôn đúng.\nHãy liên hệ với nội dung buổi trước.",
"Phần kiến thức {i}\nMục tiêu là giúp người học diễn giải {t} bằng nguyên tắc thay vì học thuộc. Ta bắt đầu với ví dụ nhỏ rồi mở rộng phạm vi áp dụng.\nĐọc lại định nghĩa trước khi luyện tập.",
"Học liệu chuyên môn\n{t}\nNội dung trọng tâm gồm cơ sở lý luận, phương pháp áp dụng và ví dụ. Trường hợp {a} giúp phân biệt hai khái niệm.\nGhi nhớ giới hạn của cách giải thích.",
"Tóm lược tiết học về {t}\n• Hình thành khái niệm.\n• Phân tích ví dụ.\n• Vận dụng và nhận xét.\nCâu hỏi thảo luận: tại sao các yếu tố cùng ảnh hưởng đến kết quả?"
],
"form":[
"Đề nghị xử lý hạng mục {t}\nTên đơn vị gửi: ..................\nNơi nhận trả lời: ..................\n□ Cấp mới □ Bổ sung\nHọ tên người xác nhận: ..................",
"Phiếu tiếp nhận số {a}\nNgười liên hệ [               ]\nMã định danh [               ]\nLý do đề nghị về {t} [               ]\nNgười có trách nhiệm ký [               ]",
"BẢN KHAI {t}\nĐịa chỉ nhận thông báo: _____\nNgày lập: _____\nĐã đính kèm hồ sơ: □ Có □ Không\nXác nhận: _____",
"Trang {i} / {t}\nNgười nộp ghi đầy đủ các mục sau.\nHọ và tên ........... Điện thoại ...........\nNội dung xin thay đổi ...........\n□ Đồng ý □ Không đồng ý"
],
"table":[
"Thống kê {t}\nKỳ  Số đo đầu  Số đo cuối\n{i}  {a}  {b}\n{j}  {c}  {d}\n{k}  {d}  {a}",
"Dữ liệu quan sát số {b}\nNhóm\tTrung bình\tBiên độ\n{i}\t{a}\t{b}\n{j}\t{c}\t{d}\n{k}\t{d}\t{c}",
"Tập dữ kiện {t}\nĐợt;Mức một;Mức hai\n{i};{a};{b}\n{j};{c};{d}\n{k};{b};{a}",
"Đo theo chỉ tiêu {t}\nMã / Giá trị / Chênh lệch\n{i} / {a} / {b}\n{j} / {c} / {d}\n{k} / {c} / {a}"
],
"prose":[
"Trong buổi giới thiệu về {t}, nhiều người chia sẻ trải nghiệm khác nhau. Nhóm chúng tôi nghe các ý kiến rồi trao đổi với những người có mặt. Vài ngày sau họ liên hệ lại để kể thêm một tình huống. Chúng tôi tiếp tục ghi nhận mà chưa kết luận.",
"Buổi sáng, tôi gặp người bạn đang làm việc liên quan đến {t}. Anh kể rằng công việc đã thay đổi kể từ năm trước. Chúng tôi đi qua một địa điểm mới rồi ngồi nghỉ khoảng {a} phút trước khi quay về.",
"Cuộc thảo luận về {t} kéo dài tới cuối ngày. Một số ý kiến được thống nhất, một số vẫn chưa có lời giải. Người phụ trách nói sẽ tiếp tục trao đổi để biết quyết định có phù hợp không.",
"Bản tin địa phương ghi nhận sự kiện liên quan {t}. Đại diện các nhóm đã đến tham dự và đặt nhiều câu hỏi. Kết quả cuối cùng sẽ được thông báo sau, khi tất cả các ý kiến đã được tổng hợp."
]}
OOD=[
"Nhắc lịch: gặp ở sảnh tầng {i} sau {a} phút.",
"CONNECT gateway-{a}:8080\nERR_TIMEOUT\nretry after {b}ms",
"Xác nhận đăng nhập thiết bị mới, mã một lần {a}{b}.",
"Chào bạn! Mình đang trên đường, vui lòng nhắn lại địa chỉ.",
"Hôm nay giao miễn phí cho đơn hàng mã {a}; số lượng giới hạn.",
"Lệnh shell: cp /tmp/{a}.log /var/log/archive/",
"Rửa gạo, cho {a} ml nước vào nồi, bật nút nấu.",
"Chỉ còn một mảnh không đọc được về {t}.",
"@#@ {a} ... / / {b} ... 文字",
"Ứng dụng đang cập nhật, còn {a}% dung lượng.",
"Bạn được mời tham gia nhóm chat, bấm để chấp nhận.",
"Kết quả ping {a}: packet loss {b}%."
]
def make_lockbox():
    r=random.Random(120941); known=[]
    def v(t):
        d={x:r.randrange(21,998) for x in "abcd"};d.update(t=t,i=r.randrange(1,8),j=r.randrange(8,16),k=r.randrange(16,25));return d
    for f,(fmt,exam,key) in enumerate(PAIR):
        for t in TOPICS:
            for _ in range(12):
                d=v(t)
                for label,slot in (("exam",exam),("answer_key",key)):
                    ctx=dict(d);ctx.update(dict(zip(("one","two","end"),[x.format(**d) for x in slot])))
                    known.append((label,fmt.format(**ctx),f"matched/{label}/{f}/{t}"))
    for label,pats in OTHER.items():
        for f,p in enumerate(pats):
            for t in TOPICS:
                for _ in range(12):
                    d=v(t);h=r.choice(["","Hồ sơ {a}\n","Chủ đề {t}\n"]).format(**d)
                    known.append((label,h+p.format(**d),f"other/{label}/{f}/{t}"))
    known=list({z[1]:z for z in known}.values());r.shuffle(known)
    ood=list(dict.fromkeys(p.format(**v(t)) for p in OOD for t in TOPICS for _ in range(4)))
    mixed=[]
    # Both contiguous and interleaved mixtures: no special marker that identifies the class.
    while len(mixed)<320:
        a,b=r.sample(known,2)
        if a[0]==b[0]:continue
        if len(mixed)%4==0:
            lines=[]
            x=a[1].splitlines();y=b[1].splitlines()
            for i in range(max(len(x),len(y))):
                if i<len(x):lines.append(x[i])
                if i<len(y):lines.append(y[i])
            mixed.append("\n".join(lines))
        else:mixed.append(a[1]+"\n"+b[1])
    return known,ood,list(dict.fromkeys(mixed))
