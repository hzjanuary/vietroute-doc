"""Independent matched-function and open-set lockbox; freeze before predictions."""
import random
TOPICS=["hệ thống sưởi","bảo tồn chim","đèn tín hiệu","thiết bị lọc bụi","phục hồi rừng","mạng lưới kho lạnh","điều khiển van","cảm biến độ ẩm"]
MATCHED=[
("Bản ghi {a} // {t}\n{i}. {one} ................................\n{j}. {two} ................................\n□ {left} □ {right}",
 ("Từ dữ kiện, rút ra kết luận","Nêu bước tính để giải thích đáp số","Kết luận 1","Kết luận 2"),
 ("Điền cơ quan đề nghị","Ghi liên hệ để nhận kết quả","Cơ quan","Cá nhân")),
("Tờ số {b}. {t}\n{one} [                 ]\n{two} [                 ]\nĐánh dấu một ô: □ {left} □ {right}",
 ("Dựa vào tình huống và trả lời","Cho biết nhận định nào có căn cứ","Nhận định A","Nhận định B"),
 ("Họ tên người đại diện","Địa chỉ gửi văn bản","Nộp mới","Cập nhật")),
("Nội dung {t}\nMã {c}\n{one} ___\n{two} ___\n□ {left}   □ {right}",
 ("Suy ra giá trị chưa biết","Giải thích tại sao kết quả thay đổi","Có thể","Không thể"),
 ("Khai ngày bắt đầu thủ tục","Ghi người nhận thông báo","Có hồ sơ","Thiếu hồ sơ")),
("{t} — trang {i}\n{one}: ...............\n{two}: ...............\nChọn □ {left} □ {right}",
 ("Viết kết quả tính toán","Giải thích ý nghĩa của số vừa tìm","Đúng","Sai"),
 ("Nhập thông tin người yêu cầu","Ghi ngày ký và xác nhận","Đồng ý","Từ chối")),
("Mục {i} và {j}\nChủ đề {t}\n{one} __________________\n{two} __________________\n□ {left} □ {right}",
 ("Hoàn thành bài tập so sánh","Nêu bằng chứng hỗ trợ nhận xét","Ý kiến I","Ý kiến II"),
 ("Đăng ký hạng mục cần xử lý","Điền phương thức liên lạc","Trực tiếp","Bưu điện")),
]
OTHER={
"answer_key":[
"Quy định ghi điểm cho phần {t}\nÝ {i}: có kết luận đúng thì tính đủ.\nÝ {j}: nếu chưa lập luận, chỉ cho một phần.\nChấp thuận cách làm khác có cùng kết quả.",
"Phiên đối chiếu mã {a}\n{i} — đáp số {b}; {j} — đáp số {c}.\nNgười chấm dùng quy tắc làm tròn để ghi mức điểm, không loại kết quả chỉ khác ký hiệu.",
"ĐÁNH GIÁ PHƯƠNG ÁN {t}\nĐáp án phù hợp là mục cuối.\nNêu đúng lý do chính đạt mức cao nhất; chỉ đoán kết luận đạt mức thấp.",
"Bảng chấm đã thống nhất\nMục | Phương án | Điểm\n{i} | B | {a}\n{j} | D | {b}\n{k} | A | {c}\nKhông tính quá tổng điểm."
],
"lecture":[
"Phần lý giải của chuyên đề {t}\nNguyên tắc cần hiểu là mối quan hệ giữa điều kiện và hiện tượng. Trong ví dụ {a}, ta có thể quan sát một trường hợp đặc biệt. Khi áp dụng sang hệ khác, cần kiểm tra giả định.\nGhi chú cho giờ thảo luận tiếp theo.",
"Giới thiệu tiết học {i}\nNghiên cứu {t} qua các bước nhận diện, phân tích và giải thích.\nCác bước giúp người học hiểu tình huống, nhưng không thay thế quan sát thực tế.\nĐọc tiếp phần ví dụ sau khi hiểu định nghĩa.",
"Chủ điểm {t}: tài liệu ôn tập\nNội dung đầu tiên giải thích cách sự thay đổi diễn ra. Nội dung thứ hai mở rộng kiến thức bằng so sánh.\nSau tiết này, hãy mô tả nguyên lý theo cách riêng.",
"Khái niệm nền về {t}\n• Hiểu trường hợp phổ biến.\n• Nhận biết ngoại lệ.\n• Giải thích bằng sơ đồ.\nTrọng tâm: liên kết các ý, không học thuộc máy móc."
],
"table":[
"Mục dữ kiện {t}\nMã | Lần trước | Lần sau\n{i} | {a} | {b}\n{j} | {c} | {d}\n{k} | {d} | {a}",
"Đơn vị ghi\tKhoảng đầu\tKhoảng cuối\nMẫu{i}\t{a}\t{b}\nMẫu{j}\t{c}\t{d}\nMẫu{k}\t{d}\t{c}",
"Bảng tại thời điểm {a}\n{t}\n{a}      {b}      {c}\n{c}      {d}      {a}\n{b}      {a}      {d}",
"Nhóm;Tần suất;Kết quả\n{i};{a};{b}\n{j};{c};{d}\n{k};{b};{a}\nThống kê tổng hợp {t}."
],
"prose":[
"Trong buổi tham quan về {t}, chúng tôi có cơ hội nghe câu chuyện từ những người đã làm việc ở đây nhiều năm. Một vài thay đổi khiến họ cảm thấy lo lắng. Sau {a} phút, cả đoàn chuyển tới nơi tiếp theo và tiếp tục trao đổi.",
"Một buổi sáng, có người gọi tôi tới để hỏi về {t}. Khi tới nơi, tôi thấy mọi người đang nói chuyện bên ngoài. Họ kể lại những điều đã xảy ra trong các tuần trước. Cuối cùng, tôi quyết định ghi chép để nhớ.",
"Biên bản ghi nhận ý kiến từ cuộc họp về {t} cho thấy mỗi nhóm có một cách nhìn riêng. Có ý kiến đề xuất tiếp tục tìm hiểu nhưng chưa đưa ra kết luận. Các bên thống nhất gặp lại khi đã có thêm thông tin.",
"Bản tin cuối ngày cho biết đơn vị đã tổ chức giới thiệu về {t}. Một số người tham gia từ xa, những người khác có mặt tại hội trường. Người phụ trách cảm ơn mọi người và thông báo sẽ gửi kết quả sau."
]}
UNKNOWN=[
"Nhắn chị: em đã tới nơi, xuống đón em với.",
"POST /api/session/{a} HTTP/1.1\nstatus: 403\nrequest-id: {b}",
"Đơn đặt đồ uống {a}: ít đường, không đá.",
"Chỉ dẫn từ ứng dụng: chạm để mở cuộc trò chuyện.",
"Chúc mừng, số voucher của bạn là {a}-{b}.",
"Cho sả vào chảo, đảo đều rồi thêm nước mắm. Tắt bếp.",
"Nhiệt độ thiết bị {a}°C; tốc độ quạt {b} RPM.",
"ảnh {t} bị rách; chỉ còn chữ {c}.",
"___ // ?? {a} #? {b} ##",
"Phiên nghe trực tuyến kết thúc sau {a} phút.",
"Tệp {a}.zip tải xuống chưa hoàn tất. Thử lại sau.",
"คำว่า x / 说明 / {a} ///",
]
def make_lockbox():
    rng=random.Random(138559);known=[]
    def v(t):
        d={x:rng.randrange(31,998) for x in "abcd"};d.update(t=t,i=rng.randrange(1,8),j=rng.randrange(8,16),k=rng.randrange(16,25));return d
    for family,(fmt,exam,form) in enumerate(MATCHED):
        for t in TOPICS:
            for _ in range(10):
                d=v(t)
                for label,slots in (("exam",exam),("form",form)):
                    context=dict(d);context.update(dict(zip(("one","two","left","right"),slots)))
                    known.append((label,fmt.format(**context),f"matched/{label}/{family}/{t}"))
    for label,patterns in OTHER.items():
        for family,p in enumerate(patterns):
            for t in TOPICS:
                for _ in range(12):
                    d=v(t);prefix=rng.choice(["","Tập nội dung {a}\n","Chủ đề {t}\n"]).format(**d)
                    known.append((label,prefix+p.format(**d),f"other/{label}/{family}/{t}"))
    known=list({r[1]:r for r in known}.values());rng.shuffle(known)
    ood=list(dict.fromkeys(p.format(**v(t)) for p in UNKNOWN for t in TOPICS for _ in range(4)))
    mixed=[]
    while len(mixed)<300:
        a,b=rng.sample(known,2)
        if a[0]!=b[0]:mixed.append(a[1]+"\n"+b[1])
    return known,ood,list(dict.fromkeys(mixed))
