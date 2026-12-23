"""Independently authored new synthetic evaluation bank; freeze before predictions."""
import random
TOPICS=["đo mực thủy triều","công nghệ sấy","rừng ngập mặn","giám sát chất lượng không khí","chăn nuôi dê","robot dịch vụ","an toàn thực phẩm","đường truyền quang"]
FORMS={
"exam":[
"Thời lượng thực hiện: {a} phút\nTình huống {t}\nHãy đọc nhận định và chọn đúng hoặc sai.\n{i}. Mức tăng luôn cố định.\n{j}. Kết quả phụ thuộc điều kiện.\nViết lý do cho từng lựa chọn.",
"{t} — phiên {a}\nLập luận nào có thể bác bỏ giả thuyết?\nI. Dữ kiện {b}; II. Dữ kiện {c}; III. Dữ kiện {d}.\nChỉ chọn một mục. Không điền tên lên phần lời giải.",
"Yêu cầu đánh giá năng lực\nBài {i}. Giả sử thông tin nhận được về {t} thay đổi. Mô tả cách xử lý.\nBài {j}. Tính phần còn lại từ {a} và {b}.\nĐáp số: __________",
"Chủ đề {t}\nNghiên cứu dữ kiện sau rồi trả lời ba ý.\n{i}) Xác định biến phụ thuộc. {j}) So sánh giá trị trước và sau. {k}) Đề xuất cách kiểm tra lại.\nNộp giấy sau khi hoàn thành."],
"answer_key":[
"Biên bản thống nhất cách đánh giá {t}\nLựa chọn thứ hai được tính đúng ở mục {i}; lựa chọn thứ tư đúng ở mục {j}.\nBài giải khác phương pháp vẫn đạt nếu kết quả tương đương.",
"Bản đối chiếu bài làm số {a}\n{i}: đạt — nêu đúng dữ kiện\n{j}: đạt — giải thích đủ\n{k}: không đạt nếu kết luận thiếu cơ sở\nGhi nhận một phần khi ý đúng nhưng diễn đạt chưa đầy đủ.",
"Tổ chấm môn {t}\nMã câu | kết luận | mức điểm\n{i} | Sai | {a}\n{j} | Đúng | {b}\nCộng điểm phần trả lời, không cộng thêm vì cách trình bày.",
"Lời giải đã duyệt\nTừ {a} và {b} suy ra {c}. Đối với {t}, dùng kết luận này cho câu {i}.\nNếu học viên chọn phương án khác nhưng chứng minh đúng, công nhận tương đương."],
"lecture":[
"Chuyên khảo học phần {t}\nTừ một hệ đơn giản ta có thể nhận ra đặc điểm chung của nhiều hệ tương tự. Để hiểu lý do, cần xem xét các điều kiện biến đổi.\nVí dụ {a} làm rõ vai trò của một giả định.\nSau buổi học, giải thích được cơ chế này bằng lời của mình.",
"Phiên giảng thứ {i}\nTrước khi đi sâu vào {t}, nhắc lại khái niệm nền. Cách giải thích phụ thuộc mức độ chi tiết mà ta cần.\nĐiểm mấu chốt là phân biệt điều kiện đủ với biểu hiện bên ngoài.\nLiên hệ kiến thức này với phần thực hành kế tiếp.",
"HỌC LIỆU {t}\n• Mở rộng kiến thức: trường hợp thông thường và ngoại lệ.\n• Minh chứng: so sánh {a} và {b}.\n• Rút ra nguyên tắc: không khái quát vượt phạm vi quan sát.",
"Đọc trước chương {i}\nCó thể mô tả {t} bằng một quá trình gồm các giai đoạn nối tiếp nhau. Không nhất thiết mọi giai đoạn đều xảy ra giống nhau. Hãy chú ý cách định nghĩa được sử dụng trong ví dụ.\nCâu hỏi trao đổi trên lớp: giới hạn của cách diễn giải này là gì?"],
"form":[
"Xét yêu cầu liên quan {t}\nNgười gửi [_________________]\nNội dung bổ sung [_________________]\nMã xử lý {a}\nKý xác nhận bên nhận [_________________]",
"PHẦN DÀNH CHO ĐỐI TƯỢNG ĐĂNG KÝ\n□ Chuyển đổi   □ Bổ sung\nTên đối tượng: ...............\nNơi tiếp nhận: ...............\nCăn cứ yêu cầu {t}: ...............",
"Bản thông tin\nHọ và tên (viết in hoa): ................\nSố liên lạc: ................\nLý do làm thủ tục về {t}: ................\nNgười tiếp nhận ký: ................",
"Phiếu xác thực yêu cầu số {a}\nTổ chức chịu trách nhiệm: ____\nNgày nhận: ____\nĐã nộp minh chứng: □ Có □ Không\nChữ ký xác nhận: ____"],
"table":[
"Thời kỳ     Giá đầu  Giá cuối\n{i}             {a}        {b}\n{j}             {c}        {d}\n{k}             {d}        {a}\nKết quả {t}, đơn vị: phần trăm.",
"Phụ biểu {t}\nMã các điểm đo\tTrung vị\tKhoảng\n{i}\t{a}\t{b}\n{j}\t{c}\t{d}\n{k}\t{d}\t{c}",
"Tập dữ kiện đợt {i},đợt {j},đợt {k}\n{a},{b},{c}\n{b},{d},{a}\n{c},{a},{d}\n{d},{c},{b}",
"Chỉ tiêu về {t}\nMã / Mức thứ nhất / Mức thứ hai\n{i} / {a} / {b}\n{j} / {c} / {d}\n{k} / {b} / {d}\nGiá trị đã làm tròn."],
"prose":[
"Bài phóng sự về {t} bắt đầu sau một chuyến đi dài. Người dẫn đường đã giải thích khó khăn mà gia đình anh gặp phải. Câu nói ấy khiến cả nhóm dừng lại im lặng. Khoảng {a} ngày sau, chúng tôi quay trở lại để lắng nghe câu chuyện tiếp theo.",
"Cuộc tọa đàm địa phương về {t} có nhiều phần trình bày, trong đó một đại diện đặt câu hỏi về kết quả. Những người tham gia đưa ra ý kiến trái chiều và quyết định sẽ công bố bản tổng hợp. Buổi gặp kết thúc lúc mọi người chuẩn bị ra về.",
"Khi nhìn lại quá trình triển khai {t}, các thành viên cho biết đã phải giải quyết nhiều vấn đề cùng lúc. Một số người nhớ rằng mọi việc từng diễn ra thuận lợi hơn. Tuy nhiên, chưa có kết luận chính thức về nguyên nhân. Họ sẽ tiếp tục trao đổi trong {a} tuần.",
"Tôi từng đọc một tài liệu giới thiệu {t}, nhưng câu chuyện hôm nay làm tôi bất ngờ. Người đối diện nói rằng có nhiều cách hiểu khác nhau. Sau lần gặp đó, chúng tôi viết lại những điều đã nghe để lưu giữ. Không có ai tự nhận mình biết hết mọi việc."]
}
UNKNOWN=[
"Thiết bị {a} phản hồi mã lỗi phiên {b}. Tiến trình chuyển sang chế độ chờ.",
"Đặt lịch hẹn vào sáng ngày {i}; gửi xác nhận trước khi tới.",
"Lời nhắn: khóa cửa, gửi chìa khóa cho người trực và gọi khi đến nơi.",
"Bột gạo {a} gam. Thêm nước, đảo đều, hấp trong nồi đã làm nóng.",
"Ưu đãi: nhận quà theo mã {a}, số lượng giới hạn.",
"//// {a} @@@ {b} ... ? Không đọc được phần còn lại.",
"Ảnh ghi vết chữ {t}; phần trang bên cạnh bị mất.",
"CONFIG\nthread={a}\nport={b}\nstatus=retry"
]
def make_lockbox():
    rng=random.Random(127044); known=[]
    def v(t):
        d={k:rng.randrange(23,997) for k in "abcd"};d.update(t=t,i=rng.randrange(1,8),j=rng.randrange(8,16),k=rng.randrange(16,25));return d
    for label,pats in FORMS.items():
        for family,p in enumerate(pats):
            for t in TOPICS:
                for rep in range(10):
                    d=v(t)
                    # Vary neutral header independently. No metadata enters text except ordinary titles.
                    header=rng.choice(["","{t}\n","Tập ghi chép {a}\n","Tài liệu số {b}\n"]).format(**d)
                    x=header+p.format(**d)
                    known.append((label,x,f"lockbox/{label}/{family}/{t}"))
    known=list({r[1]:r for r in known}.values());rng.shuffle(known)
    ood=list(dict.fromkeys(p.format(**v(t)) for p in UNKNOWN for t in TOPICS for _ in range(3)))
    mixed=[]
    while len(mixed)<250:
        a,b=rng.sample(known,2)
        if a[0]!=b[0]:mixed.append(a[1]+"\n"+b[1])
    return known,ood,list(dict.fromkeys(mixed))
