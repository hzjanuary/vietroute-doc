"""New independently authored synthetic holdout, never used for fitting or tuning.

This module intentionally imports no sklearn/model code. Freeze this file before
evaluating. Topics and document grammar families differ from all pilot splits.
"""
import random

TOPICS = ["đa dạng sinh học", "năng lượng mặt trời", "quang hợp", "phương tiện công cộng",
          "tái chế nhựa", "chăm sóc sức khỏe", "mạng lưới cấp nước", "công nghệ cảm biến"]
TEMPLATES = {
    "exam": [
        "Đợt khảo sát năng lực số {a}\nVấn đề: {t}\nYêu cầu thí sinh thực hiện những nhiệm vụ sau.\n(i) So sánh phương án {b} với phương án {c}.\n(ii) Nêu căn cứ cho quyết định của em.\nHết giờ nộp bài.",
        "BÀI LÀM CÁ NHÂN\n{i}. Với {t}, điều nào sau đây không phù hợp?\n• Phương án {a}\n• Phương án {b}\n• Phương án {c}\n• Phương án {d}\n{i} + 1. Trình bày lời giải.",
        "Đề số {a}\nPhần trắc nghiệm. Đọc dữ kiện về {t}. Nếu giá trị từ {b} tăng tới {c}, lựa chọn nào phản ánh mức thay đổi?\nA- {a}; B- {b}; C- {c}; D- {d}.\nPhần tự luận: chứng minh nhận định.",
        "Phiếu khảo sát cuối học kỳ\nThí sinh chỉ ghi đáp số.\n{i}. Cho hai quan sát về {t}. Xác định đại lượng biết tổng bằng {a}.\n{j}. Đề xuất cách kiểm tra giả thuyết.\nBài làm: ..................................."
    ],
    "answer_key": [
        "Tài liệu chỉ dành cho cán bộ chấm\nBài về {t}\n{i}. Chấp nhận cả hai cách: {a} hoặc {b}, tối đa 2đ.\n{j}. Lập luận thiếu dẫn chứng: trừ 0,5đ.\nCộng các mục rồi làm tròn.",
        "Kết quả chuẩn mã {a}\nMã câu    Lựa chọn\n{i}              C\n{j}              B\n{k}              A\nNếu thí sinh dùng ký hiệu khác, đối chiếu thứ tự tương ứng.",
        "ĐÁNH GIÁ BÀI LÀM: {t}\nPhần một: {i} đúng, {j} sai.\nPhần hai: nhận được giá trị {a}.\nSai bước cuối nhưng đúng phương pháp vẫn được điểm thành phần.",
        "Đáp số của đề {a}\n{i}. Chọn phương án III.\n{j}. {b} đơn vị.\n{k}. Kết luận về {t} phải có đủ hai luận cứ.\nMức tối đa {c}."
    ],
    "lecture": [
        "Bài đọc trước giờ lên lớp\n{t}\nKhung kiến thức: một hệ thống có các bộ phận tương tác với nhau. Mối liên hệ giữa các bộ phận tạo ra tính chất mới. Chẳng hạn khi yếu tố đầu vào bằng {a}, kết quả còn tùy điều kiện môi trường.\nGhi chú câu hỏi để trao đổi với giảng viên.",
        "Buổi {i} | Tài liệu giảng dạy\nGiới thiệu {t}\nTrước hết ta xét một trường hợp đơn giản. Tiếp theo mở rộng kết quả sang trường hợp tổng quát.\nMinh chứng: phép tính {a} / {b} là minh họa, không phải quy luật đúng trong mọi tình huống.\nKiến thức cần nắm ở cuối buổi: nhận diện phạm vi áp dụng.",
        "Đọc thêm về {t}\nÝ niệm nền tảng\nMột cách hiểu thường gặp là cho rằng mọi trường hợp đều giống nhau. Tuy nhiên, bài học hôm nay cho thấy cần xét bối cảnh.\nLiên hệ với chủ đề vừa học ở buổi {i}.\nNội dung chuẩn bị cho tiết kế tiếp: giải thích bằng sơ đồ.",
        "Tờ trình chiếu số {a}\n{t}\n• Khởi động: nhắc lại kiến thức đã biết.\n• Xây dựng khái niệm mới bằng ví dụ.\n• Luyện tập theo nhóm và sửa hiểu lầm.\n• Hệ thống hóa các bước đã học."
    ],
    "form": [
        "BẢN ĐỀ NGHỊ XỬ LÝ {t}\nSố tiếp nhận {a}\nTổ chức đề nghị: __________________\nNgười phụ trách: __________________\nKết quả cần nhận: __________________\nChữ ký người đề nghị / ngày ký: __________________",
        "PHIẾU XÁC NHẬN\nHạng mục {t}\n[ ] Đủ hồ sơ   [ ] Cần bổ sung\nTên cơ quan (ghi rõ): ......................\nThời hạn mong muốn: ......................\nĐại diện ký và ghi rõ họ tên.",
        "Mã chứng từ {a}\nNội dung đăng ký liên quan {t}\nTên người kê khai|                 \nNăm sinh|                 \nLiên hệ|                 \nCam kết chịu trách nhiệm về thông tin vừa khai.",
        "Yêu cầu cấp lại\n□ Cá nhân  □ Tổ chức\nChủ đề: {t}\nMã định danh: .......\nLý do yêu cầu: .......\nPhần dành cho bộ phận tiếp nhận: ......."
    ],
    "table": [
        "Phụ lục số liệu {t}\nKhu vực     Tuần trước     Tuần này     Chênh lệch\nBắc         {a}             {b}          {c}\nNam         {d}             {c}          {b}\nĐông        {b}             {a}          {d}\nĐơn vị: nghìn",
        "Chỉ số liên quan {t}\nĐợt 1 / Đợt 2 / Đợt 3\n{a} / {b} / {c}\n{c} / {a} / {d}\n{d} / {b} / {a}\n{b} / {d} / {c}",
        "{t} — thống kê theo nhóm\nNhóm\tMẫu\tMin\tMax\nNhóm {i}\t{a}\t{b}\t{c}\nNhóm {j}\t{d}\t{a}\t{b}\nNhóm {k}\t{c}\t{d}\t{a}",
        "Mục đo,Đơn vị,Giá trị ban đầu,Giá trị sau cùng\n{t},m2,{a},{b}\nNhóm đối chiếu,m2,{c},{d}\nTổng,m2,{b},{c}"
    ],
    "prose": [
        "Từ khi câu chuyện về {t} xuất hiện, những người trong khu phố thường gặp nhau để trao đổi. Có người không đồng ý với nhận xét đầu tiên, có người chỉ muốn tìm hiểu thêm. Cuộc họp sau {a} ngày đã giúp họ hiểu nhau hơn. Không phải mọi vấn đề đều được giải quyết ngay.",
        "Tôi đã đi qua nơi đó không biết bao nhiêu lần, vậy mà chưa lần nào nghe người bán hàng kể về {t}. Hôm ấy chúng tôi đứng dưới mái hiên, chờ cho cơn mưa tạnh. Khoảng {a} phút sau, người bạn cũ đến đón tôi.",
        "Trong chuyến khảo sát {t}, nhóm ghi nhận nhiều trường hợp khác nhau. Điều làm chúng tôi bất ngờ không phải số lượng {a}, mà là cách người tham gia tự giải thích những gì đã quan sát. Báo cáo này mô tả bối cảnh và các ý kiến, chưa đưa ra kết luận cuối cùng.",
        "Bản tin: cộng đồng địa phương vừa tổ chức buổi trao đổi về {t}. Đại diện nhiều nhóm cùng chia sẻ câu chuyện của mình. Sau phần trình bày, một số người tình nguyện nhận nhiệm vụ liên hệ với các đơn vị. Chương trình thu hút khoảng {a} người."
    ]
}
# Unknowns include distinct repository logs, recipe, advertising, noise,
# and short snippets. No examples copied from prior OOD sets.
UNKNOWN_TEMPLATES = (
    "Thông tin hệ thống\n[WARN] tiến trình {a} dừng không rõ nguyên nhân.\n[INFO] mã {b} đang khởi động lại.\n[DEBUG] kết nối chưa hoàn tất.",
    "Nhật ký vận hành: {a}:{b} - đã nhận tín hiệu\n{c}:{d} - bộ điều phối chờ\nKhông có yêu cầu xử lý thêm.",
    "Cách làm bánh: rây {a} gam bột, hòa với nước ấm, nhào nhẹ, để nghỉ rồi đem hấp.",
    "Khuyến mãi trong tuần! Mua gói {a} nhận thêm ưu đãi {b}. Điều kiện xem tại quầy.",
    "Mã định tuyến XYZ-{a}-{b}\n@@@ ?? / / ##\n... {c} ...",
    "Một dòng ghi chú chưa rõ nghĩa về {t}; phần còn lại không đọc được."
)

def make_blind():
    rng=random.Random(703021)
    known=[]
    for label, templates in TEMPLATES.items():
        for family, template in enumerate(templates):
            for topic in TOPICS:
                for _ in range(5):
                    v={c:rng.randrange(23,998) for c in "abcd"};v.update(t=topic,i=rng.randrange(1,8),j=rng.randrange(8,16),k=rng.randrange(16,25))
                    known.append((label,template.format(**v),f"blind/{label}/{family}/{topic}"))
    known=list({r[1]:r for r in known}.values())
    rng.shuffle(known)
    unknown=[]
    for family,t in enumerate(UNKNOWN_TEMPLATES):
        for topic in TOPICS:
            for _ in range(2):
                v={c:rng.randrange(23,998) for c in "abcd"};v["t"]=topic
                unknown.append(t.format(**v))
    mixed=[]
    while len(mixed)<120:
        a,b=rng.sample(known,2)
        if a[0]!=b[0]:
            mixed.append(a[1]+"\n"+b[1])
    return known,list(dict.fromkeys(unknown)),list(dict.fromkeys(mixed))
