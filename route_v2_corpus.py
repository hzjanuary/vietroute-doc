"""Original synthetic Vietnamese document generator, separated train/validation authorship.

Topics cross every class; neutral titles and distractor mentions also cross classes.
Document function, rather than topic or isolated keywords, defines the classes.
No disclosed lockbox or private document data is used for training.
"""
import random
import itertools

LABELS=("exam","answer_key","lecture","form","table","prose")
TOPICS={
"train":["trồng nấm","di cư","kinh tế tuần hoàn","nuôi ong","động cơ","địa chất","giao thông đường thủy","nhiên liệu","y tế cộng đồng","máy bơm","cầu đường","phòng cháy"],
"validation":["đánh bắt ven bờ","gốm sứ","đo áp suất","điều hòa không khí","quản lý rác","cải thiện đất trồng"]}
# Each bank provides functionally distinct clause pairs across six labels.
# Neutral heading, topic, numbers and filler are crossed to discourage shortcuts.
BANK={
"exam":[
("Hãy xác định điều kiện cần thiết của {t}.","Trình bày kết quả vào chỗ trống; không ghi lời giải vào đề."),
("Điều nào không đúng về {t}?","Chọn một trong bốn phương án: A. {a}; B. {b}; C. {c}; D. {d}."),
("Đọc đoạn tư liệu về {t}. Nêu hai nhận định có cơ sở.","Giải thích vì sao em chọn phương án đó."),
("Cho giá trị ban đầu là {a}, tăng đến {b}. Tính mức tăng.","Thí sinh tự trình bày cách tính và ghi đơn vị."),
("Phân biệt hai trường hợp dưới đây.","Trường hợp 1: {a}. Trường hợp 2: {b}. Viết kết luận về {t}."),
("Hoàn thành bảng sau bằng đáp số thích hợp.","Các dữ kiện {a}, {b}, {c} chỉ dùng để làm bài."),
("Đề xuất một thí nghiệm kiểm tra {t}.","Nêu biến cần thay đổi và cách thu kết quả."),
("Câu {i}: nhận định về {t} đúng hay sai?","Khoanh tròn lựa chọn và giải thích."),
("Từ tài liệu {a}, hãy viết đoạn lập luận về {t}.","Chỉ chọn những dẫn chứng phù hợp."),
("Bài {i}. So sánh phương án {a} và {b}.","Hãy chỉ ra phương án có lợi hơn trong điều kiện đã nêu.")],
"answer_key":[
("Đáp số câu {i} là {a}.","Chấp nhận cách diễn đạt khác nếu kết luận tương đương."),
("Phần {i}: chọn B; phần {j}: chọn D.","Các phương án còn lại không được tính điểm."),
("Nội dung {t}: nêu đủ hai ý mới đạt điểm tối đa.","Thiếu ví dụ: trừ một phần số điểm đã phân bổ."),
("Kết quả chuẩn là {a}; sai đơn vị trừ {b} điểm.","Nếu phương pháp đúng nhưng số cuối sai, ghi nhận điểm thành phần."),
("Bài {i} có lời giải như sau: lấy {a} trừ {b}.","Cần kiểm tra phép biến đổi trước khi cộng điểm."),
("Chấp nhận cả cách 1 lẫn cách 2 về {t}.","Mỗi ý đúng được {a} điểm; không cộng vượt mức quy định."),
("Bảng đối chiếu lựa chọn: {i}-A; {j}-C; {k}-B.","Chỉ chấm theo mã đề này."),
("Mục {i}, đạt: nêu đúng nguyên nhân. Mục {j}, đạt: lập luận rõ ràng.","Tổng kết theo thang đánh giá của {t}."),
("Đáp án tự luận: trước hết xác định {a}, sau đó tính {b}.","Kết quả cuối cùng không bắt buộc trùng cách trình bày của mẫu."),
("Câu hỏi về {t}: nhận định thứ nhất đúng, thứ hai sai.","Không yêu cầu học sinh dùng cùng thuật ngữ với bản chấm.")],
"lecture":[
("Trong chủ đề {t}, hai khái niệm này cần được phân biệt.","Ví dụ minh họa {a} cho thấy cách vận dụng nguyên lý vào thực tế."),
("Mục tiêu học tập: mô tả đặc điểm của {t}.","Sau khi đọc định nghĩa, người học có thể giải thích hiện tượng bằng sơ đồ."),
("Trước hết xem xét trường hợp đơn giản, sau đó mở rộng.","Trong bài học tiếp theo, ta áp dụng cùng nguyên tắc cho một hệ thống khác."),
("Khái niệm trung tâm của {t} liên quan đến điều kiện và kết quả.","Lưu ý rằng ví dụ {a} chỉ minh họa, không phải quy luật phổ quát."),
("Khi nghiên cứu {t}, thường có hai cách tiếp cận.","Giảng viên dùng ví dụ để giải thích khác biệt giữa hai phương pháp."),
("Kiến thức cần nhớ: một đại lượng thay đổi theo điều kiện.","Thực hành theo nhóm, sau đó rút ra điểm chung từ kết quả."),
("Học liệu về {t} gồm các nguyên tắc và ví dụ áp dụng.","Đọc lại phần lý thuyết trước khi chuyển sang bài luyện tập."),
("Tổng kết buổi học: phân biệt các thành phần của {t}.","Người học ghi lại mối quan hệ giữa các thành phần."),
("Phần minh họa trình bày quá trình từ {a} đến {b}.","Cần hiểu cơ chế thay vì ghi nhớ đáp số."),
("Ở tiết {i}, ta khảo sát {t} bằng mô hình đơn giản.","Từ đó giải thích giới hạn của mô hình và ứng dụng.")],
"form":[
("Người đề nghị: __________","Nơi cư trú: __________\nXác nhận người khai: __________"),
("Họ tên người nộp [                ]","Mã hồ sơ [                ]\nNgày ký [                ]"),
("Mục đích sử dụng {t}: ............","□ Cấp mới   □ Thay đổi\nĐại diện ký tên: ............"),
("Số tiếp nhận: {a}\nThông tin liên hệ: ............","Bộ phận xử lý điền kết quả: ............"),
("Tên đơn vị |                |","Địa chỉ |                |\nNgười chịu trách nhiệm |                |"),
("Đề nghị về {t}\nHọ và tên: ____","Điện thoại: ____\n□ Đồng ý □ Không đồng ý"),
("Nội dung cần xác nhận: ____","Ngày hoàn thành: ____\nChữ ký: ____"),
("Phần do người sử dụng tự khai","Thông tin người nhận: ........\nKèm tài liệu: □ Có □ Không"),
("Mã khách hàng {a}\nNơi làm việc: [       ]","Yêu cầu bổ sung: [       ]\nNgười kiểm tra: [       ]"),
("Lý do điều chỉnh {t}: __________","Ngày lập: ___ / ___ / ___\nHọ tên người đại diện: __________")],
"table":[
("Danh mục {t}\nMục | Số lượng | Đơn vị","{i} | {a} | kg\n{j} | {b} | kg\n{k} | {c} | kg"),
("Kỳ\tMức đầu\tMức cuối","{i}\t{a}\t{b}\n{j}\t{c}\t{d}\n{k}\t{b}\t{d}"),
("Theo dõi {t}\nĐơn vị;Tháng một;Tháng hai","Nhóm {i};{a};{b}\nNhóm {j};{c};{d}"),
("Số liệu phân tổ: {t}","{a}     {b}     {c}\n{b}     {d}     {a}\n{c}     {a}     {d}"),
("STT,Chỉ số,Tỷ lệ","{i},{a},{b}%\n{j},{c},{d}%\n{k},{b},{c}%"),
("Kết quả theo vùng  {t}","Bắc      {a}      {b}\nNam      {c}      {d}\nTổng     {d}      {c}"),
("Mã mẫu\tĐộ dài\tKhối lượng","A{i}\t{a}\t{b}\nB{j}\t{c}\t{d}\nC{k}\t{d}\t{a}"),
("Giá trị {t} qua ba đợt","Đợt {i} | {a} | {b}\nĐợt {j} | {c} | {d}\nĐợt {k} | {b} | {c}"),
("Số dòng {a}\nMã/Mức/Chỉ tiêu","{i}/{a}/{b}\n{j}/{b}/{c}\n{k}/{d}/{a}"),
("Mốc quan sát  Thay đổi  Kết quả","{i}  {a}  {b}\n{j}  {c}  {d}\n{k}  {b}  {a}")],
"prose":[
("Mọi người trong khu vực vừa có cuộc trao đổi về {t}.","Sau khi nghe chia sẻ từ nhiều phía, họ thống nhất sẽ gặp thêm vào tháng sau."),
("Câu chuyện {t} bắt đầu khi tôi tới một nơi xa lạ.","Người bạn kể rằng mọi thứ đã thay đổi kể từ {a} ngày trước."),
("Hôm ấy, trời vẫn còn sáng khi chúng tôi đi qua làng.","Chủ đề {t} được nhắc trong cuộc trò chuyện, rồi mọi người lại tiếp tục công việc."),
("Bản tin địa phương ghi nhận một thay đổi liên quan {t}.","Nhóm phóng viên đã gặp {a} người để tìm hiểu những cách nhìn khác nhau."),
("Từ cuộc gặp đầu tiên, tôi nhớ nhất là vẻ mặt của người đối diện.","Họ giải thích rằng {t} ảnh hưởng trực tiếp đến đời sống của họ."),
("Những ngày qua, các thành viên bàn luận về {t}.","Không ai chắc kết quả sẽ ra sao, tuy nhiên họ vẫn cố gắng tìm tiếng nói chung."),
("Một nhóm khách đã tới thăm địa điểm từ sáng sớm.","Họ dành {a} phút để nghe hướng dẫn rồi chia sẻ cảm nhận về {t}."),
("Khi triển khai kế hoạch về {t}, đơn vị gặp vài khó khăn.","Sau khi thảo luận, các bên quyết định chờ thêm thông tin."),
("Hôm qua, người dân chứng kiến một tình huống bất thường.","Có người nghĩ chuyện đó liên quan tới {t}; người khác cho rằng chỉ là ngẫu nhiên."),
("Tài liệu ghi lại các ý kiến tại buổi gặp về {t}.","Một số ý kiến được ghi nhận, nhưng báo cáo chưa đưa ra quyết định cuối cùng.")]
}
# Validation styles are independently authored, never drawn from train clauses.
VALID={
"exam":["Mã nhiệm vụ {a}\nHọc viên quyết định phương án thích hợp cho {t}.\n(a) {a} (b) {b} (c) {c}\nLý giải lựa chọn bằng dữ kiện đã cho.",
"Đọc tình huống {t}. Nếu điều kiện ban đầu thay đổi, kết quả sẽ thế nào?\nYêu cầu nêu ba luận cứ; tự viết đáp số.",
"Tại sao {t} có thể thay đổi trong các hoàn cảnh?\nBài {i}: phân tích. Bài {j}: so sánh.\nKhông sử dụng tài liệu hỗ trợ."],
"answer_key":["Hồ sơ đối chiếu: {t}\nPhần {i} được công nhận nếu học viên chọn mục thứ hai.\nĐiểm phần còn lại tùy độ đầy đủ của lập luận.",
"Phương án chính thức của mã {a}: {i} — III; {j} — I.\nBản trả lời dùng ký hiệu tương đương vẫn được đánh giá đúng.",
"Nguyên tắc đánh giá bài viết về {t}: nếu đủ hai luận cứ thì đạt; nếu thiếu một ý thì giảm mức.\nTổng phần này không vượt {b} điểm."],
"lecture":["Tập tài liệu theo chuyên đề {t}\nTrọng tâm của buổi: hình thành cách giải thích bằng sơ đồ.\nGiảng giải ví dụ {a}, lưu ý giả định khi áp dụng.",
"Tiết học về {t}: liên hệ nguyên tắc với trường hợp cụ thể.\nCác em cần hiểu sự thay đổi trong bối cảnh khác nhau trước khi bắt đầu phần thực hành.",
"Chương {i}. Từ một nhận định đơn giản, xây dựng khái niệm tổng quát.\nKhi học về {t}, cần phân biệt giải thích với mô tả hiện tượng."],
"form":["Yêu cầu cập nhật {t}\n□ Đăng ký □ Hủy bỏ\nNgười liên hệ (ghi rõ): ................\nNgười tiếp nhận: ................",
"Mã {a}\nThông tin cần cung cấp: [             ]\nTên cơ quan: [             ]\nNgày xác nhận: [             ]",
"Văn bản kê khai {t}\nNội dung lựa chọn: ........\nĐịa chỉ nhận kết quả: ........\nKý và ghi rõ họ tên: ........"],
"table":["Số liệu mô tả {t}\nTổ  Mốc 1  Mốc 2\n{i}     {a}    {b}\n{j}     {c}    {d}\n{k}     {b}    {a}",
"Tổng hợp\nĐợt;Lượng;Mức\n{i};{c};{a}\n{j};{d};{b}\n{k};{b};{c}",
"{t}\nQuan sát\tGiá trị\tBiên\n{i}\t{a}\t{b}\n{j}\t{b}\t{c}"],
"prose":["Hôm nay chúng tôi theo chân một nhóm người đang làm việc về {t}. Họ kể lại quá trình kéo dài {a} ngày và những vấn đề chưa tìm ra lời giải.",
"Sau buổi gặp ở địa phương, nhóm thảo luận trao đổi thêm về {t}. Có người đã chuẩn bị ý kiến từ trước, cũng có người mới biết thông tin lần đầu.",
"Những người có mặt nhìn nhận sự việc theo cách khác nhau. Chuyện {t} trở thành chủ đề chính của cuộc trò chuyện, kéo dài tới khi trời tối."]
}
NEUTRAL=["{t}","Tài liệu {a}: {t}","Nội dung {t} — số {a}","Trang {i} / {j}",""]
DISTRACTORS=["","Ghi chú: có kèm bảng ở tài liệu khác.","Tài liệu tham khảo đề và đáp án được lưu riêng.","Bản ghi liên quan bài giảng, biểu mẫu và báo cáo.","Mục {i}; số liệu {a}.","Tên mục: {t}."]
UNKNOWN={
"train":["Mã thiết bị {a}: trạng thái kết nối lỗi.","Giao hàng tại địa điểm đã xác nhận, hẹn {a} phút.","Cắt nguyên liệu thành miếng, trộn rồi đặt vào lò.","+++ {a} ! {b} ??","Lịch hẹn: thứ {i}, giờ {j}.","Tệp cấu hình \nport={a}\nretry={b}","Bản trích chưa đủ nội dung về {t}."],
"validation":["Bảo trì phiên {a}; đang thử kết nối lại.","Mời xem khuyến mãi tại cửa hàng, mã {a}.","Chỉ còn một đoạn không đọc đủ: {t}.","Nhật ký phiên\nstart={a}\nstop={b}","Đặt món trước giờ trưa để nhận hàng."]
}
def values(rng,topic):
    v={x:rng.randrange(17,995) for x in "abcd"}
    v.update(t=topic,i=rng.randrange(1,8),j=rng.randrange(8,16),k=rng.randrange(16,25))
    return v
def corpus(split):
    rng=random.Random({"train":8911,"validation":9083}[split]); out=[]
    for label in LABELS:
        patterns=BANK[label] if split=="train" else VALID[label]
        for family,p in enumerate(patterns):
            for topic in TOPICS[split]:
                for rep in range(8 if split=="train" else 12):
                    v=values(rng,topic)
                    h=rng.choice(NEUTRAL).format(**v)
                    f=rng.choice(DISTRACTORS).format(**v)
                    body="\n".join(x.format(**v) for x in p) if split=="train" else p.format(**v)
                    # Neutral styles crossed uniformly across labels, not label-exclusive.
                    text="\n".join(x for x in [h,body,f] if x)
                    out.append((label,text,f"{split}/{label}/{family}/{topic}"))
    out=list({r[1]:r for r in out}.values());rng.shuffle(out);return out
def open_set(split,known):
    rng=random.Random({"train":9481,"validation":9307}[split])
    out=[]
    for family,t in enumerate(UNKNOWN[split]):
        for topic in TOPICS[split]:
            for _ in range(10 if split=="train" else 6):
                out.append((t.format(**values(rng,topic)),"other"))
    target=1500 if split=="train" else 400
    while len(out)<target:
        a,b=rng.sample(known,2)
        if a[0]!=b[0]:
            out.append((a[1]+"\n"+b[1],"mixed"))
    # Deduplicate. Unknown label is independent of class topic.
    return list(dict.fromkeys(out))
