"""Additional matched-function contrasts, plus source-separated unrelated OOD families."""
import random

TOPICS={
"train":["pin lưu trữ","bảo quản nông sản","thiết bị đo","cầu treo","đường ống","tưới nhỏ giọt","xử lý nước thải","máy nén khí","theo dõi cây trồng","du lịch cộng đồng","nhiệt năng","chăn nuôi thủy sản"],
"validation":["vật liệu cách nhiệt","thu gom dầu thải","đồng hồ điện tử","làm lạnh","vườn ươm","an toàn lao động"]
}
SHARED=[
"Phiếu số {a} — chủ đề {t}\n{i}. Nội dung: {first}   ________\n{j}. Nội dung: {second}   ________\n□ {option1}   □ {option2}",
"Tài liệu {a} / {t}\nA. {first}: [             ]\nB. {second}: [             ]\nChọn một mục: □ {option1} □ {option2}",
"Trang {i} — {t}\nPhần {j}: {first} ................\nPhần {k}: {second} ................\n□ {option1} □ {option2}",
"Mục theo dõi {t}\nMã {a}\n{first}: __________\n{second}: __________\nĐánh dấu: □ {option1} □ {option2}",
]
# Matched header/boxes/blanks, with intent-bearing phrases as the only systematic distinction.
PAIR={
"train":[
(("Tính đại lượng còn lại","Nêu cơ sở của phép tính","Nhận định đúng","Nhận định sai"),("Tên người tiếp nhận","Mã liên hệ của người đăng ký","Đã nhận","Chưa nhận")),
(("Giải thích hiện tượng","Đề xuất cách kiểm tra giả thuyết","Phương án một","Phương án hai"),("Mục đích của hồ sơ","Nơi gửi kết quả","Cấp mới","Điều chỉnh")),
(("So sánh hai nhận định","Chọn luận cứ phù hợp","Đúng","Sai"),("Khai tên đơn vị","Ghi địa chỉ hiện tại","Cá nhân","Tổ chức")),
(("Tính kết quả từ dữ kiện đã cho","Trình bày cách suy luận","Đáp án A","Đáp án B"),("Điền họ và tên","Ghi ngày nộp giấy","Đăng ký","Hủy")),
(("Chỉ ra nguyên nhân","Nêu kết quả khi điều kiện thay đổi","Phương án 1","Phương án 2"),("Ghi người phụ trách","Khai số định danh","Đồng ý","Không đồng ý")),
(("Đọc tình huống và tìm giá trị cần xác định","Giải thích lựa chọn","Đúng","Sai"),("Đề nghị cung cấp thông tin liên hệ","Xác nhận thời điểm nhận","Đã bổ sung","Thiếu")),
(("Phân tích đoạn tư liệu","Viết kết luận dựa vào dẫn chứng","Chọn I","Chọn II"),("Ghi đại diện tổ chức","Ký xác nhận hồ sơ","Tiếp nhận","Trả lại")),
(("Tìm x biết tổng bằng {b}","Chứng minh kết quả tìm được","Giá trị {c}","Giá trị {d}"),("Tên khách hàng","Số điện thoại liên hệ","Đã đăng ký","Chưa đăng ký")),
(("Nêu hai đặc điểm cần phân biệt","Lý giải mối liên hệ","Đúng","Sai"),("Lý do yêu cầu cập nhật","Ngày xác thực thông tin","Cấp lại","Thay đổi")),
(("Xác định giả thiết của bài toán","Giải bài và ghi đơn vị","Mục A","Mục B"),("Số giấy tờ người nộp","Địa chỉ nhận văn bản","Bản chính","Bản sao")),
],
"validation":[
(("Đưa ra đáp số hợp lý","Chứng minh bằng thông tin trong đề","Lựa chọn thứ nhất","Lựa chọn thứ hai"),("Viết rõ địa chỉ cư trú","Điền thông tin đại diện","Nộp trực tiếp","Nộp trực tuyến")),
(("Sử dụng dữ kiện để trả lời","Nêu lập luận dẫn đến kết quả","Đúng","Sai"),("Kê khai thời hạn cần xử lý","Ghi nơi nhận lại hồ sơ","Đã kiểm tra","Chờ kiểm tra")),
(("Đọc nhận định và giải bài","Làm rõ điều kiện cần thiết","Phương án thứ nhất","Phương án thứ hai"),("Khai người có trách nhiệm","Xác nhận lý do đề nghị","Bổ sung","Giữ nguyên")),
]
}
OOD={
"train":[
"Nhắc việc: mang thẻ vào phòng lúc {a} giờ.",
"Xin chào, bạn có nhận được tin nhắn này không? Gọi lại giúp mình.",
"Mã xác nhận {a}{b}. Không cung cấp cho người khác.",
"git status\nerror: pathspec {a} did not match\nexit code {b}",
"ping 10.0.0.{a}\nreply time={b}ms\nretry={c}",
"Thêm {a} g bột vào tô, trộn đều, hấp trong {b} phút.",
"Gói dịch vụ giảm {a}% trong tuần, bấm để mua ngay.",
"Chưa đủ phần giấy về {t}; đoạn tiếp theo bị mất.",
"Vui lòng đợi trong khi xử lý thanh toán.",
"### {a} /// {b} ??? @@@ {c}",
"Cảm ơn bạn đã xem, theo dõi để nhận video tiếp theo.",
"Thời tiết: trời nhiều mây, gió nhẹ. Nhiệt độ {a} độ.",
"Thông báo ứng dụng: cập nhật đã sẵn sàng phiên bản {a}.",
"Tìm quán gần đây mở cửa tới {a} giờ.",
"Đang nghe nhạc, bài số {a}.",
"Đường dẫn /home/user/cache/{a}.jpg\nsize {b} KiB",
"Trạng thái vận chuyển: đơn {a} đã rời kho.",
"Bài đăng ngắn: {t} có vẻ thú vị! Ai biết thêm không?",
"Đặt món: {a} phần cơm, không hành, mang về.",
"Thông báo máy: ổ đĩa đầy, dọn {a} MB.",
],
"validation":[
"Phiên xác thực hết hạn, đăng nhập lại để tiếp tục.",
"Nhật ký dịch vụ: request {a}, upstream timeout.",
"Tôi về muộn một chút, đừng đợi cơm nhé.",
"Tin nhắn tự động: mã giao dịch {a}, xử lý thành công.",
"Vụn chữ còn đọc được: {t} ... {a} ...",
"Giảm giá thành viên hôm nay {b}%, xem điều kiện tại ứng dụng.",
"Đun nước với gia vị, sau đó tắt bếp.",
"CPU={a}% memory={b}% disk={c}MB",
]
}
def vals(r,t):
    v={x:r.randrange(21,997) for x in "abcd"};v.update(t=t,i=r.randrange(1,8),j=r.randrange(8,16),k=r.randrange(16,25));return v
def contrasts(split):
    rng=random.Random({"train":51615,"validation":73109}[split]);rows=[]
    # Validation shares only abstract field counts; new layouts and phrase pairs.
    formats=SHARED if split=="train" else [
"Phiên ghi nhận {t} ({a})\n{first} [                  ]\n{second} [                  ]\n□ {option1}   □ {option2}",
"Khung {i} / {t}\n{first} ..............\n{second} ..............\nĐánh dấu □ {option1} □ {option2}"]
    for f,fmt in enumerate(formats):
        for k,pair in enumerate(PAIR[split]):
            for topic in TOPICS[split]:
                for _ in range(3 if split=="train" else 5):
                    v=vals(rng,topic)
                    for label,words in zip(("exam","form"),pair):
                        d=dict(v);d.update(dict(zip(("first","second","option1","option2"),[w.format(**v) for w in words])))
                        rows.append((label,fmt.format(**d),f"{split}/matched/{f}/{k}/{topic}"))
    rows=list({r[1]:r for r in rows}.values());rng.shuffle(rows);return rows
def extra_ood(split):
    r=random.Random(62821 if split=="train" else 83823)
    return list(dict.fromkeys(p.format(**vals(r,t)) for p in OOD[split] for t in TOPICS[split] for _ in range(3)))
