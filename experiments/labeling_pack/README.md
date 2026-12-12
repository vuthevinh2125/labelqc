# Gói gán nhãn: hai người, 40 ảnh

40 ảnh lấy từ COCO128 (ảnh COCO, giấy phép CC BY 4.0), có người và phương tiện giao thông.
Mỗi người mất khoảng 30–45 phút.

## Trong gói

- `images/`: 40 ảnh cần gán nhãn
- `labeling_config.xml`: cấu hình giao diện Label Studio (6 lớp)
- `GUIDELINE.md`: quy tắc gán nhãn, **đọc trước khi bắt đầu**
- `coco_reference.json`: nhãn gốc của COCO cho 40 ảnh này. **Đừng mở file này trước khi làm xong**, nếu không kết quả sẽ không còn khách quan.

## Các bước (mỗi người làm trên máy của mình)

1. Cài và mở Label Studio (cần Python):
   ```powershell
   pip install label-studio
   label-studio start
   ```
   Trình duyệt mở `http://localhost:8080`. Tạo tài khoản (chỉ lưu trên máy bạn).
2. **Create Project**, đặt tên, ví dụ `labelqc-A` hoặc `labelqc-B`.
3. Tab **Data Import**: kéo thả toàn bộ 40 ảnh trong thư mục `images/`.
4. Tab **Labeling Setup** → **Custom template** → **Code**: xoá nội dung có sẵn, dán toàn bộ nội dung file `labeling_config.xml`, rồi bấm **Save**.
5. Bấm **Label All Tasks** và gán nhãn theo `GUIDELINE.md`. Mỗi ảnh xong bấm **Submit**.
   Phím tắt: số `1`–`6` để chọn lớp, rồi kéo chuột để vẽ box.
6. Xong cả 40 ảnh: **Export** → chọn **COCO** → tải file zip về. Trong zip có file `result.json`.
7. Đổi tên `result.json` thành `A.json` (người thứ nhất) hoặc `B.json` (người thứ hai).

Gửi lại hai file `A.json`, `B.json` và thời gian mỗi người đã làm.

## Phân tích (sẽ chạy sau)

```bash
python experiments/two_annotators.py labeling_pack/coco_reference.json A.json B.json
```

Kết quả gồm A so với B (độ đồng thuận giữa hai người), và từng người so với nhãn gốc của COCO.
