# Hướng dẫn gán nhãn (bản 1.0)

Mục tiêu: hai người gán nhãn **độc lập** cùng 40 ảnh, sau đó đo xem hai người khớp nhau đến đâu.
Mỗi người làm riêng, **không xem kết quả của nhau** và không trao đổi trong lúc làm.

## 6 lớp

| Lớp | Gồm | Không gồm |
|---|---|---|
| `person` | Mọi người thật: đứng, ngồi, người lái xe, người ngồi sau xe | Người trên poster, tranh, màn hình, tượng |
| `bicycle` | Xe đạp, kể cả xe đang dựng | Xe máy điện có bàn đạp → `motorcycle` |
| `car` | Ô tô con, taxi, SUV, xe van chở người | Xe bán tải → `truck` |
| `motorcycle` | Xe máy, xe tay ga, xe máy điện | |
| `bus` | Xe buýt, xe khách | |
| `truck` | Xe tải, xe bán tải, xe container | |

## Quy tắc vẽ box

1. **Sát vật thể.** Box ôm sát phần nhìn thấy được, không chừa khoảng trống thừa.
2. **Bị che một phần:** chỉ vẽ phần nhìn thấy, không đoán phần bị che.
3. **Bị cắt ở mép ảnh:** box kéo đến sát mép ảnh.
4. **Vật thể nhỏ hoặc ở xa:** vẫn gán nếu bạn nhận ra được đó là lớp nào. Phóng to (zoom) để kiểm tra.
5. **Đám đông:** gán từng người nếu phân biệt được từng người.
6. **Người đi xe:** gán cả hai, một box `person` và một box cho xe.
7. **Không chắc là lớp nào:** chọn lớp gần đúng nhất và ghi số ảnh vào file ghi chú. Đừng bỏ qua.

## Sau khi làm xong

Ghi lại tổng thời gian bạn đã làm (phút). Con số này sẽ được đưa vào báo cáo.
