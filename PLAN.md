# Kế Hoạch Tiếp Theo Cho ComfyUI-Trellis2-GGUF

Tình trạng hiện tại: custom node đã load được, import local chạy ổn, và bộ resolver/downloader đã tải được asset thật từ Hugging Face. Phần còn thiếu là đưa MVP này tiến tới luồng Trellis2 thực sự chạy trong ComfyUI, rồi mới mở rộng sang sinh mesh/texture đầy đủ.

## Mục tiêu

Biến node hiện tại từ bundle resolver/downloader thành một pipeline ComfyUI có thể nạp model, chạy được tác vụ Trellis2 thực tế, và tạo đầu ra có giá trị cho người dùng.

## Tasks

- [ ] Task 1: Xác nhận node khởi động trong ComfyUI thật → Verify: ComfyUI nhận extension, node xuất hiện trong danh sách, và không còn lỗi import khi mở UI.
- [ ] Task 2: Chuẩn hoá bộ asset bắt buộc cho từng stage → Verify: danh sách file cần thiết cho `shape`, `texture`, `full` được chốt và tải được từng file nhỏ từ repo Hugging Face.
- [ ] Task 3: Tách rõ profile chạy theo chất lượng/VRAM → Verify: các preset `fast`, `balanced`, `quality`, `ultra` map ổn định sang backend, quantization, precision, resolution.
- [ ] Task 4: Dựng node chạy inference tối thiểu thật sự → Verify: node nhận input hợp lệ và trả ra một output Trellis2 thực tế, không chỉ bundle metadata.
- [ ] Task 5: Thêm các node hậu xử lý mesh cơ bản → Verify: có thể remesh/smooth/fill holes và xuất ra GLB hoặc mesh artifact kiểm tra được.
- [ ] Task 6: Tạo workflow mẫu và README cập nhật → Verify: người dùng import được workflow JSON và chạy theo hướng dẫn không cần đọc code.
- [ ] Task 7: Chạy bài kiểm thử cuối cùng trên dữ liệu nhỏ → Verify: một ảnh mẫu đi từ load model đến output cuối mà không lỗi, với log rõ ràng về thời gian và VRAM.

## Done When

- [ ] Node xuất hiện và chạy ổn trong ComfyUI thật.
- [ ] Luồng Trellis2 tối thiểu tạo ra output thực, không chỉ metadata.
- [ ] Có workflow mẫu, tài liệu cài đặt, và checklist kiểm thử để lặp lại được.

## Notes

- Ưu tiên giữ MVP nhỏ và chạy được trước, không đốt thời gian vào full pipeline chưa ổn định.
- Chỉ tải asset lớn khi node inference đã chứng minh được đường chạy end-to-end.
