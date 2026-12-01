# Chatbot hỗ trợ luyện tiếng Anh

Ứng dụng web Flask giúp người học luyện giao tiếp tiếng Anh qua hội thoại thích ứng. Chatbot nhận xét câu trả lời, gợi ý sửa ngữ pháp, mở rộng ngữ cảnh và tạo câu hỏi tiếp theo bằng ba mô hình T5 chạy cục bộ.

> Điểm ngữ pháp và từ vựng trong ứng dụng là chỉ số hỗ trợ luyện tập, không phải đánh giá trình độ chính thức hoặc điểm CEFR chuẩn hóa.

## Mục lục

- [Tính năng](#tính-năng)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Luồng xử lý](#luồng-xử-lý)
- [Yêu cầu và mô hình](#yêu-cầu-và-mô-hình)
- [Cài đặt và khởi chạy](#cài-đặt-và-khởi-chạy)
- [Kiểm thử](#kiểm-thử)
- [API chính](#api-chính)
- [Dữ liệu và giới hạn](#dữ-liệu-và-giới-hạn)
- [Xử lý sự cố](#xử-lý-sự-cố)

## Tính năng

- Tạo phiên hội thoại theo chủ đề, trình độ và số lượt.
- Sửa câu trả lời bằng mô hình kiểm tra ngữ pháp, sau đó mở rộng thành ngữ cảnh hội thoại.
- Sinh câu hỏi tiếp theo dựa trên ngữ cảnh và tối đa năm lượt hỏi đáp gần nhất.
- Điều chỉnh độ khó, hạn chế câu hỏi lặp và hiển thị tóm tắt phiên.
- Cung cấp API kiểm tra trạng thái tải mô hình.

## Cấu trúc dự án

```text
.
├── app.py                              # Ứng dụng Flask và các API
├── conversation_manager.py             # Trạng thái, lịch sử và điều phối hội thoại
├── model_loader.py                     # Tải và gọi các mô hình T5 cục bộ
├── requirements.txt                    # Thư viện Python cần thiết
├── templates/
│   └── index.html                      # Giao diện chatbot
├── T5_Check_Grammar/                   # Mô hình sửa ngữ pháp
├── T5_Contextual_Text_Generation/
│   └── fine_tuned_model/               # Trọng số và tokenizer mô hình mở rộng ngữ cảnh
├── T5_Question_Generation/
│   └── model/                          # Trọng số và tokenizer mô hình tạo câu hỏi
├── test_check_grammar/run.py           # Chạy thử mô hình sửa ngữ pháp
├── test_contextual_text/run.py         # Chạy thử mô hình mở rộng ngữ cảnh
├── test_generated_question/run.py      # Chạy thử mô hình tạo câu hỏi
├── test_conversation_manager.py        # Kiểm thử hội thoại và API
├── test_question_generation.py         # Kiểm thử định dạng prompt tạo câu hỏi
├── dataset/                            # Dữ liệu nghiên cứu/huấn luyện (nếu có)
└── experiment/                         # Notebook thử nghiệm (nếu có)
```

## Luồng xử lý

1. Ứng dụng bắt đầu phiên với một câu hỏi mở đầu có sẵn.
2. Câu trả lời của người học được gửi tới mô hình sửa ngữ pháp. Câu gốc được giữ lại nếu mô hình không đề xuất thay đổi.
3. Mô hình contextual tạo đoạn văn ngắn từ câu trả lời đã sửa, chủ đề và trình độ người học.
4. Mô hình question generation dùng đoạn văn đó cùng lịch sử hỏi đáp để tạo câu hỏi tiếp theo. Hệ thống loại câu hỏi trùng lặp.
5. Khi kết thúc phiên, ứng dụng trả về phần tổng kết và các chỉ số luyện tập.

## Yêu cầu và mô hình

- Python 3.10–3.12.
- Các thư viện trong `requirements.txt`: Flask, PyTorch và Transformers.
- Đủ bộ nhớ để nạp ba mô hình; CUDA được dùng nếu PyTorch nhận diện GPU, nếu không ứng dụng chạy bằng CPU.
- Mỗi thư mục mô hình cần có cấu hình, tokenizer và `model.safetensors`:

| Chức năng | Thư mục |
| --- | --- |
| Sửa ngữ pháp | `T5_Check_Grammar/` |
| Tạo câu hỏi | `T5_Question_Generation/model/` |
| Mở rộng ngữ cảnh | `T5_Contextual_Text_Generation/fine_tuned_model/` |

Các trọng số mô hình dung lượng lớn không được theo dõi trong Git. Hãy chuẩn bị đúng các tệp mô hình trước khi chạy ứng dụng. Nếu thiếu mô hình, ứng dụng báo lỗi thay vì giả lập kết quả.

## Cài đặt và khởi chạy

Mở PowerShell tại thư mục gốc dự án:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Truy cập giao diện tại [http://127.0.0.1:5000](http://127.0.0.1:5000). Kiểm tra trạng thái dịch vụ và mô hình tại [http://127.0.0.1:5000/api/health](http://127.0.0.1:5000/api/health). Dừng máy chủ bằng `Ctrl+C`.

Nếu đã kích hoạt môi trường ảo, có thể chạy bằng `python app.py`.

## Kiểm thử

Chạy các kiểm thử đơn vị từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

Chạy thử từng mô hình (các lệnh này cần mô hình tương ứng có sẵn):

```powershell
.\.venv\Scripts\python.exe .\test_check_grammar\run.py --text "I enjoy learning English."
.\.venv\Scripts\python.exe .\test_generated_question\run.py --text "I visited Da Lat with my family."
.\.venv\Scripts\python.exe .\test_contextual_text\run.py --topic "Travel" --answer "I visited Da Lat with my family."
```

Bỏ tùy chọn `--text` hoặc `--answer` để nhập nội dung tương tác khi được yêu cầu.

## API chính

| Phương thức | Đường dẫn | Chức năng |
| --- | --- | --- |
| `GET` | `/` | Giao diện chatbot |
| `GET` | `/api/health` | Trạng thái ứng dụng và các mô hình |
| `GET` | `/api/chat` | Lịch sử và trạng thái phiên hiện tại |
| `POST` | `/api/new-chat` | Tạo phiên hội thoại |
| `POST` | `/api/submit-answer` | Gửi câu trả lời và tiếp tục hội thoại |
| `POST` | `/api/end-chat` | Kết thúc phiên và nhận tổng kết |
| `POST` | `/api/check-grammar` | Gọi riêng mô hình sửa ngữ pháp |
| `POST` | `/api/generate-contextual-text` | Gọi riêng mô hình mở rộng ngữ cảnh |
| `POST` | `/api/generate-questions` | Gọi riêng mô hình tạo câu hỏi |

## Dữ liệu và giới hạn

Các thư mục `dataset/` và `experiment/` có thể chứa dữ liệu hoặc notebook phục vụ nghiên cứu; ứng dụng không tự tải hay nạp chúng khi khởi chạy. Một số nguồn dữ liệu tham khảo:

- [Cambridge Learner Corpus – FCE](https://researchdatasets.cambridge.org/datasets/clc-fce-dataset)
- [DailyDialog trên Hugging Face](https://huggingface.co/datasets/DeepPavlov/daily_dialog)

Hãy kiểm tra điều khoản và giấy phép của nguồn dữ liệu trước khi sử dụng. Chất lượng đầu ra phụ thuộc checkpoint. Điểm ngữ pháp dựa trên việc mô hình có đề xuất sửa câu hay không; điểm từ vựng ước lượng độ đa dạng từ. Trạng thái hội thoại được giữ trong bộ nhớ của tiến trình Flask, không bền vững qua lần khởi động lại và không chia sẻ giữa nhiều worker.

## Xử lý sự cố

- **Không nạp được mô hình:** kiểm tra các thư mục trong bảng [Yêu cầu và mô hình](#yêu-cầu-và-mô-hình), đặc biệt là `config.json`, tokenizer và `model.safetensors`.
- **API health báo `degraded`:** xem trường `model_errors` tại `/api/health` để biết lỗi tải cụ thể.
- **PowerShell không cho chạy `Activate.ps1`:** không cần kích hoạt môi trường; gọi trực tiếp `.\.venv\Scripts\python.exe`.
- **Thiếu bộ nhớ khi suy luận:** đóng ứng dụng khác, cân nhắc dùng GPU tương thích hoặc tăng bộ nhớ ảo của Windows.
- **Không tìm thấy Python:** kiểm tra phiên bản đã cài bằng `py -0p` và thay `3.11` trong lệnh tạo môi trường bằng phiên bản Python 3.10–3.12 có sẵn.
