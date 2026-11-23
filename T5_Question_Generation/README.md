# Mô Hình Sinh Câu Hỏi T5-Base (CoQA)

Mỗi lượt CoQA được chuyển thành một mẫu: `story` là context, tối đa 5 lượt
`Question: ... Answer: ...` trước đó là history, và câu hỏi hiện tại là target.
Prompt cần giữ nguyên dạng:

```text
generate next question: context: {story} history: {history}
```

CLI, `inference.py` và chatbot dùng chung cách tạo prompt này. Khi không có
lịch sử, phần `history:` vẫn được giữ với giá trị rỗng.

CoQA targets là câu hỏi đọc hiểu và có thể là câu hỏi factual hoặc yes/no.
Nếu yêu cầu sản phẩm là câu hỏi hội thoại mở thường xuyên, cần bổ sung dữ liệu
fine-tune có đúng kiểu câu hỏi đó; không nên sửa chuỗi đầu ra để giả lập câu hỏi.

## Hướng dẫn cài đặt trên Windows (Local VS Code):
1. Cài đặt Python 3.10+
2. Tạo môi trường ảo: `python -m venv venv`
3. Kích hoạt venv: `.\venv\Scripts\activate`
4. Cài đặt thư viện: `pip install -r requirements.txt`
5. Import và gọi hàm `generate_question` từ file `inference.py` để sử dụng!
