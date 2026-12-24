# Nhóm 10 · Phân tích đánh giá sản phẩm

Ứng dụng phân loại cảm xúc và ước lượng số sao cho nhận xét bằng tiếng Anh. Dùng Python 3.12, chạy từ thư mục chứa app.py. Nếu nhận gói ZIP, giải nén và chép nội dung vào thư mục gốc BTL_ML_N10.

## Chạy demo

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Trên macOS/Linux, kích hoạt bằng source .venv/bin/activate. Mở http://localhost:8501, chọn miền, nhập văn bản rồi bấm Phân tích. Ví dụ cho Clothing là “I love this dress. The fabric is soft and it fits perfectly.”

Ứng dụng nạp models/best_sentiment_{amazon,clothing}.joblib và models/best_regressor_{amazon,clothing}.joblib. Phân loại dùng Logistic Regression cho Amazon và Linear SVM cho Clothing theo kết quả xác thực. Ridge dự đoán số sao, giới hạn ở [1, 5]. Các tệp hồi quy cũ lưu bằng scikit-learn 1.8.0 có thể hiện cảnh báo khi chạy với 1.10.0. Có thể huấn luyện lại bằng notebook 04 trong cùng môi trường. Chỉ nạp joblib từ nguồn tin cậy.

## Tái lập thí nghiệm

    python prepare_data.py
    python -m jupyter notebook

Bước đầu tải Amazon All Beauty và Women's Clothing Reviews, giải nén vào data/raw và gọi src/preprocessing.py. Nếu tải thủ công, đặt All_Beauty.jsonl và Womens_Clothing_E-Commerce_Reviews.csv vào data/raw. Dữ liệu đã có sẽ được tái sử dụng. Nguồn [Amazon](https://amazon-reviews-2023.github.io/) và [Clothing](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews).

Chạy notebook 01–05 trong repo theo thứ tự để tái lập phần cơ sở. Sao lưu tệp kết quả trước khi chạy lại vì notebook có thể ghi đè mô hình và CSV. Mỗi miền có 7.000 dòng train, 1.500 val và 1.500 test, phân tầng theo số sao, seed 42. Nhãn 0/1/2 tương ứng 1–2, 3 và 4–5 sao.

## MiniLM và phân loại chéo miền

    python advanced.py

Hoặc chạy notebooks/06_transformer.ipynb. Lần đầu cần Internet để lấy tokenizer và mô hình ONNX lượng tử hóa của [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Mã dùng CPU, cắt tối đa 256 token, lấy trung bình có mặt nạ và chuẩn hóa L2. Đặc trưng 384 chiều được dùng với Logistic Regression. Nhánh TF-IDF dùng từ vựng của best_sentiment_{amazon,clothing}.joblib từ notebook 03 và tính lại IDF trên tập huấn luyện nguồn. Chạy notebook 03 trước nếu thay dữ liệu. Lệnh python advanced.py --tfidf-only chỉ chạy lại TF-IDF, giữ bốn dòng MiniLM đã có khi dữ liệu không đổi. Chương trình kiểm tra bốn chỉ số cùng miền với classification_test_results.csv trước khi ghi. Chạy python plot_transfer.py để cập nhật Hình 5.7. Hai nhánh chọn C trong 0,1 / 1 / 10 theo Macro-F1 xác thực nguồn. Mô hình giữ nguyên khi đổi tập kiểm tra. Kết quả 8 cấu hình nằm trong results/advanced.csv, các bộ phân loại MiniLM nằm ở models/minilm_lr_*.joblib và cần bộ mã hóa tương ứng. Demo dùng pipeline TF-IDF độc lập với thử nghiệm nâng cao.

Phân biệt kết quả chọn theo validation của demo với thứ hạng test. Nhãn từ số sao có thể lệch với sắc thái nhận xét. Điểm số trên một lần chia chưa đủ để khẳng định ưu thế thống kê.
