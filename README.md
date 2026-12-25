# Nhóm 10 · Phân tích đánh giá sản phẩm

Ứng dụng phân loại cảm xúc và ước lượng số sao cho nhận xét bằng tiếng Anh. Dùng Python 3.12, chạy từ thư mục chứa app.py. Nếu nhận gói ZIP, giải nén và chép nội dung vào thư mục gốc BTL_ML_N10.

## Chạy demo

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Trên macOS/Linux, kích hoạt bằng source .venv/bin/activate. Mở http://localhost:8501, chọn miền, nhập văn bản rồi bấm Phân tích. Ví dụ cho Clothing là “I love this dress. The fabric is soft and it fits perfectly.”

Ứng dụng nạp models/best_sentiment_{amazon,clothing}.joblib và models/best_regressor_{amazon,clothing}.joblib. Phân loại dùng Logistic Regression cho Amazon và Linear SVM cho Clothing theo kết quả xác thực. Ridge dự đoán số sao, giới hạn ở [1, 5]. Bốn mô hình demo trong gói cập nhật dùng scikit-learn 1.10.0. Hai mô hình Ridge đã được khớp lại trên tập train với từ vựng lưu trước đó để bảo toàn chỉ số ở bốn chữ số thập phân. Chỉ nạp joblib từ nguồn tin cậy.

## Tái lập thí nghiệm

    python prepare_data.py
    python -m jupyter notebook

Bước đầu tải Amazon All Beauty và Women's Clothing Reviews, giải nén vào data/raw và gọi src/preprocessing.py. Nếu tải thủ công, đặt All_Beauty.jsonl và Womens_Clothing_E-Commerce_Reviews.csv vào data/raw. Dữ liệu đã có sẽ được tái sử dụng. Nguồn [Amazon](https://amazon-reviews-2023.github.io/) và [Clothing](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews).

Chạy notebook 01–05 trong repo theo thứ tự để tái lập phần cơ sở. Sao lưu tệp kết quả trước khi chạy lại vì notebook có thể ghi đè mô hình và CSV. Mỗi miền có 7.000 dòng train, 1.500 val và 1.500 test, phân tầng theo số sao, seed 42. Nhãn 0/1/2 tương ứng 1–2, 3 và 4–5 sao.

## MiniLM và phân loại chéo miền

    python advanced.py

Hoặc chạy notebooks/06_transformer.ipynb. Lần đầu cần Internet để lấy tokenizer và mô hình ONNX lượng tử hóa của [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Mã dùng CPU, cắt tối đa 256 token, lấy trung bình có mặt nạ và chuẩn hóa L2. Đặc trưng 384 chiều được dùng với Logistic Regression. Nhánh TF-IDF dùng từ vựng của best_sentiment_{amazon,clothing}.joblib từ notebook 03 và tính lại IDF trên tập huấn luyện nguồn. Chạy notebook 03 trước nếu thay dữ liệu. Lệnh python advanced.py --tfidf-only chỉ chạy lại TF-IDF, giữ bốn dòng MiniLM đã có khi dữ liệu không đổi. Chương trình kiểm tra bốn chỉ số cùng miền với classification_test_results.csv trước khi ghi. Chạy python plot_transfer.py để cập nhật Hình 5.7. Hai nhánh chọn C trong 0,1 / 1 / 10 theo Macro-F1 xác thực nguồn. Mô hình giữ nguyên khi đổi tập kiểm tra. Kết quả 8 cấu hình nằm trong results/advanced.csv, các bộ phân loại MiniLM nằm ở models/minilm_lr_*.joblib và cần bộ mã hóa tương ứng. Demo dùng pipeline TF-IDF độc lập với thử nghiệm nâng cao.

Phân biệt kết quả chọn theo validation của demo với thứ hạng test. Nhãn từ số sao có thể lệch với sắc thái nhận xét. Điểm số trên một lần chia chưa đủ để khẳng định ưu thế thống kê.

## Kiểm tra bổ sung và báo cáo

Notebook 04 chốt mô hình bằng RMSE validation trước khi tính điểm test. Các cột train, validation, test dùng dự đoán đã chặn trong [1, 5]. Điểm CV dùng dự đoán gốc. Chạy từ thư mục gốc sau khi đã chuẩn bị dữ liệu và mô hình.

    python test_selection.py
    python test_demo.py
    python verify_tfidf.py
    python deeper_analysis.py
    python plot_rating_errors.py

- Hai kiểm thử đầu xác minh lựa chọn không phụ thuộc thứ hạng test và sáu tình huống của ứng dụng. Demo hiển thị sáu đóng góp chính cho chênh lệch điểm giữa hai lớp đứng đầu.
- Bảng 5.6 dùng results/paired_bootstrap.csv. Mỗi miền lấy 10.000 mẫu bootstrap ghép cặp từ 1.500 nhận xét, seed 42. Đây là độ bất định có điều kiện trên lần chia hiện tại.
- Bảng 5.7 dùng results/vocabulary_coverage.csv. Chỉ đếm lượt unigram, còn dự đoán dùng cả unigram và bigram. Hệ số theo lớp ở results/word_coefficients.csv.
- Hình 5.8 dùng results/rating_errors.csv, cột bias là trung bình dự đoán trừ điểm thật. Biểu đồ lưu tại results/figures/rating_errors.png.
- Bảng 5.8 dùng results/typo_stress.csv. Giữ nguyên nhãn tham chiếu, đảo một cặp chữ liền nhau trong từ đủ dài. MiniLM chạy từng câu riêng lẻ cho cả hai vế. Không đối chiếu trực tiếp với Macro-F1 theo lô 32 trong advanced.csv. Khi chạy lại với phiên bản bộ mã hóa khác, kiểm tra toàn bộ kết quả trước khi dùng.
- Chạy advanced.py đầy đủ sau khi huấn luyện lại hoặc thay dữ liệu. Chế độ --tfidf-only không cập nhật MiniLM. Không thay tập test hoặc tối ưu siêu tham số dựa trên các phân tích bổ sung.

Để tái hiện các phân tích trong báo cáo, giữ các mô hình và CSV đi kèm, chạy prepare_data.py rồi chạy các lệnh kiểm tra trên. Việc huấn luyện mới từ Notebook 03/04 có thể thay đổi một số từ tại ngưỡng 10.000 do đồng hạng. Lưu kết quả chạy mới tách biệt với bộ kết quả báo cáo. Notebook 01 xuất biểu mẫu nhãn thủ công trống. Tệp đã gán nhãn nằm ở liên kết trong Phụ lục B của báo cáo.
