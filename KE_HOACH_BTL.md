# **Kế hoạch bài tập lớn môn Học máy – Nhóm 4 người trong 7 ngày**

**Đề tài: Phân tích cảm xúc và xếp hạng của đánh giá sản phẩm (Product Review Sentiment Analysis and Rating Prediction).**

Nhóm triển khai theo hướng **so sánh các thuật toán học máy truyền thống với phương pháp xử lý ngôn ngữ tự nhiên hiện đại**, sử dụng hai bộ dữ liệu đánh giá sản phẩm thực tế.

Với thời gian một tuần, nhóm nên tập trung vào chất lượng thực nghiệm, so sánh mô hình và phân tích lỗi thay vì dành quá nhiều thời gian xây dựng website.

## **1. Mục tiêu của đề tài**

Xây dựng hệ thống giải quyết đồng thời hai bài toán học có giám sát:

| Bài toán                           | Đầu vào           | Đầu ra                        |
| ---------------------------------- | ----------------- | ----------------------------- |
| Phân tích cảm xúc (Classification) | Nội dung đánh giá | Tiêu cực, trung lập, tích cực |
| Dự đoán điểm đánh giá (Regression) | Nội dung đánh giá | Điểm từ 1 đến 5 sao           |

Ví dụ minh họa kết quả hệ thống:

Đánh giá sản phẩm

“The product is excellent, good quality and worth the money.”

Cảm xúc dự đoán

# **Tích cực**

Điểm đánh giá dự đoán

# **4.8/5**

Kết quả giả định để minh họa chức năng, không phải kết quả thực nghiệm.

Tôi hiểu phần "xếp hạng" trong tên đề tài là dự đoán số sao của đánh giá sản phẩm. Hướng này giúp nhóm vận dụng được cả bài toán phân lớp và hồi quy trong môn học.

## **2. Đối chiếu với yêu cầu của giảng viên**

| Yêu cầu                                     | Phương án đáp ứng                                                |
| ------------------------------------------- | ---------------------------------------------------------------- |
| Dữ liệu tự tìm kiếm, tối thiểu 2 bộ dữ liệu | Amazon Reviews và Women's E-Commerce Reviews                     |
| Tổng hợp những kiến thức đã học             | Áp dụng các phương pháp học máy đã học                               |
| Phân tích kết quả                           | So sánh chỉ số, tốc độ và khả năng tổng quát hóa của các mô hình |
| Phân tích lỗi mô hình                       | Confusion Matrix, phân tích đánh giá bị dự đoán sai              |
| Điểm cộng kiến thức ngoài chương trình      | TF-IDF, Multinomial Naive Bayes, Transformer Embedding           |
| In quyển báo cáo bìa mềm                    | Hoàn thành báo cáo trước ngày cuối                               |

## **3. Áp dụng kiến thức học máy đã học**

| Chủ đề | Kiến thức đã học                                    | Ứng dụng vào đề tài                                                    |
| ------- | --------------------------------------------------- | ---------------------------------------------------------------------- |
| Tổng quan | Tổng quan học máy                                   | Xác định bài toán, quy trình huấn luyện, đánh giá, tránh rò rỉ dữ liệu |
| Hồi quy | Linear Regression, Gradient Descent, Regularization | Dự đoán số sao, so sánh Linear Regression và Ridge                     |
| Phân lớp | Logistic Regression                                 | Phân loại cảm xúc thành 3 lớp                                          |
| Láng giềng gần nhất | K-Nearest Neighbors                                 | Phân loại dựa trên các đánh giá có nội dung tương đồng                 |
| Mô hình xác suất | Mô hình xác suất, Bayes                             | Áp dụng nguyên lý Naive Bayes vào phân loại văn bản                    |
| Mô hình cây | Decision Tree, Random Forest                        | Phân loại cảm xúc, dự đoán số sao và phân tích overfitting             |
| Máy vector hỗ trợ | Support Vector Machine                              | Phân loại cảm xúc bằng Linear SVM, tinh chỉnh tham số C                |

Từ Gaussian Naive Bayes, nhóm có thể mở rộng sang **Multinomial Naive Bayes** vì phù hợp hơn với đặc trưng văn bản không âm. Đây cũng là một phần kiến thức bổ sung ngoài bài giảng.

Khi dữ liệu mất cân bằng, cần xem xét thêm các chỉ số ngoài Accuracy. Với KNN, cần chọn khoảng cách và giá trị k phù hợp. Với Random Forest, cần hiểu vai trò của bootstrap và việc chọn thuộc tính ngẫu nhiên. Cần kiểm soát rò rỉ dữ liệu trong quá trình thực nghiệm.

## **4. Lựa chọn hai bộ dữ liệu**

**Dataset 1: Amazon Reviews 2023 – All Beauty**

- Dữ liệu gốc: khoảng 701.500 đánh giá.
- Đề xuất sử dụng: 10.000 đánh giá.
- Lĩnh vực: Mỹ phẩm, sản phẩm làm đẹp.
- Thuộc tính: `text`, `title`, `rating`.

[Tải dữ liệu trên Hugging Face](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

**Dataset 2: Women's E-Commerce Clothing Reviews**

- Dữ liệu gốc: 23.486 đánh giá.
- Đề xuất sử dụng: 10.000 đánh giá.
- Lĩnh vực: Thời trang nữ.
- Thuộc tính: `Review Text`, `Title`, `Rating`.

[Tải dữ liệu trên Kaggle](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)

### **Lý do lựa chọn**

Hai bộ dữ liệu đều có nội dung đánh giá bằng tiếng Anh và điểm đánh giá từ 1–5 sao, nhưng thuộc hai lĩnh vực sản phẩm khác nhau. Điều này giúp nhóm nghiên cứu thêm khả năng tổng quát hóa của mô hình khi thay đổi miền dữ liệu.

Tôi đề xuất sử dụng tiếng Anh để giảm khối lượng công việc xử lý ngôn ngữ trong thời gian một tuần.

### **Quy tắc gán nhãn cảm xúc**

| Số sao  | Nhãn cảm xúc        | Giá trị nhãn |
| ------- | ------------------- | ------------ |
| 1–2 sao | Negative – Tiêu cực | 0            |
| 3 sao   | Neutral – Trung lập | 1            |
| 4–5 sao | Positive – Tích cực | 2            |

Sau khi chuẩn hóa, hai bộ dữ liệu có chung cấu trúc:

| review_text              | rating | sentiment | dataset  |
| ------------------------ | ------ | --------- | -------- |
| Excellent quality        | 5      | 2         | Amazon   |
| Not worth the money      | 1      | 0         | Amazon   |
| It is just okay          | 3      | 1         | Clothing |
| I really love this dress | 5      | 2         | Clothing |

**Lưu ý:** Đây là phương pháp gán nhãn gián tiếp từ số sao. Cảm xúc thực sự trong văn bản không phải lúc nào cũng đồng nhất với số sao. Nhóm nên đề cập hạn chế này trong báo cáo và gán nhãn thủ công khoảng 100 đánh giá để kiểm tra thêm.

Tuyệt đối không sử dụng cột `rating` hoặc `sentiment` làm đặc trưng đầu vào, vì sẽ gây rò rỉ dữ liệu.

## **5. Kiến trúc tổng thể của đề tài**

### **Công nghệ sử dụng**

| Công nghệ                           | Mục đích                     |
| ----------------------------------- | ---------------------------- |
| Python                              | Ngôn ngữ lập trình chính     |
| Google Colab                        | Huấn luyện mô hình           |
| Pandas, NumPy                       | Xử lý dữ liệu                |
| Matplotlib, Seaborn                 | Trực quan hóa                |
| Scikit-learn                        | Xây dựng các mô hình học máy |
| Hugging Face, Sentence Transformers | Phương pháp nâng cao         |
| Streamlit                           | Xây dựng demo đơn giản       |
| GitHub                              | Quản lý mã nguồn nhóm        |

## **6. Phân chia công việc cho 4 thành viên**

Nên chia theo chuyên môn và đầu ra công việc, không chia theo kiểu mỗi người làm một bộ dữ liệu riêng, vì như vậy dễ dẫn đến thiếu nhất quán khi so sánh mô hình.

### **Thành viên 1 – Dữ liệu và tiền xử lý**

**Data Processing & EDA**

- Tìm kiếm, tải hai bộ dữ liệu.
- Xử lý dữ liệu thiếu, trùng lặp.
- Chuẩn hóa văn bản và gán nhãn.
- Phân tích phân bố nhãn, số sao, độ dài văn bản.
- Xây dựng TF-IDF và quy trình chia dữ liệu chung.
- Hỗ trợ kiểm tra nhãn cảm xúc thủ công.

**Sản phẩm bàn giao:** Dataset sạch, notebook tiền xử lý, biểu đồ EDA, chương dữ liệu trong báo cáo.

### **Thành viên 2 – Phân loại cảm xúc**

**Sentiment Classification**

- Logistic Regression.
- K-Nearest Neighbors.
- Multinomial Naive Bayes.
- Linear SVM.
- Tinh chỉnh siêu tham số.
- Đánh giá Accuracy, Precision, Recall, Macro-F1.
- Phân tích Confusion Matrix.

**Sản phẩm bàn giao:** Bốn mô hình phân loại, notebook huấn luyện, bảng kết quả, phân tích lỗi và lý thuyết thuật toán.

### **Thành viên 3 – Hồi quy và mô hình cây**

**Rating Prediction & Ensemble Learning**

- Linear Regression.
- Ridge Regression.
- Decision Tree Classifier.
- Random Forest Classifier.
- Random Forest Regressor.
- Phân tích ảnh hưởng của Regularization.
- Đánh giá MAE, RMSE, R² và hiện tượng overfitting.

**Sản phẩm bàn giao:** Các mô hình cây và hồi quy, notebook, biểu đồ sai số, nội dung báo cáo tương ứng.

### **Thành viên 4 – Phương pháp nâng cao và tích hợp**

**Advanced ML & Integration – Trưởng nhóm**

- Tìm hiểu Transformer Embedding.
- Kết hợp Embedding với Logistic Regression hoặc SVM.
- Thử nghiệm khả năng tổng quát hóa giữa hai dataset.
- Tích hợp các kết quả thực nghiệm.
- Xây dựng demo Streamlit.
- Tổng hợp báo cáo, kiểm tra tiến độ.

**Sản phẩm bàn giao:** Mô hình nâng cao, demo, mã nguồn tích hợp và bản báo cáo hoàn chỉnh.

Mỗi thành viên phải tự viết nội dung báo cáo cho phần mình phụ trách. Không nên để thành viên 4 phải viết toàn bộ báo cáo.

## **7. Lịch triển khai chi tiết trong 7 ngày**

### **Biểu đồ Gantt – Tiến độ thực hiện**

TV1

TV2

TV3

TV4

Cả nhóm

| Ngày       | Thành viên 1                  | Thành viên 2            | Thành viên 3                 | Thành viên 4                   |
| ---------- | ----------------------------- | ----------------------- | ---------------------------- | ------------------------------ |
| **Ngày 1** | Tải dataset, khảo sát dữ liệu | Ôn lý thuyết phân lớp   | Ôn hồi quy và Random Forest  | Thiết kế hệ thống, tạo GitHub  |
| **Ngày 2** | Làm sạch, EDA, chia dữ liệu   | Logistic, Naive Bayes   | Linear, Ridge Regression     | Tìm hiểu Transformer           |
| **Ngày 3** | Hoàn thiện TF-IDF, biểu đồ    | KNN, SVM                | Decision Tree, Random Forest | Trích xuất Embedding           |
| **Ngày 4** | Kiểm tra chất lượng dữ liệu   | Tinh chỉnh tham số      | Tinh chỉnh tham số           | Huấn luyện mô hình nâng cao    |
| **Ngày 5** | Kiểm tra nhãn thủ công        | Đánh giá, phân tích lỗi | Đánh giá sai số hồi quy      | Thử nghiệm chéo, xây dựng demo |
| **Ngày 6** | Viết chương dữ liệu           | Viết chương phân lớp    | Viết chương hồi quy          | Tổng hợp báo cáo, demo         |
| **Ngày 7** | Kiểm tra báo cáo              | Chuẩn bị thuyết trình   | Kiểm tra kết quả             | In báo cáo         |

### **Mốc tiến độ bắt buộc**

1. **Cuối ngày 2 – Hoàn thành dữ liệu**

   Hai dataset sạch, chung định dạng, thống nhất tập train/test.
2. **Cuối ngày 4 – Hoàn thành huấn luyện**

   Tất cả mô hình cơ bản chạy được, chốt tham số bằng kiểm định chéo.
3. **Cuối ngày 5 – Hoàn thành thực nghiệm**

   Có đầy đủ kết quả, biểu đồ, phân tích lỗi và mô hình tốt nhất.
4. **Cuối ngày 6 – Hoàn thành sản phẩm**

   Báo cáo, mã nguồn và demo cơ bản đã hoàn chỉnh.
5. **Ngày 7 – Kiểm tra và in ấn**

   In báo cáo bìa mềm, tập thuyết trình, chuẩn bị trả lời phản biện.

## **8. Kế hoạch thực nghiệm mô hình**

### **8.1. Tiền xử lý và trích xuất đặc trưng**

Nhóm sử dụng TF-IDF làm phương pháp biểu diễn văn bản cơ sở. Thử nghiệm unigram và bigram để nhận diện cả các cụm từ mang cảm xúc như `not good`, `very bad`, `high quality`.

Cấu hình khởi đầu đề xuất:

```
TfidfVectorizer(    max_features=10000,    ngram_range=(1, 2),    min_df=2,    sublinear_tf=True)
```

Cần giữ lại những từ phủ định như `not`, `no`, `never` vì chúng có thể làm thay đổi hoàn toàn cảm xúc của câu.

### **8.2. Chia tập dữ liệu**

### **Tỷ lệ chia trên mỗi dataset**

- **Train:** 70% (7.000 mẫu huấn luyện)
- **Validation:** 15% (1.500 mẫu kiểm định, chọn siêu tham số)
- **Test:** 15% (1.500 mẫu kiểm tra cuối cùng)

**5-Fold Cross Validation trên tập Train**

Fold 1

Fold 2

Fold 3

Fold 4

Fold 5

Huấn luyện

Validation

Test

Thống nhất `random_state=42`, chia phân tầng theo số sao nếu đủ mẫu, dùng Pipeline để TF-IDF chỉ được fit trên phần huấn luyện tương ứng.

Tập Test chỉ dùng để đánh giá cuối cùng sau khi đã chốt siêu tham số.

### **8.3. Các thuật toán và tham số cần thử nghiệm**

| Thuật toán              | Tham số thử nghiệm            |
| ----------------------- | ----------------------------- |
| Logistic Regression     | C = 0.1, 1, 10                |
| KNN                     | k = 3, 5, 11; cosine distance |
| Multinomial Naive Bayes | alpha = 0.1, 0.5, 1           |
| Linear SVM              | C = 0.1, 1, 10                |
| Decision Tree           | max_depth = 10, 30, None      |
| Random Forest           | n_estimators = 50, 100        |
| Linear Regression       | Mô hình cơ sở                 |
| Ridge Regression        | alpha = 0.1, 1, 10            |

Đối với KNN và Random Forest, cần theo dõi thời gian chạy vì dữ liệu TF-IDF có số chiều lớn. Có thể sử dụng 3-fold CV thay vì 5-fold cho tất cả mô hình nếu tài nguyên tính toán hạn chế.

### **8.4. Ba nhóm thực nghiệm**

| Thực nghiệm | Nội dung                                                    | Mức độ ưu tiên |
| ----------- | ----------------------------------------------------------- | -------------- |
| TN1         | Huấn luyện và kiểm tra trên Amazon                          | Bắt buộc       |
| TN2         | Huấn luyện và kiểm tra trên Clothing                        | Bắt buộc       |
| TN3         | Huấn luyện trên Amazon, kiểm tra trên Clothing và ngược lại | Nâng cao       |

Thực nghiệm thứ ba là điểm khác biệt đáng kể của đề tài. Nó trả lời câu hỏi liệu mô hình học được cảm xúc nói chung hay chỉ học được những từ ngữ đặc trưng của một loại sản phẩm.

## **9. Phương pháp nâng cao để lấy điểm cộng**

Tôi đề xuất nghiên cứu **Transformer Embedding kết hợp với các thuật toán học máy truyền thống**.

Thay vì chỉ biểu diễn văn bản thông qua tần suất xuất hiện của từ, nhóm sử dụng mô hình đã được huấn luyện trước để tạo vector biểu diễn ngữ nghĩa.

| Phương pháp            | Độ khó           | Khuyến nghị                |
| ---------------------- | ---------------- | -------------------------- |
| TF-IDF + SVM           | Thấp             | Bắt buộc                   |
| MiniLM Embedding + SVM | Trung bình       | Nên làm                    |
| Qwen3 Embedding + SVM  | Trung bình – cao | Điểm cộng nâng cao         |
| Fine-tuning BERT       | Cao              | Không ưu tiên trong 1 tuần |

Hai mô hình có thể sử dụng:

- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): phương án nhẹ, thuận tiện để thực nghiệm.

  [image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B): phương pháp hiện đại được công bố tháng 6/2025, phù hợp nếu nhóm có GPU. Đây là một lựa chọn tương đối mới, không khẳng định là mô hình mới nhất hiện nay.

  [image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Nhóm không cần tự huấn luyện Transformer từ đầu. Chỉ cần sử dụng mô hình để trích xuất đặc trưng, sau đó tự huấn luyện Logistic Regression hoặc SVM. Như vậy vẫn đảm bảo trọng tâm là học máy.

## **10. Phân tích kết quả và lỗi mô hình**

Đây là phần cần đầu tư nhiều nhất vì giảng viên đã ghi rõ trong yêu cầu.

### **10.1. Bảng kết quả phân loại cảm xúc**

Nhóm cần tạo bảng sau cho từng dataset:

| Mô hình             | Accuracy | Precision Macro | Recall Macro | Macro-F1 |
| ------------------- | -------- | --------------- | ------------ | -------- |
| Majority Baseline   | —        | —               | —            | —        |
| Logistic Regression | —        | —               | —            | —        |
| KNN                 | —        | —               | —            | —        |
| Naive Bayes         | —        | —               | —            | —        |
| Decision Tree       | —        | —               | —            | —        |
| Random Forest       | —        | —               | —            | —        |
| Linear SVM          | —        | —               | —            | —        |
| Transformer + SVM   | —        | —               | —            | —        |

Dấu gạch là các kết quả cần điền sau khi thực nghiệm, không phải số liệu có sẵn.

Nên lấy **Macro-F1 làm tiêu chí chính** vì các bộ dữ liệu đánh giá sản phẩm có thể mất cân bằng giữa cảm xúc tích cực, tiêu cực và trung lập.

### **10.2. Bảng kết quả dự đoán số sao**

| Mô hình                 | MAE ↓ | RMSE ↓ | R² ↑ |
| ----------------------- | ----- | ------ | ---- |
| Mean Baseline           | —     | —      | —    |
| Linear Regression       | —     | —      | —    |
| Ridge Regression        | —     | —      | —    |
| Random Forest Regressor | —     | —      | —    |

Có thể giới hạn đầu ra hồi quy trong khoảng 1–5 sao. Nếu muốn hiển thị số sao nguyên, làm tròn ở bước hiển thị và ghi rõ quy tắc đánh giá trong báo cáo.

### **10.3. Phân tích Confusion Matrix**

### **Ma trận nhầm lẫn minh họa**

Số liệu giả định để minh họa cách đọc ma trận nhầm lẫn.

Từ ma trận minh họa, nhóm có thể đặt câu hỏi: Vì sao mô hình dễ nhầm cảm xúc trung lập thành tích cực hoặc tiêu cực? Mô hình có đang thiên lệch về lớp chiếm đa số hay không?

### **10.4. Phân tích các trường hợp dự đoán sai**

| Nội dung đánh giá                   | Khó khăn của mô hình            |
| ----------------------------------- | ------------------------------- |
| “Not bad at all.”                   | Từ phủ định làm thay đổi nghĩa  |
| “Great, it broke after one day.”    | Câu mỉa mai                     |
| “Nice design but terrible quality.” | Cảm xúc hỗn hợp                 |
| “It's okay.”                        | Câu quá ngắn, ít thông tin      |
| Nội dung khen nhưng chấm 1 sao      | Văn bản và nhãn không nhất quán |

Nên trích khoảng 20–30 trường hợp sai thực tế từ tập Test để phân tích, không chỉ đưa ra ví dụ tự nghĩ.

Ngoài ra, nhóm cần có biểu đồ so sánh Macro-F1 giữa các thuật toán, biểu đồ sai số số sao, thời gian huấn luyện và ảnh hưởng của siêu tham số như k trong KNN, C trong SVM, độ sâu của cây quyết định.

## **11. Xây dựng demo sản phẩm**

Demo chỉ nên làm đơn giản bằng Streamlit. Không cần cơ sở dữ liệu, đăng nhập hay triển khai website phức tạp.

## **Product Review Analyzer**

Giao diện demo đề xuấtChọn ví dụ

Đánh giá tích cực

Đánh giá hỗn hợp

Đánh giá tiêu cực

Nội dung đánh giá

The product is good but the delivery was very slow.

Minh họa phân tích đánh giá

Nhóm chỉ cần lưu hai mô hình tốt nhất cùng bộ trích xuất đặc trưng, sau đó tích hợp vào chương trình demo.

## **12. Cấu trúc mã nguồn GitHub**

```
product-review-analysis/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_classification.ipynb
│   ├── 04_regression.ipynb
│   ├── 05_tree_models.ipynb
│   ├── 06_transformer.ipynb
│   └── 07_evaluation.ipynb
│
├── src/
│   ├── preprocessing.py
│   └── evaluation.py
│
├── models/
├── results/
│   ├── figures/
│   └── metrics.csv
│
├── report/
├── app.py
├── requirements.txt
└── README.md
```

Các thành viên cần dùng chung hàm đánh giá và quy tắc chia dữ liệu để tránh mỗi người chạy một kiểu. Không đưa dữ liệu dung lượng lớn trực tiếp lên GitHub; thay vào đó ghi nguồn tải và hướng dẫn tạo lại dữ liệu.

## **13. Đề cương quyển báo cáo cuối kỳ**

Đề xuất báo cáo khoảng **35–45 trang**, không tính phụ lục, nếu giảng viên không quy định số trang cụ thể.

| Chương | Nội dung                             | Phụ trách     | Số trang |
| ------ | ------------------------------------ | ------------- | -------- |
| 1      | Giới thiệu đề tài, mục tiêu, phạm vi | TV4           | 3–4      |
| 2      | Cơ sở lý thuyết học máy và NLP       | Cả nhóm       | 8–10     |
| 3      | Thu thập và tiền xử lý dữ liệu       | TV1           | 5–6      |
| 4      | Phương pháp và xây dựng mô hình      | TV2, TV3, TV4 | 8–10     |
| 5      | Thực nghiệm, đánh giá, phân tích lỗi | Cả nhóm       | 8–10     |
| 6      | Demo, kết luận và hướng phát triển   | TV4           | 3–5      |

Báo cáo có thêm bìa theo mẫu PTIT, mục lục, danh mục hình ảnh, danh mục bảng biểu, bảng phân công thành viên, tài liệu tham khảo và phụ lục mã nguồn cần thiết.

## **14. Checklist nghiệm thu bài tập lớn**

### **Tiến độ hoàn thành**

## **0%**

Đã hoàn thành 0/13 công việc

Có hai bộ dữ liệu từ hai nguồn thực tế

Hoàn thành tiền xử lý và EDA

Vận dụng kiến thức học máy đã học

Huấn luyện các mô hình phân loại cảm xúc

Huấn luyện các mô hình dự đoán số sao

Kiểm định chéo và tinh chỉnh tham số

So sánh kết quả trên hai dataset

Phân tích Confusion Matrix và lỗi thực tế

Thử nghiệm phương pháp ML nâng cao

Hoàn thành demo hệ thống

Hoàn thành mã nguồn và README

Hoàn thành quyển báo cáo

Tập bảo vệ và in báo cáo bìa mềm

Sao chép checklist

## **15. Thứ tự ưu tiên để đạt điểm cao**

Phân bổ công sức đề xuất cho cả nhóm, không phải thang điểm chính thức của giảng viên.

Thực nghiệm, đánh giá và phân tích lỗi

30%

Xây dựng thuật toán học máy

25%

Thu thập và xử lý dữ liệu

15%

Kiến thức nâng cao

15%

Báo cáo và thuyết trình

10%

Giao diện demo

5%

Với thời gian chỉ có một tuần, nếu tiến độ không đảm bảo, hãy cắt giảm phần giao diện, Qwen3 hoặc các thực nghiệm mở rộng trước, nhưng không được bỏ phần so sánh hai bộ dữ liệu và phân tích lỗi.

**Hướng triển khai tôi khuyến nghị chốt cho nhóm:**

- Hai bộ dữ liệu thực tế với tổng khoảng 20.000 đánh giá.
- Hai bài toán: phân loại cảm xúc và hồi quy dự đoán số sao.
- Sáu mô hình phân loại truyền thống.
- Ba mô hình hồi quy.
- Một phương pháp nâng cao sử dụng Transformer Embedding.
- Thực nghiệm khả năng tổng quát hóa giữa hai lĩnh vực sản phẩm.
- Một demo Streamlit.
- Một quyển báo cáo.

Điểm mạnh nhất của hướng triển khai này không nằm ở số lượng mô hình mà ở việc nhóm có thể giải thích được **tại sao mô hình này tốt hơn mô hình khác, mô hình thường sai trong trường hợp nào và liệu mô hình có còn hoạt động tốt khi chuyển sang một bộ dữ liệu mới hay không**. Đây cũng chính là cách thể hiện nhóm thực sự hiểu kiến thức môn Học máy thay vì chỉ biết gọi các thư viện Python.
