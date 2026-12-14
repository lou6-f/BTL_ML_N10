# Nội dung báo cáo phần Thành viên 3 – Hồi quy và Mô hình cây

**Đề tài:** Phân tích cảm xúc và xếp hạng của đánh giá sản phẩm (*Product Review Sentiment Analysis and Rating Prediction*)  
**Phạm vi phụ trách (Thành viên 3):** Linear Regression, Ridge Regression, Decision Tree Classifier, Random Forest Classifier, Random Forest Regressor; phân tích Regularization, Overfitting, sai số hồi quy, Confusion Matrix và phân tích lỗi thực tế.

---

## Chương 2. Cơ sở lý thuyết (Phần thuật toán Hồi quy & Mô hình cây)

### 2.1. Hồi quy tuyến tính (Linear Regression) và Điều chuẩn Ridge (Ridge Regression)
Bài toán dự đoán điểm đánh giá $y \in \{1, 2, 3, 4, 5\}$ từ vector đặc trưng văn bản TF-IDF $\mathbf{x} \in \mathbb{R}^d$ (với $d = 10.000$) được mô hình hóa bằng hàm tuyến tính:
$$\hat{y} = w_0 + \mathbf{w}^\top \mathbf{x}$$

- **Linear Regression (OLS):** Tìm $\mathbf{w}$ cực tiểu hóa tổng bình phương sai số trên tập huấn luyện:
  $$\min_{\mathbf{w}, w_0} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
  Khi số chiều đặc trưng lớn hơn số lượng mẫu huấn luyện ($d = 10.000 > n = 7.000$) và ma trận TF-IDF rất thưa, nghiệm OLS không ràng buộc dễ gán trọng số có trị tuyệt đối rất lớn cho các từ hiếm xuất hiện, gây **quá khớp (overfitting)** nghiêm trọng.

- **Ridge Regression (L2 Regularization):** Bổ sung thành phần phạt bình phương chuẩn $\ell_2$ của vector trọng số vào hàm mục tiêu:
  $$\min_{\mathbf{w}, w_0} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \|\mathbf{w}\|_2^2$$
  Tham số điều chuẩn $\alpha > 0$ kiểm soát mức độ co (shrinkage) các trọng số về gần 0: $\alpha$ quá nhỏ sẽ không ngăn được overfitting, trong khi $\alpha$ quá lớn làm mô hình bị thiên lệch cao (underfitting).

### 2.2. Cây quyết định (Decision Tree Classifier)
Cây quyết định phân chia không gian đặc trưng thành các vùng rời rạc theo cấu trúc cây bằng cách chọn thuộc tính và ngưỡng tách tối ưu tại mỗi nút dựa trên độ bất thuần **Gini**:
$$G(S) = 1 - \sum_{c=1}^{C} p_c^2$$
trong đó $p_c$ là tỷ lệ mẫu thuộc lớp $c$ trong tập nút $S$.

- **Kiểm soát độ sâu (`max_depth`):** Nếu không giới hạn độ sâu (`max_depth=None`), cây tiếp tục chia nhánh cho đến khi các nút lá thuần nhất, dẫn tới ghi nhớ nhiễu từ các từ hiếm trong tập Train (**overfitting**). Giới hạn `max_depth` giúp cắt tỉa sớm, cân bằng giữa độ chệch (bias) và phương sai (variance).

### 2.3. Rừng ngẫu nhiên (Random Forest Classifier & Regressor)
Random Forest là phương pháp **Ensemble Learning** theo cơ chế **Bagging**:
1. **Bootstrap Sampling:** Tạo $B$ tập dữ liệu con (`n_estimators = B`) bằng cách lấy mẫu có hoàn lại từ tập huấn luyện gốc.
2. **Chọn ngẫu nhiên tập con thuộc tính (Random Subspace):** Tại mỗi lần tách nút của từng cây, mô hình chỉ xét một tập con ngẫu nhiên các đặc trưng thay vì toàn bộ $10.000$ chiều TF-IDF. Cơ chế này làm giảm sự tương quan giữa các cây, từ đó **giảm phương sai** so với một Decision Tree đơn lẻ.
3. **Tổng hợp dự đoán:**
   - **Random Forest Classifier:** Bỏ phiếu đa số (hoặc trung bình xác suất dự đoán) giữa các cây cho 3 lớp cảm xúc.
   - **Random Forest Regressor:** Lấy trung bình cộng giá trị dự đoán của $B$ cây hồi quy.

### 2.4. Các chỉ số đánh giá
- **Bài toán hồi quy (dự đoán số sao):**
  - **MAE** (*Mean Absolute Error*): $\frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|$ (càng thấp càng tốt, đo sai số trung bình theo đơn vị sao).
  - **RMSE** (*Root Mean Squared Error*): $\sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}$ (càng thấp càng tốt, phạt nặng các ca lệch lớn).
  - **R²** (*Coefficient of Determination*): $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ (càng gần 1 càng tốt; $R^2 = 0$ tương đương dự đoán bằng trung bình mẫu, $R^2 < 0$ nghĩa là kém hơn cả Mean Baseline).
- **Bài toán phân loại cảm xúc (3 lớp mất cân bằng):** Bên cạnh **Accuracy**, nhóm lấy **Macro-F1** (trung bình cộng F1-score của cả 3 lớp `Negative`, `Neutral`, `Positive`) làm tiêu chí chính để tránh bị đánh lừa bởi lớp chiếm đa số `Positive` (~70–77% dữ liệu).

---

## Chương 4. Phương pháp và Xây dựng mô hình (Phần Hồi quy & Mô hình cây)

### 4.1. Pipeline trích xuất đặc trưng và phòng chống rò rỉ dữ liệu
Toàn bộ mô hình trong [04_regression.ipynb](file:///E:/BTL_ML_N10/notebooks/04_regression.ipynb) và [05_tree_models.ipynb](file:///E:/BTL_ML_N10/notebooks/05_tree_models.ipynb) được đóng gói bằng `sklearn.pipeline.Pipeline` gồm 2 bước:
1. `make_tfidf()`: `TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)`.
2. Mô hình học máy (`LinearRegression`, `Ridge`, `DecisionTreeClassifier`, `RandomForestClassifier`, `RandomForestRegressor`).

Việc dùng `Pipeline` đảm bảo bộ từ điển và trọng số IDF chỉ được `fit` trên tập Train (hoặc từng fold huấn luyện trong Cross-Validation), tuyệt đối không tiếp xúc với dữ liệu Validation/Test.

### 4.2. Quy trình huấn luyện, tinh chỉnh siêu tham số và đánh giá
Trên mỗi bộ dữ liệu (**TN1: Amazon**, **TN2: Clothing**), dữ liệu đã được chia cố định (`SEED = 42`, phân tầng theo `rating`) gồm **7.000 Train / 1.500 Validation / 1.500 Test**:
- **Hồi quy:**
  - Huấn luyện `Mean Baseline`, `Linear Regression`, `Ridge Regression` (`alpha = 0.1, 1, 10`) kèm **5-fold CV** trên Train; và `Random Forest Regressor` (`n_estimators = 50, 100`).
  - Chọn cấu hình tốt nhất dựa trên `RMSE` của tập **Validation**.
  - Áp dụng giới hạn đầu ra hợp lệ $\hat{y} \in [1, 5]$ (`np.clip(y_pred, 1.0, 5.0)`) trước khi tính `MAE`, `RMSE`, `R²` trên Test.
- **Mô hình cây phân loại:**
  - Huấn luyện `Majority Baseline`, `Decision Tree Classifier` (`max_depth = 10, 30, None`) và `Random Forest Classifier` (`n_estimators = 50, 100`) kèm **3-fold CV** trên Train (tối ưu thời gian chạy với ma trận TF-IDF chiều cao).
  - Chọn cấu hình tốt nhất dựa trên `Macro-F1` của tập **Validation**, sau đó đánh giá duy nhất một lần trên tập **Test** thông qua hàm dùng chung tại [src/evaluation.py](file:///E:/BTL_ML_N10/src/evaluation.py).

---

## Chương 5. Thực nghiệm, Đánh giá và Phân tích lỗi

### 5.1. Thực nghiệm bài toán Hồi quy (Dự đoán số sao 1–5)

#### a) Kết quả trên tập Validation (chọn tham số & phân tích Regularization)
| Bộ dữ liệu | Mô hình | Tham số | Thời gian | CV RMSE | Train R² | Val MAE ↓ | Val RMSE ↓ | Val R² ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon** | Mean Baseline | `mean` | 0.001s | 1.5134 | 0.0000 | 1.2897 | 1.5128 | -0.0000 |
| **Amazon** | Linear Regression | `default` | 3.546s | 2.4511 | 0.9957 | 1.2948 | 1.8428 | -0.4839 |
| **Amazon** | Ridge Regression | `alpha=0.1` | 1.321s | 1.1421 | 0.9537 | 0.8112 | 1.1369 | 0.4353 |
| **Amazon** | **Ridge Regression** | **`alpha=1`** | **1.123s** | **1.0170** | **0.8119** | **0.7593** | **1.0177** | **0.5474** |
| **Amazon** | Ridge Regression | `alpha=10` | 1.318s | 1.1365 | 0.5364 | 0.9027 | 1.1245 | 0.4475 |
| **Amazon** | Random Forest Regressor | `n_estimators=50` | 34.290s | — | 0.9177 | 0.8185 | 1.1674 | 0.4045 |
| **Amazon** | Random Forest Regressor | `n_estimators=100` | 67.410s | — | 0.9212 | 0.8128 | 1.1613 | 0.4107 |
| **Clothing** | Mean Baseline | `mean` | 0.001s | 1.1159 | 0.0000 | 0.9042 | 1.1151 | -0.0000 |
| **Clothing** | Linear Regression | `default` | 1.940s | 1.0875 | 1.0000 | 0.8080 | 1.1333 | -0.0329 |
| **Clothing** | Ridge Regression | `alpha=0.1` | 1.516s | 0.8707 | 0.9561 | 0.6018 | 0.8382 | 0.4349 |
| **Clothing** | **Ridge Regression** | **`alpha=1`** | **1.746s** | **0.7573** | **0.8065** | **0.5503** | **0.7483** | **0.5496** |
| **Clothing** | Ridge Regression | `alpha=10` | 1.406s | 0.8446 | 0.5288 | 0.6419 | 0.8349 | 0.4394 |
| **Clothing** | Random Forest Regressor | `n_estimators=50` | 52.801s | — | 0.9110 | 0.6552 | 0.8867 | 0.3677 |
| **Clothing** | Random Forest Regressor | `n_estimators=100` | 105.314s | — | 0.9142 | 0.6512 | 0.8809 | 0.3760 |

#### b) Kết quả đánh giá cuối cùng trên tập Test
| Bộ dữ liệu | Mô hình | Tham số | Thời gian | Test MAE ↓ | Test RMSE ↓ | Test R² ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Amazon** | Mean Baseline | `strategy=mean` | 0.001s | 1.2904 | 1.5142 | -0.0000 |
| **Amazon** | Linear Regression | `default` | 3.546s | 1.3056 | 1.8424 | -0.4804 |
| **Amazon** | **Ridge Regression** | **`alpha=1`** | **1.123s** | **0.7353** | **1.0053** | **0.5592** |
| **Amazon** | Random Forest Regressor | `n_estimators=100` | 67.410s | 0.7731 | 1.1324 | 0.4407 |
| **Clothing** | Mean Baseline | `strategy=mean` | 0.001s | 0.9044 | 1.1165 | -0.0000 |
| **Clothing** | Linear Regression | `default` | 1.940s | 0.7829 | 1.1192 | -0.0048 |
| **Clothing** | **Ridge Regression** | **`alpha=1`** | **1.746s** | **0.5460** | **0.7476** | **0.5516** |
| **Clothing** | Random Forest Regressor | `n_estimators=100` | 105.314s | 0.6435 | 0.8754 | 0.3852 |

*(Chèn hình [reg_ridge_regularization.png](file:///E:/BTL_ML_N10/results/figures/reg_ridge_regularization.png), [reg_model_comparison.png](file:///E:/BTL_ML_N10/results/figures/reg_model_comparison.png) và [reg_error_distribution.png](file:///E:/BTL_ML_N10/results/figures/reg_error_distribution.png))*

#### c) Nhận xét & phân tích
1. **Ảnh hưởng rõ nét của Regularization:** `Linear Regression` không có điều chuẩn đạt `Train R² ≈ 0.9957–1.0000` nhưng `Test R²` âm (`-0.4804` trên Amazon, `-0.0048` trên Clothing), kém hơn cả dự đoán trung bình (`Mean Baseline`). Khi bật L2 Regularization, `Ridge (alpha=0.1)` giảm overfitting một phần (`Val R² = 0.435`), `Ridge (alpha=1)` đạt cân bằng tối ưu (`Test R² = 0.5592` và `0.5516`), còn `alpha=10` phạt quá mạnh khiến cả `Train R²` (`~0.53`) lẫn `Val R²` (`~0.44`) cùng giảm (underfitting).
2. **So sánh Ridge và Random Forest Regressor:** `Ridge (alpha=1)` vượt trội hoàn toàn `Random Forest Regressor (n_estimators=100)` cả về sai số lẫn thời gian (chỉ `1.1–1.7s` so với `67.4–105.3s`). Nguyên nhân là ma trận TF-IDF có 10.000 chiều rất thưa: mô hình tuyến tính khai thác tổng hợp trọng số từ vựng toàn cục hiệu quả, trong khi cây hồi quy chia nhánh theo từng từ đơn lẻ nên dễ overfitting trên Train (`Train R² ≈ 0.91–0.92`, `Test R² ≈ 0.39–0.44`).
3. **Phân bố sai số dự đoán:** Từ biểu đồ phân bố sai số, phần lớn sai số của `Ridge` tập trung quanh `0`, nhưng các đánh giá 1–2 sao thường bị dự đoán cao hơn thực tế (trung vị dự đoán quanh 2.4–3.0 sao) do dữ liệu bị lệch mạnh về phía 4–5 sao.

---

### 5.2. Thực nghiệm mô hình cây – Phân loại cảm xúc 3 lớp

#### a) Kết quả Train / 3-Fold CV / Validation (Phân tích Overfitting)
| Bộ dữ liệu | Mô hình | Tham số | Thời gian | CV F1 | Train Acc | Train F1 | Val Acc | Val Macro-F1 ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon** | Majority Baseline | `most_frequent` | 0.002s | 0.2739 | 0.6974 | 0.2739 | 0.6973 | 0.2739 |
| **Amazon** | Decision Tree | `max_depth=10` | 2.645s | 0.4803 | 0.8021 | 0.5945 | 0.7407 | 0.4675 |
| **Amazon** | **Decision Tree** | **`max_depth=30`** | **6.962s** | **0.5129** | **0.9416** | **0.9012** | **0.7420** | **0.5189** |
| **Amazon** | Decision Tree | `max_depth=None` | 4.579s | 0.5036 | 0.9993 | 0.9993 | 0.7040 | 0.4899 |
| **Amazon** | Random Forest | `n_estimators=50` | 3.231s | 0.4879 | 0.9986 | 0.9978 | 0.7940 | 0.5077 |
| **Amazon** | Random Forest | `n_estimators=100` | 4.394s | 0.4912 | 0.9993 | 0.9993 | 0.7947 | 0.5037 |
| **Clothing** | Majority Baseline | `most_frequent` | 0.000s | 0.2901 | 0.7706 | 0.2901 | 0.7707 | 0.2902 |
| **Clothing** | Decision Tree | `max_depth=10` | 3.487s | 0.4237 | 0.8434 | 0.6399 | 0.7560 | 0.4189 |
| **Clothing** | **Decision Tree** | **`max_depth=30`** | **4.616s** | **0.4604** | **0.9690** | **0.9455** | **0.7360** | **0.4816** |
| **Clothing** | Decision Tree | `max_depth=None` | 6.867s | 0.4528 | 1.0000 | 1.0000 | 0.7173 | 0.4802 |
| **Clothing** | Random Forest | `n_estimators=50` | 2.584s | 0.3602 | 1.0000 | 1.0000 | 0.7820 | 0.3709 |
| **Clothing** | Random Forest | `n_estimators=100` | 3.526s | 0.3464 | 1.0000 | 1.0000 | 0.7787 | 0.3545 |

#### b) Kết quả đánh giá trên tập Test (bao gồm thử nghiệm mở rộng `class_weight="balanced"`)
| Bộ dữ liệu | Mô hình | Tham số | Thời gian | Accuracy | Precision Macro | Recall Macro | Macro-F1 ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Amazon** | Majority Baseline | `most_frequent` | 0.002s | 0.6973 | 0.2324 | 0.3333 | 0.2739 |
| **Amazon** | **Decision Tree** | **`max_depth=30`** | **6.962s** | 0.7247 | **0.5139** | **0.4950** | **0.5006** |
| **Amazon** | Random Forest | `n_estimators=50` | 3.231s | **0.7813** | 0.5098 | 0.4821 | 0.4829 |
| **Amazon** | Random Forest (mở rộng) | `n_estimators=50, class_weight=balanced` | 1.884s | 0.7807 | 0.6764 | 0.4841 | 0.4877 |
| **Clothing** | Majority Baseline | `most_frequent` | 0.000s | 0.7707 | 0.2569 | 0.3333 | 0.2902 |
| **Clothing** | **Decision Tree** | **`max_depth=30`** | **4.616s** | 0.7333 | 0.4647 | **0.4533** | **0.4583** |
| **Clothing** | Random Forest | `n_estimators=50` | 2.584s | **0.7907** | **0.6684** | 0.4033 | 0.4160 |
| **Clothing** | Random Forest (mở rộng) | `n_estimators=50, class_weight=balanced` | 1.811s | 0.7813 | 0.6399 | 0.3664 | 0.3544 |

*(Chèn hình [tree_overfitting_depth.png](file:///E:/BTL_ML_N10/results/figures/tree_overfitting_depth.png), [tree_model_comparison.png](file:///E:/BTL_ML_N10/results/figures/tree_model_comparison.png) và [tree_confusion_matrices.png](file:///E:/BTL_ML_N10/results/figures/tree_confusion_matrices.png))*

#### c) Nhận xét Overfitting & Confusion Matrix
1. **Hiện tượng Overfitting theo `max_depth`:** Với Decision Tree, khi `max_depth=10` cây còn đơn giản (`Train F1 = 0.5945–0.6399`, `Val F1 = 0.4189–0.4675`). Tăng lên `max_depth=30` giúp `Val Macro-F1` đạt đỉnh (`0.5189` Amazon, `0.4816` Clothing). Khi bỏ giới hạn (`max_depth=None`), `Train Macro-F1` vọt lên `0.9993–1.0000` nhưng `Val Macro-F1` lại giảm (`0.4899` và `0.4802`), khẳng định cây đã học vẹt dữ liệu huấn luyện.
2. **Nghịch lý Accuracy vs Macro-F1 trên dữ liệu mất cân bằng:** Nhìn vào Confusion Matrix trên tập Test, `Random Forest (n_estimators=50)` đạt `Accuracy` cao nhất (`0.7813` Amazon, `0.7907` Clothing), nhưng bị lệch nặng về lớp đa số `Positive`: trên tập Amazon Test, Random Forest dự đoán **0 mẫu** thuộc lớp `Neutral` (đẩy 102 mẫu Neutral sang Positive và 25 mẫu sang Negative); trên Clothing Test chỉ đoán đúng `14/187` mẫu Neutral. Do đó `Macro-F1` của Random Forest bị kéo xuống thấp hơn `Decision Tree (max_depth=30)`.
3. **Thử nghiệm `class_weight="balanced"`:** Khi cân bằng trọng số lớp cho Random Forest, trên Amazon `Macro-F1` tăng nhẹ (`0.4829 → 0.4877`, `Precision Macro` tăng từ `0.5098 → 0.6764`), nhưng trên Clothing `Macro-F1` lại giảm (`0.4160 → 0.3544`) vì độ sâu không giới hạn khiến cây dễ bị nhiễu bởi các từ hiếm của lớp thiểu số. Điều này cho thấy các mô hình cây thuần túy trên biểu diễn TF-IDF ít phù hợp bằng mô hình tuyến tính (như Logistic Regression/Linear SVM hoặc Ridge).

---

### 5.3. Thử nghiệm mở rộng TN3 – Đánh giá chéo miền cho Ridge Regression (`alpha=1`)

| Hướng đánh giá | Mô hình | Test MAE ↓ | Test RMSE ↓ | Test R² ↑ | So với In-Domain R² |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Amazon → Clothing** | Ridge (`alpha=1`) | 0.6295 | 0.8519 | 0.4179 | Giảm 0.1337 (so với 0.5516) |
| **Clothing → Amazon** | Ridge (`alpha=1`) | 0.9951 | 1.2164 | 0.3547 | Giảm 0.2045 (so với 0.5592) |

**Nhận xét:** Mô hình `Ridge` học được nhiều từ khóa cảm xúc chung (*love, great, disappointed, returning...*) nên vẫn giữ được `R² > 0.35` khi chuyển sang lĩnh vực mới. Hướng **Amazon → Clothing** tổng quát hóa tốt hơn chiều ngược lại vì tập Clothing có văn phong đồng nhất (chủ yếu nhận xét kích cỡ/vải vóc) và tỷ lệ câu tích cực cao, trong khi tập Amazon (All Beauty) chứa nhiều từ vựng đặc thù mỹ phẩm, đánh giá rất ngắn hoặc lẫn tiếng nước ngoài không xuất hiện trong tập huấn luyện Clothing.

---

### 5.4. Phân tích các trường hợp dự đoán sai thực tế trên tập Test

Trích xuất từ các mẫu sai thực tế trong [04_regression.ipynb](file:///E:/BTL_ML_N10/notebooks/04_regression.ipynb) và [05_tree_models.ipynb](file:///E:/BTL_ML_N10/notebooks/05_tree_models.ipynb), có thể phân thành **5 nhóm nguyên nhân chính**:

| Nhóm lỗi | Ví dụ thực tế trên tập Test | Nhãn/Sao thực tế | Dự đoán của mô hình | Giải thích nguyên nhân |
| :--- | :--- | :---: | :---: | :--- |
| **1. Phủ định & lỗi chính tả từ phủ định** | *"Would not buy any other kind"* (Amazon) | 5 sao | Ridge: `1.646` sao | Cụm `"not buy"` thường xuất hiện trong các câu chê (*"would not buy again"*), nhưng ở đây lại mang nghĩa khen ngợi (*"không mua loại nào khác"*). |
| | *"I would no recommend this product."* (Amazon) | 2 sao (`Negative`) | RF: `Positive` | Người viết gõ nhầm `"no"` thay vì `"not"`, khiến TF-IDF không bắt được bigram `"not recommend"` mà chỉ bám vào từ `"recommend"`. |
| **2. Câu mỉa mai / châm biếm** | *"So small. Good for only 2-3 times use."* (Amazon) | 2 sao (`Negative`) | RF: `Positive` | Từ `"Good"` kéo mô hình về lớp tích cực dù ý nghĩa thực tế là chê sản phẩm quá nhỏ, dùng vài lần đã hết. |
| **3. Cảm xúc hỗn hợp (khen trước – chê sau)** | *"This suit was high quality, and a cute design. however, it is clearly made for a lean body type."* (Clothing) | 1 sao | Ridge: `3.601` sao | Mô hình cộng điểm từ các cụm *"high quality"*, *"cute design"*, chưa nắm được cấu trúc đối lập sau từ *"however"*. |
| | *"The wavy curls held together pretty good but the hair tangles soooooooo easily!!! I only wore them once"* (Amazon) | 3 sao (`Neutral`) | RF: `Positive` | Cụm `"pretty good"` áp đảo về trọng số trong khi vế chê phía sau xuất hiện từ kéo dài `"soooooooo"` ngoài từ điển chuẩn. |
| **4. Văn bản không nhất quán với số sao (Nhiễu nhãn)** | *"Love this top! it's pretty, unique and well made. i did size down to a small for reference and still have a slightly oversized look."* (Clothing) | 1 sao | Ridge: `4.698` sao | Nội dung đánh giá hoàn toàn tích cực nhưng người dùng chấm 1 sao (khả năng bấm nhầm sao hoặc bất mãn ngoài nội dung mô tả). |
| | *"Another useless product I do not know how to use but I gave it a high rating because it was delivered promptly..."* (Amazon) | 5 sao (`Positive`) | RF: `Negative` | Nội dung chê *"useless product"* nhưng người mua vẫn cho 5 sao vì giao hàng nhanh. |
| **5. Ngôn ngữ ngoài tiếng Anh / câu ngắn thiếu ngữ cảnh** | *"No he recibido mi Producto"* (Amazon) | 1 sao | Ridge: `4.034` sao | Đánh giá bằng tiếng Tây Ban Nha (*"Tôi chưa nhận được sản phẩm"*), các từ đều nằm ngoài từ điển TF-IDF tiếng Anh nên dự đoán trôi về giá trị chặn/trung bình cao. |

---

### 5.5. Kiểm định hạn chế gán nhãn gián tiếp qua 200 mẫu gán nhãn thủ công

Để đánh giá mức độ tin cậy của quy tắc gán nhãn cảm xúc gián tiếp từ số sao (`1–2 → Negative`, `3 → Neutral`, `4–5 → Positive`), nhóm đã gán nhãn thủ công độc lập 200 mẫu (100 Amazon + 100 Clothing) tại [manual_label_check_200.csv](file:///E:/BTL_ML_N10/data/processed/manual_label_check_200.csv). Kết quả đối chiếu giữa nhãn tự động (`sentiment`) và nhãn gán tay (`manual_sentiment`):

| Phạm vi kiểm tra | Số mẫu | Tỷ lệ khớp (%) | Cohen's Kappa | Số mẫu lệch nhãn |
| :--- | :---: | :---: | :---: | :---: |
| **Amazon** | 100 | **92.0%** | 0.8301 | 8 |
| **Clothing** | 100 | **85.0%** | 0.6684 | 15 |
| **Tổng cộng** | **200** | **88.5%** | **0.7527** | **23 (11.5%)** |

**Phân tích 23 ca lệch nhãn (11.5%):**
- Trong 23 trường hợp không khớp, phần lớn (**15/23 ca**) là đánh giá mang nhãn tự động `Positive` (4–5 sao) nhưng khi đọc nội dung thực tế lại thuộc nhóm phàn nàn `Negative` (5 ca) hoặc pha trộn khen–chê `Neutral` (10 ca) — ví dụ: *"These are more comfy than the originals but dont hold in the heat at all."* (5 sao, gán tay `Negative`).
- Ngoài ra có `6/23` ca mang nhãn tự động `Neutral` (3 sao) nhưng thiên hẳn về chê (`5` ca `Negative`) hoặc khen (`1` ca `Positive`), và `2/23` ca 1–2 sao mang ý trung lập (`Neutral`).
- **Kết luận cho thực nghiệm:** Mức đồng thuận `88.5%` (Kappa `0.7527`) cho thấy phương pháp gán nhãn từ số sao đủ tin cậy để huấn luyện mô hình quy mô lớn, nhưng tỷ lệ nhiễu nhãn khoảng `11.5%` (đặc biệt trên Clothing là `15%`) lý giải trực tiếp nguyên nhân nhóm lỗi *"văn bản không nhất quán với số sao"* và giới hạn trần của các chỉ số `Macro-F1` / `R²`.

