import joblib
import streamlit as st
from src.preprocessing import PROJECT_ROOT, clean_text

st.set_page_config(page_title='Review Lab · Nhóm 10', page_icon='📊', layout='centered')
DOMAINS = {'Mỹ phẩm · Amazon': 'amazon', 'Thời trang · Clothing': 'clothing'}
LABELS = ['Tiêu cực', 'Trung lập', 'Tích cực']


@st.cache_resource
def load_models(domain):
    folder = PROJECT_ROOT / 'models'
    return (joblib.load(folder / f'best_sentiment_{domain}.joblib'),
            joblib.load(folder / f'best_regressor_{domain}.joblib'))


st.caption('HỌC MÁY   /   NHÓM 10')
st.title('Phân tích đánh giá sản phẩm')
st.write('Chọn nhóm sản phẩm và nhập nhận xét bằng tiếng Anh.')
choice = st.radio('Nhóm sản phẩm', list(DOMAINS), horizontal=True)
review = st.text_area('Nội dung đánh giá', placeholder='The texture is light and it smells amazing.',
                      height=120, max_chars=5000)
if st.button('Phân tích', type='primary'):
    cleaned = clean_text(review)
    if not cleaned:
        st.warning('Hãy nhập nội dung đánh giá.')
        st.stop()
    try:
        classifier, regressor = load_models(DOMAINS[choice])
    except (OSError, ValueError, ImportError) as error:
        st.error(f'Không thể nạp mô hình. Kiểm tra thư mục models và phiên bản thư viện. {error}')
        st.stop()
    if any(model[0].transform([cleaned]).nnz == 0 for model in (classifier, regressor)):
        st.warning('Chưa nhận diện được từ vựng. Hãy mô tả sản phẩm cụ thể hơn bằng tiếng Anh.')
        st.stop()
    label = int(classifier.predict([cleaned])[0])
    rating = min(5.0, max(1.0, float(regressor.predict([cleaned])[0])))
    st.divider()
    left, right = st.columns(2)
    left.metric('Cảm xúc', LABELS[label])
    right.metric('Số sao dự đoán', f'{rating:.2f} / 5')
    st.caption(f'{choice}  ·  {type(classifier[-1]).__name__} + {type(regressor[-1]).__name__}')
    st.write('Hai mô hình dự đoán độc lập. Nhận xét có nhiều ý trái chiều có thể cho hai kết quả khác nhau.')
    # Exact feature contributions to the margin between the top two classes.
    import numpy as np
    vec, clf = classifier[0], classifier[-1]
    x = vec.transform([cleaned])
    top, second = np.argsort(-clf.decision_function(x)[0])[:2]
    impact = x.data * (clf.coef_[top, x.indices] - clf.coef_[second, x.indices])
    names = vec.get_feature_names_out()[x.indices]
    with st.expander('Từ nào ảnh hưởng đến dự đoán?'):
        st.write(f'So sánh {LABELS[clf.classes_[top]]} với {LABELS[clf.classes_[second]]}. '
                 'Số dương ủng hộ lớp đứng đầu, số âm ủng hộ lớp đứng thứ hai.')
        idx = np.argsort(-abs(impact))[:6]
        st.table({'Từ hoặc cụm từ': names[idx].tolist(),
                  'Đóng góp vào chênh lệch điểm': [f'{v:+.3f}' for v in impact[idx]]})
        st.caption('Chỉ hiển thị tối đa 6 đặc trưng có ảnh hưởng lớn nhất. Tổng điểm còn '
                   'phụ thuộc vào hệ số chặn và các từ khác. Các giá trị này không phải xác suất.')
