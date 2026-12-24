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
