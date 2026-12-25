"""Run from the repository root with python test_demo.py."""
from streamlit.testing.v1 import AppTest
def check():
    app = AppTest.from_file('app.py',default_timeout=45).run()
    for i, (review,label,score) in enumerate([
        ('Terrible quality. I will never buy this again.', 'Tiêu cực','2.26 / 5'),
        ('I love this dress. The fabric is soft and it fits perfectly.', 'Tích cực','5.00 / 5')]):
        app.radio[0].set_value(app.radio[0].options[i])
        for value in ('','zzqqxxxyyy',review):
            app.text_area[0].set_value(value)
            app.button[0].click().run()
            assert not app.exception and not app.error
            if value==review:
                assert [m.value for m in app.metric]==[label,score]
                assert len(app.table)==1
            else:
                assert len(app.warning)==1 and not app.metric
    print("6/6 demo checks passed")
if __name__=='__main__':
    check()
