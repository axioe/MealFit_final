"""재구매·연동 화면만 단독 실행(테스트·로컬 확인용): streamlit run app/repurchase_page.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402

st.set_page_config(page_title="MealFit | 재구매 예측", layout="wide")
app.render_repurchase_page()
