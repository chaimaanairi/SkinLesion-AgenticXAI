"""SkinLesion-AgenticXAI research showcase (entry point).

Run from the project root:
    streamlit run app/showcase.py

Pages that use saved research artifacts work without the models or the API.
Only the Case Explorer loads the five models, and only its explanation buttons
call the Anthropic API. The original inspector is kept as a fallback:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SkinLesion-AgenticXAI", layout="wide",
                   initial_sidebar_state="expanded")

from app.ui.theme import inject_css  # noqa: E402

inject_css()

from app.ui.nav import PAGES  # noqa: E402

with st.sidebar:
    st.markdown("### SkinLesion-AgenticXAI")
    st.caption("From ensemble prediction to evidence-grounded, auditable explanations.")

st.navigation(PAGES).run()

with st.sidebar:
    st.divider()
    st.caption("Research prototype · not a medical device · not a diagnosis.")
