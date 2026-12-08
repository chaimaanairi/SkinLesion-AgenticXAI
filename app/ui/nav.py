"""Page registry, shared by the entry point and by in-page links."""

from pathlib import Path

import streamlit as st

VIEWS = Path(__file__).resolve().parents[1] / "views"


def _page(name, title, icon, default=False, url_path=None):
    return st.Page(str(VIEWS / f"{name}.py"), title=title, icon=icon, default=default, url_path=url_path)


OVERVIEW = _page("overview", "Overview", ":material/home:", default=True)
CASE_EXPLORER = _page("case_explorer", "Case Explorer", ":material/biotech:")
AGENT_LAB = _page("agent_lab", "Agentic AI Lab", ":material/science:")
RESULTS = _page("results", "Research Results", ":material/monitoring:")
ARCHITECTURE = _page("architecture", "Architecture", ":material/account_tree:")
LIMITATIONS = _page("limitations", "Limitations & Future Work", ":material/policy:")
JURY_DEMO = _page("jury_demo", "Presentation", ":material/slideshow:", url_path="presentation")

PAGES = {
    "Research showcase": [OVERVIEW, CASE_EXPLORER, AGENT_LAB, RESULTS, ARCHITECTURE, LIMITATIONS],
    "Presentation": [JURY_DEMO],
}
