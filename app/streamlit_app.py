"""
streamlit_app.py
================
Prototype Streamlit app for browsing the generated staff-pick style
insight reports, one per selected book.

Owner: feature/streamlit-app
TODO: implement once llm_report.py produces report data to display.

Run with:
    streamlit run app/streamlit_app.py
"""

import streamlit as st

st.set_page_config(page_title="Book Reviews Intelligence")
st.title("Book Reviews Intelligence")
st.caption("Helping indie bookshops choose what to shelf")
st.info("Prototype placeholder — reports will be rendered here once the pipeline is implemented.")
