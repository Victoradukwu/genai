import logging

import streamlit as st

from utils import fn

st.title('A simple t-shirt database App')
question = st.text_input("Question: ")
if question:
    try:
        res = fn(question)
        st.header('Answer:')
        st.write(res)
    except Exception as exc:
        logging.warning({'Error': exc})
        st.markdown(':red[An error occured. Ensure you have a good internet connection]')