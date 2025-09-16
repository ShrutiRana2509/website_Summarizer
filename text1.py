import time
import validators
import streamlit as st
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import UnstructuredURLLoader

# ------------------ STREAMLIT APP CONFIG ------------------
st.set_page_config(
    page_title="🦜 LangChain Website Summarizer",
    page_icon="🦜",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ SIDEBAR ------------------
with st.sidebar:
    st.header("Instructions")
    st.write("""
    1. Enter a valid website URL in the input field.  
    2. Click 'Summarize Website Content'.  
    3. The app will fetch the website content and generate a concise summary.
    """)
    st.write("💡 Make sure the URL starts with `https://` or `http://`.")
    st.divider()

# ------------------ HEADER ------------------
st.markdown("<h1 style='text-align: center; color: #1f77b4;'>🦜 LangChain Website Summarizer</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: #555;'>Generate professional summaries of any website content in seconds</h4>", unsafe_allow_html=True)
st.divider()

# ------------------ DEFAULT API KEY ------------------
GROQ_API_KEY = "Your_api_key"

# ------------------ LLM ------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=GROQ_API_KEY
)

# ------------------ PROMPT TEMPLATE ------------------
prompt_template = """
Provide a clear and concise summary of the following website content in a professional tone:
Content: {text}
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

# ------------------ WEBSITE INPUT ------------------
website_url = st.text_input("Enter Website URL here", label_visibility="collapsed", placeholder="https://example.com")

# ------------------ SUMMARIZE BUTTON ------------------
if st.button("Summarize Website Content", type="primary"):
    if not website_url.strip():
        st.error("Please provide the website URL to summarize")
    elif not validators.url(website_url):
        st.error("⚠️ Enter a valid website URL (e.g., https://example.com)")
    else:
        try:
            with st.spinner("Fetching content and generating summary..."):
                # Load website content
                loader = UnstructuredURLLoader(
                    urls=[website_url],
                    ssl_verify=True,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/116.0.0.0 Safari/537.36"
                        )
                    }
                )
                docs = loader.load()

                if not docs:
                    st.warning("⚠️ No content could be fetched from this website.")
                    st.stop()

                # Summarization Chain
                chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)

                # Retry logic for API connection issues
                output_summary = None
                for attempt in range(3):
                    try:
                        output_summary = chain.run(docs)
                        break
                    except Exception:
                        if attempt < 2:
                            time.sleep(2)
                        else:
                            raise

                # ------------------ DISPLAY RESULT ------------------
                st.success("✅ Summary Generated Successfully!")
                st.divider()
                st.subheader(" Website Summary")
                st.text_area(
                    label="",
                    value=output_summary,
                    height=300,
                    max_chars=None
                )
                st.markdown("---")
                st.info("💡 Tip: Copy this summary for reports, presentations, or research.")

        except Exception as e:
            st.error("❌ An error occurred while summarizing the website content:")
            st.exception(e)
