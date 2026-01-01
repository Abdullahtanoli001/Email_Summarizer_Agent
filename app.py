import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ✅ SET CACHE TO D DRIVE BEFORE ANY IMPORTS
os.environ['HF_HOME'] = 'D:/huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:/huggingface_cache'
os.environ['HF_DATASETS_CACHE'] = 'D:/huggingface_cache'
os.environ['TORCH_HOME'] = 'D:/torch_cache'

import streamlit as st
import base64
import pickle
from transformers import pipeline
from googleapiclient.discovery import build
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from slack_sdk import WebClient
import time
from datetime import datetime
import pandas as pd

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="AI Email Summarizer",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);}
.card {background: rgba(255,255,255,0.95); border-radius:20px; padding:30px;
box-shadow:0 8px 32px rgba(0,0,0,0.1); margin:20px 0;}
.main-header {text-align:center;color:white;font-size:3em;font-weight:bold;}
.sub-header {text-align:center;color:white;font-size:1.2em;}
.stButton>button {background:linear-gradient(90deg,#667eea,#764ba2);
color:white;border-radius:25px;font-weight:bold;width:100%;}
.metric-card {background:linear-gradient(135deg,#667eea,#764ba2);
color:white;border-radius:15px;padding:20px;text-align:center;}
</style>
""", unsafe_allow_html=True)

# ==========================================
# SESSION STATE
# ==========================================
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'emails_fetched' not in st.session_state:
    st.session_state.emails_fetched = []
if 'summary' not in st.session_state:
    st.session_state.summary = ""

# ==========================================
# CORE FUNCTIONS
# ==========================================
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_emails(email_texts, summarizer):
    if not email_texts:
        return "No emails to summarize"
    text = "\n\n".join(email_texts)[:1024]
    result = summarizer(text, max_length=150, min_length=30, do_sample=False)
    return result[0]["summary_text"]

def fetch_unread_emails():
    creds = None
    if os.path.exists('token.pkl'):
        with open('token.pkl', 'rb') as token:
            creds = pickle.load(token)

    if not creds or not creds.valid:
        return None, "Authentication required"

    service = build('gmail', 'v1', credentials=creds)
    results = service.users().messages().list(
        userId='me', labelIds=['UNREAD'], maxResults=10
    ).execute()

    messages = results.get('messages', [])
    emails = []

    for msg in messages:
        txt = service.users().messages().get(
            userId='me', id=msg['id'], format='full'
        ).execute()
        payload = txt['payload']
        headers = payload.get('headers', [])
        subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')

        body = ""
        parts = payload.get('parts', [])
        for part in parts:
            if part['mimeType'] == 'text/plain':
                data = part['body'].get('data')
                if data:
                    body += base64.urlsafe_b64decode(data).decode()

        if body:
            emails.append(f"Subject: {subject}\n{body[:300]}")

    return emails, "Success"

def send_to_slack(message):
    client = WebClient(token=os.getenv("SLACK_TOKEN"))
    client.chat_postMessage(
        channel=os.getenv("SLACK_CHANNEL", "#general"),
        text=message
    )

# ==========================================
# UI
# ==========================================
st.markdown('<h1 class="main-header">📧 AI Email Summarizer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Automate your email workflow with AI</p>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🚀 Quick Start", "📧 Emails", "📊 Analytics"])

with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload credentials.json", type="json")
    if uploaded_file:
        with open("credentials.json", "wb") as f:
            f.write(uploaded_file.getvalue())
        st.success("Credentials uploaded")

    if st.button("Authenticate Gmail"):
        flow = InstalledAppFlow.from_client_secrets_file(
            'credentials.json', SCOPES,
            redirect_uri='urn:ietf:wg:oauth:2.0:oob'
        )
        auth_url, _ = flow.authorization_url(prompt='consent')
        st.code(auth_url)
        code = st.text_input("Enter auth code")
        if code:
            flow.fetch_token(code=code)
            with open('token.pkl', 'wb') as token:
                pickle.dump(flow.credentials, token)
            st.session_state.authenticated = True
            st.success("Authenticated")

    if st.button("Fetch Emails"):
        emails, status = fetch_unread_emails()
        if emails:
            st.session_state.emails_fetched = emails
            st.success(f"Fetched {len(emails)} emails")

    if st.button("Summarize Emails"):
        summarizer = load_summarizer()
        st.session_state.summary = summarize_emails(
            st.session_state.emails_fetched, summarizer
        )
        st.success("Summary generated")

    if st.button("Send to Slack"):
        send_to_slack(f"📧 Email Summary:\n\n{st.session_state.summary}")
        st.success("Sent to Slack")

    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    for i, email in enumerate(st.session_state.emails_fetched, 1):
        with st.expander(f"Email {i}"):
            st.text(email)
    if st.session_state.summary:
        st.markdown("### Summary")
        st.info(st.session_state.summary)

with tab3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.metric("Emails", len(st.session_state.emails_fetched))
    st.metric("Summary Generated", bool(st.session_state.summary))
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown("<center>Made with ❤️ using Streamlit & AI</center>", unsafe_allow_html=True)
