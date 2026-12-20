import os
import json
import requests
import streamlit as st
# =========================================================
# 1. CONFIGURATION
# =========================================================

API_URL = os.getenv(
    "DOCMIND_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

st.set_page_config(
    page_title="DocMind",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. SESSION STATE
# =========================================================

DEFAULTS = {
    "token": None,
    "messages": [],
    "selected_document_id": None,
    "selected_document_name": None,
    "pending_question": None,
    "confirm_delete_id": None,
    "auth_mode": "signin",
    "conversation_id": None,
    "conversation_list": [],
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value



def start_new_conversation():
    """
    Start a fresh chat while keeping the currently selected PDF.
    Do not clear the document selection.
    """

    st.session_state.messages = []
    st.session_state.conversation_id = None
    st.session_state.pending_question = None
    st.session_state.confirm_delete_id = None

    # Reset only the chat-history dropdown.
    st.session_state.pop("chat_history_selector", None)


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

.stApp {
    background: #f4f7fc;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stMain"] {
    color: #263449;
}
[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: #263449;
}
h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14243d, #1b3150);
    border-right: 1px solid #293e5c;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #edf4ff !important;
}
[data-testid="stSidebar"] .stCaption {
    color: #b3c4db !important;
}
.sidebar-brand {
    padding: 15px 5px 22px;
}
.sidebar-brand-title {
    color: #ffffff;
    font-size: 25px;
    font-weight: 800;
}
.sidebar-brand-subtitle {
    color: #b3c4db;
    font-size: 12px;
}

/* Buttons */
.stButton > button {
    background: #e9efff;
    color: #344c82 !important;
    border: 1px solid #d5e0fa;
    border-radius: 10px;
    min-height: 42px;
    font-weight: 600;
}
.stButton > button:hover {
    background: #dce8ff;
    color: #253f78 !important;
    border-color: #a9c2f5;
}
[data-testid="stSidebar"] .stButton > button {
    background: #263e5d !important;
    color: #ffffff !important;
    border: 1px solid #496383 !important;
    border-radius: 10px;
    min-height: 43px;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #365477 !important;
    color: #ffffff !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(120deg, #0d9488, #14b8a6) !important;
    color: #ffffff !important;
    border: none !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: #0f766e !important;
    color: #ffffff !important;
}
.st-key-delete_document_button button {
    background: #8b3045 !important;
    color: #ffffff !important;
    border: 1px solid #a64b5d !important;
}
.st-key-delete_document_button button:hover {
    background: #a33c53 !important;
    color: #ffffff !important;
}
.st-key-confirm_delete_button button {
    background: #b42335 !important;
    color: #ffffff !important;
    border: none !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #f4f8ff !important;
    border: 1px dashed #9aacc5 !important;
    border-radius: 12px;
    padding: 10px;
}
[data-testid="stFileUploader"] section {
    background: #ffffff !important;
    border: none !important;
}
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section * {
    color: #263449 !important;
}
[data-testid="stFileUploader"] button {
    background: #d9f5ef !important;
    color: #08796e !important;
    border: 1px solid #8ed9c9 !important;
}

/* Document selector */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #263e5d !important;
    border: 1px solid #496383 !important;
    color: #ffffff !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #ffffff !important;
}
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: #ffffff !important;
}
[data-baseweb="popover"] *,
[data-baseweb="menu"] * {
    color: #263449 !important;
}
[role="option"] {
    background: #ffffff !important;
    color: #263449 !important;
}
[role="option"]:hover {
    background: #e9f1ff !important;
}

/* Document header */
.document-header {
    background: linear-gradient(120deg, #ffffff, #f0f5ff);
    border: 1px solid #dce6f5;
    border-left: 5px solid #0d9488;
    border-radius: 15px;
    padding: 24px 27px;
    margin-bottom: 22px;
    box-shadow: 0 4px 18px rgba(35, 60, 100, 0.04);
}
.document-title {
    font-family: 'Manrope', sans-serif;
    font-size: 25px;
    font-weight: 800;
    color: #203453;
    margin: 4px 0 7px;
    overflow-wrap: anywhere;
}
.document-description {
    color: #71829c;
    font-size: 14px;
}
.section-label {
    color: #0d9488;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.3px;
    margin-bottom: 10px;
}

/* Suggestions */
.suggestion-card {
    background: #ffffff;
    border: 1px solid #dce6f5;
    border-radius: 14px;
    padding: 20px;
    min-height: 145px;
}
.suggestion-title {
    color: #203453;
    font-size: 16px;
    font-weight: 700;
    margin-top: 12px;
}
.suggestion-subtitle {
    color: #71829c;
    font-size: 13px;
    margin-top: 6px;
}

/* Chat */
[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e2e9f3;
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 13px;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] td,
[data-testid="stChatMessage"] th {
    color: #263449 !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: #edf4ff;
    border-color: #d3e3ff;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: #ffffff;
    border-left: 4px solid #0d9488;
}
[data-testid="stChatInput"] {
    background: #ffffff;
    border: 1px solid #cbd9ed;
    border-radius: 13px;
}
[data-testid="stChatInput"] textarea {
    background: #ffffff !important;
    color: #263449 !important;
    -webkit-text-fill-color: #263449 !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #8492a6 !important;
}
.stTextInput input {
    background: #ffffff !important;
    color: #263449 !important;
    -webkit-text-fill-color: #263449 !important;
    border-radius: 9px;
}

/* Other components */
[data-testid="stExpander"] {
    background: #f8faff;
    border: 1px solid #dce6f5;
    border-radius: 11px;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #263449 !important;
}
.library-item {
    background: linear-gradient(120deg, #203b5c, #294c70);
    border: 1px solid #426789;
    border-left: 4px solid #2dd4bf;
    border-radius: 10px;
    padding: 13px;
    margin-top: 12px;
}
.library-item-name {
    color: #ffffff;
    font-size: 13px;
    font-weight: 600;
    overflow-wrap: anywhere;
}
.library-item-meta {
    font-size: 11px;
    color: #c0d4e9;
    margin-top: 6px;
}
hr {
    border-color: #344b68;
}
.empty-state {
    background: #ffffff;
    border: 1px dashed #cbd9ed;
    border-radius: 14px;
    padding: 30px;
    text-align: center;
}
footer, #MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. API HELPERS
# =========================================================

def get_headers():
    return {
        "Authorization": f"Bearer {st.session_state.token}"
    }


def get_error_message(error, action="request"):
    if isinstance(error, requests.Timeout):
        return f"{action.capitalize()} timed out. Please try again."

    if isinstance(error, requests.ConnectionError):
        return (
            "Unable to connect to DocMind. "
            "Check whether the backend and database are running."
        )

    if isinstance(error, requests.HTTPError):
        response = error.response

        if response is not None:
            status_code = response.status_code

            if status_code == 401:
                if action == "login":
                    return "Invalid email or password. Please check your credentials and try again."
                return "Your session may have expired. Please sign in again."
            if status_code == 403:
                return "You don't have permission to perform this action."
            if status_code == 404:
                return "The requested document or resource was not found."
            if status_code == 422:
                return "The submitted information is invalid."
            if status_code == 429:
                return "Too many requests. Please wait and try again."
            if status_code >= 500:
                return (
                    "DocMind encountered a server error. "
                    "Check the backend terminal for details."
                )

        return f"Unable to complete {action}. Please try again."

    return f"Something went wrong during {action}."


def login_user(email, password):
    response = requests.post(
        f"{API_URL}/auth/login",
        data={
            "username": email,
            "password": password,
        },
        timeout=(10, 60),
    )
    response.raise_for_status()
    return response.json()


def register_user(email, password):
    response = requests.post(
        f"{API_URL}/auth/register",
        json={
            "email": email,
            "password": password,
        },
        timeout=(10, 60),
    )
    response.raise_for_status()
    return response.json()


def get_documents():
    response = requests.get(
        f"{API_URL}/documents",
        headers=get_headers(),
        timeout=20,
    )
    response.raise_for_status()
    data = response.json()

    if isinstance(data, dict):
        return data.get("documents", [])

    return data


def upload_document(uploaded_file):
    response = requests.post(
        f"{API_URL}/upload",
        headers=get_headers(),
        files={
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "application/pdf",
            )
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


def delete_document(document_id):
    response = requests.delete(
        f"{API_URL}/documents/{document_id}",
        headers=get_headers(),
        timeout=30,
    )
    response.raise_for_status()

    if response.content:
        return response.json()

    return {}


def ask_document(question, document_id):
    response = requests.post(
        f"{API_URL}/query",
        headers=get_headers(),
        json={
            "question": question,
            "document_id": document_id,
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()

def stream_document_answer(question, document_id, stream_state):
    """
    Read Server-Sent Events from the backend.
    Stream answer tokens and collect sources separately.
    """

    url = f"{API_URL}/query/stream"

    payload = {
        "question": question,
        "document_id": document_id,
    }

    received_done_event = False

    with requests.post(
        url,
        headers=get_headers(),
        json=payload,
        stream=True,
        timeout=(15, 300),
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):

            if not line:
                continue

            if isinstance(line, bytes):
                line = line.decode("utf-8")

            if not line.startswith("data:"):
                continue

            event_data = line[5:].strip()

            if not event_data:
                continue

            event = json.loads(event_data)

            event_type = event.get("type")

            if event_type == "token":

                token = event.get("content", "")

                if token:
                    yield token

            elif event_type == "sources":

                stream_state["sources"] = event.get(
                    "sources",
                    [],
                )

            elif event_type == "done":

                received_done_event = True
                break

            elif event_type == "error":

                raise RuntimeError(
                    event.get(
                        "message",
                        "The answer could not be generated.",
                    )
                )

    if not received_done_event:
        raise RuntimeError(
            "The connection ended before the answer completed. "
            "Please try again."
        )


def render_sources(sources):

    if not sources:
        return

    with st.expander(
        f"📚 View sources ({len(sources)})",
        expanded=False,
    ):

        for index, source in enumerate(sources, 1):

            if not isinstance(source, dict):
                st.write(source)
                continue

            filename = source.get(
                "filename",
                "Uploaded document",
            )

            pages = source.get("pages") or []
            page_number = source.get("page_number")
            chunk_type = source.get("chunk_type")
            relevance = source.get("relevance_score")
            source_text = source.get("source_text", "")

            with st.container(border=True):

                st.markdown(
                    f"**{index}. {filename}**"
                )

                metadata = []

                if pages:
                    metadata.append(
                        "Pages: " + ", ".join(map(str, pages))
                    )
                elif page_number is not None:
                    metadata.append(
                        f"Page: {page_number}"
                    )

                if chunk_type:
                    metadata.append(
                        f"Type: {chunk_type}"
                    )

                if relevance is not None:
                    try:
                        metadata.append(
                            f"Relevance: {float(relevance):.3f}"
                        )
                    except (TypeError, ValueError):
                        pass

                if metadata:
                    st.caption(" · ".join(metadata))

                if source_text:
                    st.markdown("**Extracted evidence**")

                    display_text = str(source_text).strip()

                    if len(display_text) > 1500:
                        display_text = display_text[:1500] + "..."

                    st.text(display_text)

# =========================================================
# PERSISTENT CHAT HISTORY HELPERS
# =========================================================

def create_conversation(title="New conversation"):
    response = requests.post(
        f"{API_URL}/conversations",
        headers=get_headers(),
        json={
            "title": title,
            "document_id": st.session_state.selected_document_id,
        },
        timeout=30,
    )

    response.raise_for_status()
    return response.json()


def get_conversations():
    response = requests.get(
        f"{API_URL}/conversations",
        headers=get_headers(),
        timeout=30,
    )

    response.raise_for_status()

    return response.json().get(
        "conversations",
        [],
    )


def get_conversation_messages(conversation_id):
    response = requests.get(
        f"{API_URL}/conversations/{conversation_id}/messages",
        headers=get_headers(),
        timeout=30,
    )

    response.raise_for_status()
    return response.json()


def save_chat_message(
    conversation_id,
    role,
    content,
    sources=None,
    document_id=None,
):
    response = requests.post(
        f"{API_URL}/conversations/{conversation_id}/messages",
        headers=get_headers(),
        json={
            "role": role,
            "content": content,
            "message_metadata": {
                "sources": sources or [],
                "document_id": document_id,
            },
        },
        timeout=30,
    )

    response.raise_for_status()
    return response.json()
# =========================================================
# 5. AUTHENTICATION SCREEN - SIGN IN / SIGN UP
# =========================================================

if not st.session_state.token:

    if st.session_state.auth_mode not in ["signin", "signup"]:
        st.session_state.auth_mode = "signin"

    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.html("""
        <div style="
            background: linear-gradient(145deg, #14243d, #254969);
            border-radius: 20px;
            padding: 45px 35px;
            min-height: 490px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            color: white;
            font-family: sans-serif;
        ">
            <div style="
                display: flex;
                align-items: center;
                gap: 12px;
                margin-bottom: 55px;
            ">
                <div style="
                    width: 48px;
                    height: 48px;
                    background: #0d9488;
                    border-radius: 13px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-size: 25px;
                    font-weight: 800;
                    color: white;
                ">D</div>
                <span style="
                    font-size: 28px;
                    font-weight: 800;
                    color: white;
                    letter-spacing: -1px;
                ">DocMind</span>
            </div>

            <div style="
                color: #5eead4;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 2px;
                margin-bottom: 18px;
            ">AI DOCUMENT INTELLIGENCE</div>

            <div style="
                font-size: 37px;
                font-weight: 800;
                line-height: 1.25;
                margin-bottom: 18px;
                color: white;
            ">Think beyond<br>documents.</div>

            <div style="
                font-size: 15px;
                line-height: 1.8;
                color: #c5d5e8;
                max-width: 400px;
            ">
                Turn your documents into knowledge.
                Upload PDFs, explore information, and get
                intelligent answers with AI.
            </div>

            <div style="
                margin-top: 45px;
                color: #d7e7f5;
                font-size: 13px;
                line-height: 2.5;
            ">
                ✦ Intelligent document search<br>
                ✦ AI-powered question answering<br>
                ✦ Secure personal workspace
            </div>
        </div>
        """)

    with right:
        st.markdown("<div style='height:35px'></div>", unsafe_allow_html=True)

        with st.container(border=True):

            if st.session_state.auth_mode == "signin":

                st.markdown(
                    "<h2 style='color:#203453;'>Welcome back</h2>",
                    unsafe_allow_html=True,
                )

                st.caption(
                    "Sign in to continue to your DocMind workspace."
                )

                with st.form("login_form"):
                    email = st.text_input(
                        "Email address",
                        placeholder="you@example.com",
                    )

                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password",
                    )

                    submitted = st.form_submit_button(
                        "Sign in",
                        type="primary",
                        use_container_width=True,
                    )

                if submitted:

                    if not email.strip() or not password:
                        st.warning("Enter your email and password.")

                    else:
                        try:
                            with st.spinner("Signing in..."):
                                result = login_user(
                                    email.strip(),
                                    password,
                                )

                            access_token = result.get("access_token")

                            if not access_token:
                                st.error(
                                    "Login response did not contain "
                                    "an access token."
                                )
                            else:
                                st.session_state.token = access_token

                                st.session_state.messages = []
                                st.session_state.conversation_id = None
                                st.session_state.pending_question = None

                                st.session_state.pop(
                                    "chat_history_selector",
                                    None,
                                )

                                start_new_conversation()
                                st.rerun()

                        except requests.RequestException as error:
                            st.error(get_error_message(error, "login"))

                st.divider()

                st.caption("Don't have a DocMind account?")

                if st.button(
                    "Create an account",
                    use_container_width=True,
                ):
                    st.session_state.auth_mode = "signup"
                    st.rerun()

            else:

                st.markdown(
                    "<h2 style='color:#203453;'>Create your account</h2>",
                    unsafe_allow_html=True,
                )

                st.caption(
                    "Join DocMind and start exploring your documents."
                )

                with st.form("signup_form"):

                    signup_email = st.text_input(
                        "Email address",
                        placeholder="you@example.com",
                    )

                    signup_password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Create a password",
                    )

                    confirm_password = st.text_input(
                        "Confirm password",
                        type="password",
                        placeholder="Re-enter your password",
                    )

                    signup_submitted = st.form_submit_button(
                        "Create account",
                        type="primary",
                        use_container_width=True,
                    )

                if signup_submitted:

                    if (
                        not signup_email.strip()
                        or not signup_password
                        or not confirm_password
                    ):
                        st.warning("Please complete all fields.")

                    elif len(signup_password) < 8:
                        st.warning(
                            "Password must contain at least 8 characters."
                        )

                    elif len(signup_password) > 128:
                        st.warning(
                            "Password cannot exceed 128 characters."
                        )

                    elif signup_password != confirm_password:
                        st.error("Passwords do not match.")

                    else:
                        try:
                            with st.spinner("Creating your account..."):
                                register_user(
                                    signup_email.strip(),
                                    signup_password,
                                )

                            st.success(
                                "Account created successfully! "
                                "Please sign in."
                            )

                            st.session_state.auth_mode = "signin"
                            st.rerun()

                        except requests.RequestException as error:
                            st.error(
                                get_error_message(
                                    error,
                                    "registration",
                                )
                            )

                st.divider()

                st.caption("Already have a DocMind account?")

                if st.button(
                    "Back to sign in",
                    use_container_width=True,
                ):
                    st.session_state.auth_mode = "signin"
                    st.rerun()

    st.stop()


# =========================================================
# 6. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <div style="font-size:30px;">📄</div>
        <div class="sidebar-brand-title">DocMind</div>
        <div class="sidebar-brand-subtitle">
            Your AI document workspace
        </div>
    </div>
    """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # NEW CONVERSATION
    # -----------------------------------------------------

    if st.button(
        "＋  New conversation",
        use_container_width=True,
        key="new_conversation_button",
    ):

        start_new_conversation()

        st.session_state.pop(
            "chat_history_selector",
            None,
        )

        st.rerun()

    st.divider()

    # -----------------------------------------------------
    # CHAT HISTORY
    # -----------------------------------------------------

    st.markdown("##### CHAT HISTORY")

    try:
        conversations = get_conversations()

        conversation_options = {
            "— New conversation —": None
        }

        for conversation in conversations:

            conversation_id = conversation.get("conversation_id")

            title = conversation.get(
                "title",
                "Untitled conversation",
            )

            if conversation_id is None:
                continue

            label = f"💬 {title}"

            # Make labels unique.
            if label in conversation_options:
                label = f"{label} ({str(conversation_id)[:8]})"

            conversation_options[label] = conversation_id

        history_labels = list(conversation_options.keys())

        # Select currently active conversation if available.
        matching_history_index = next(
            (
                index
                for index, label in enumerate(history_labels)
                if conversation_options[label] is not None
                and str(conversation_options[label])
                == str(st.session_state.conversation_id)
            ),
            0,
        )

        selected_history_label = st.selectbox(
            "Chat history",
            history_labels,
            index=matching_history_index,
            label_visibility="collapsed",
            key="chat_history_selector",
        )

        selected_conversation_id = conversation_options[
            selected_history_label
        ]

        # Load the selected conversation only when it changes.
        if (
            selected_conversation_id is not None
            and str(selected_conversation_id)
            != str(st.session_state.conversation_id)
        ):

            try:
                with st.spinner("Loading conversation..."):

                    chat_data = get_conversation_messages(
                        selected_conversation_id
                    )

                saved_messages = chat_data.get(
                    "messages",
                    [],
                )

                restored_messages = []

                for saved_message in saved_messages:

                    role = saved_message.get("role")
                    content = saved_message.get("content", "")

                    if role not in ["user", "assistant"]:
                        continue

                    sources = saved_message.get("sources", [])

                    restored_messages.append({
                        "role": role,
                        "content": content,
                        "sources": sources,
                        "document_id": saved_message.get("document_id"),
                    })

                st.session_state.conversation_id = (
                    selected_conversation_id
                )

                st.session_state.messages = restored_messages

                st.session_state.pending_question = None

                st.rerun()

            except requests.RequestException as error:
                st.error(
                    get_error_message(
                        error,
                        "conversation loading",
                    )
                )

    except requests.RequestException as error:
        st.warning(
            get_error_message(
                error,
                "chat history",
            )
        )

    st.divider()

    # -----------------------------------------------------
    # UPLOAD DOCUMENT
    # -----------------------------------------------------

    st.markdown("##### UPLOAD DOCUMENT")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        label_visibility="collapsed",
        key="pdf_uploader",
    )

    if st.button(
        "Upload PDF",
        use_container_width=True,
        type="primary",
        disabled=uploaded_file is None,
        key="upload_pdf_button",
    ):

        try:
            with st.spinner("Processing your document..."):

                result = upload_document(uploaded_file)

            new_document_id = result.get(
                "document_id",
                result.get("id"),
            )

            if not new_document_id:

                st.error(
                    "Upload response did not contain a document ID. "
                    "Check the backend upload response."
                )

            else:

                st.session_state.selected_document_id = (
                    new_document_id
                )

                st.session_state.selected_document_name = (
                    result.get(
                        "filename",
                        uploaded_file.name,
                    )
                )

                # Reset active chat for the new document.
                # Existing saved conversations remain in the database.
                start_new_conversation()

                st.session_state.pending_question = None
                st.session_state.confirm_delete_id = None

                st.session_state.pop(
                    "document_selector",
                    None,
                )

                st.session_state.pop(
                    "chat_history_selector",
                    None,
                )

                st.success("Document uploaded successfully!")

                st.rerun()

        except requests.RequestException as error:
            st.error(
                get_error_message(
                    error,
                    "document upload",
                )
            )

    st.divider()

    # -----------------------------------------------------
    # DOCUMENT LIBRARY
    # -----------------------------------------------------

    st.markdown("##### DOCUMENT LIBRARY")

    try:

        documents = get_documents()

        document_options = {
            "— Select a document —": (None, None)
        }

        for document in documents:

            doc_id = document.get(
                "document_id",
                document.get("id"),
            )

            filename = document.get(
                "filename",
                document.get("name", "Untitled PDF"),
            )

            if doc_id is not None:

                label = f"📄 {filename}"

                if label in document_options:
                    label = (
                        f"{label} ({str(doc_id)[:8]})"
                    )

                document_options[label] = (
                    doc_id,
                    filename,
                )

        labels = list(document_options.keys())

        matching_document_index = next(
            (
                index
                for index, label in enumerate(labels)
                if document_options[label][0] is not None
                and str(document_options[label][0])
                == str(st.session_state.selected_document_id)
            ),
            0,
        )

        selected_document_label = st.selectbox(
            "Select a document",
            labels,
            index=matching_document_index,
            label_visibility="collapsed",
            key="document_selector",
        )

        selected_id, selected_name = document_options[
            selected_document_label
        ]

        # Switch document.

        if (
            str(selected_id)
            != str(st.session_state.selected_document_id)
        ):

            st.session_state.selected_document_id = selected_id
            st.session_state.selected_document_name = selected_name

            # Reset chat only; keep the newly selected document.
            st.session_state.messages = []
            st.session_state.conversation_id = None
            st.session_state.pending_question = None
            st.session_state.confirm_delete_id = None

            st.session_state.pop("chat_history_selector", None)

            st.rerun()

        if selected_id is not None:

            selected_info = next(
                (
                    doc
                    for doc in documents
                    if str(
                        doc.get(
                            "document_id",
                            doc.get("id"),
                        )
                    ) == str(selected_id)
                ),
                {},
            )

            st.markdown(
                f"""
                <div class="library-item">
                    <div class="library-item-name">
                        📑 {selected_name}
                    </div>
                    <div class="library-item-meta">
                        {selected_info.get("chunk_count", 0)} chunks
                        &nbsp; · &nbsp;
                        {selected_info.get("status", "READY")}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(
                "🗑️ Delete selected document",
                key="delete_document_button",
                use_container_width=True,
            ):

                st.session_state.confirm_delete_id = selected_id

            if (
                str(st.session_state.confirm_delete_id)
                == str(selected_id)
            ):

                st.warning(
                    f"Are you sure you want to delete "
                    f"'{selected_name}'? "
                    "This action cannot be undone."
                )

                confirm_col, cancel_col = st.columns(2)

                with confirm_col:

                    if st.button(
                        "Yes, delete",
                        key="confirm_delete_button",
                        use_container_width=True,
                    ):

                        try:

                            with st.spinner("Deleting document..."):

                                delete_document(selected_id)

                            # st.session_state.selected_document_id = None

                            # st.session_state.selected_document_name = None

                            start_new_conversation()

                            st.session_state.pending_question = None

                            st.session_state.confirm_delete_id = None

                            st.session_state.pop(
                                "document_selector",
                                None,
                            )

                            st.session_state.pop(
                                "chat_history_selector",
                                None,
                            )

                            st.success(
                                "Document deleted successfully."
                            )

                            st.rerun()

                        except requests.RequestException as error:

                            st.error(
                                get_error_message(
                                    error,
                                    "document deletion",
                                )
                            )

                with cancel_col:

                    if st.button(
                        "Cancel",
                        key="cancel_delete_button",
                        use_container_width=True,
                    ):

                        st.session_state.confirm_delete_id = None

                        st.rerun()

        else:

            st.caption(
                "No document selected. "
                "Choose a PDF to start chatting."
            )

    except requests.RequestException as error:

        st.warning(
            get_error_message(
                error,
                "document library",
            )
        )

    st.divider()

    # -----------------------------------------------------
    # SIGN OUT
    # -----------------------------------------------------

    if st.button(
        "↪  Sign out",
        use_container_width=True,
    ):

        for key, value in DEFAULTS.items():
            st.session_state[key] = value

        st.session_state.pop(
            "document_selector",
            None,
        )

        st.session_state.pop(
            "chat_history_selector",
            None,
        )

        st.rerun()

    st.markdown("""
    <div style="
        text-align:center;
        color:#b3c4db;
        font-size:11px;
        padding-top:18px;
    ">
        DOCMIND · AI DOCUMENT INTELLIGENCE
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 7. MAIN CONTENT - EMPTY STATE
# =========================================================

if not st.session_state.selected_document_id:

    st.markdown("""
    <div class="document-header">
        <div class="section-label">YOUR WORKSPACE</div>
        <div class="document-title">Welcome to DocMind</div>
        <div class="document-description">
            Your documents, your questions, one intelligent workspace.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Get started")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="suggestion-card">
            <div style="font-size:25px;">📤</div>
            <div class="suggestion-title">Upload a PDF</div>
            <div class="suggestion-subtitle">
                Add your document to the library.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="suggestion-card">
            <div style="font-size:25px;">🔍</div>
            <div class="suggestion-title">Explore content</div>
            <div class="suggestion-subtitle">
                Extract and understand information.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="suggestion-card">
            <div style="font-size:25px;">💬</div>
            <div class="suggestion-title">Chat with documents</div>
            <div class="suggestion-subtitle">
                Ask questions and discover answers.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Upload a PDF or select an existing document from the sidebar."
    )

    st.stop()


# =========================================================
# 8. DOCUMENT HEADER
# =========================================================

st.markdown(
    f"""
    <div class="document-header">
        <div class="section-label">DOCUMENT CHAT</div>
        <div class="document-title">
            📑 {st.session_state.selected_document_name or "Your document"}
        </div>
        <div class="document-description">
            Ask questions and get answers grounded in your PDF.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 9. SUGGESTED QUESTIONS
# =========================================================

if not st.session_state.messages:

    st.markdown("### What would you like to know?")

    suggestions = [
        (
            "📝 Summarize document",
            "Give me a summary of this document.",
        ),
        (
            "💡 Key information",
            "What are the most important points?",
        ),
    ]

    cols = st.columns(3)

    for index, (label, question_text) in enumerate(suggestions):

        with cols[index]:

            if st.button(
                label,
                use_container_width=True,
                key=f"suggestion_{index}",
            ):

                st.session_state.pending_question = question_text

                st.rerun()


# =========================================================
# 10. CHAT HISTORY DISPLAY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            render_sources(message["sources"])

# =========================================================
# 11. CHAT INPUT
# =========================================================

question = st.chat_input(
    "Ask something about your document..."
)

if not question and st.session_state.pending_question:

    question = st.session_state.pending_question

    st.session_state.pending_question = None


# =========================================================
# 12. PROCESS QUESTION AND SAVE CHAT HISTORY
# =========================================================

if question:

    # -----------------------------------------------------
    # 12.1 CREATE CONVERSATION IF NEEDED
    # -----------------------------------------------------

    if not st.session_state.conversation_id:

        try:

            conversation = create_conversation(
                title=question[:60],
            )

            new_conversation_id = conversation.get("conversation_id")

            if not new_conversation_id:
                st.error(f"Invalid conversation response: {conversation}")
                st.stop()

            st.session_state.conversation_id = new_conversation_id

            if not new_conversation_id:

                st.error(
                    "Backend did not return a conversation ID. "
                    "Cannot save this chat."
                )

                st.stop()

            st.session_state.conversation_id = (
                new_conversation_id
            )

            # Refresh history selectbox on next rerun.
            st.session_state.pop(
                "chat_history_selector",
                None,
            )

        except requests.RequestException as error:

            st.error(
                get_error_message(
                    error,
                    "conversation creation",
                )
            )

            st.stop()

    conversation_id = st.session_state.conversation_id

    # -----------------------------------------------------
    # 12.2 DISPLAY USER QUESTION
    # -----------------------------------------------------

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):

        st.markdown(question)

    # -----------------------------------------------------
    # 12.3 SAVE USER MESSAGE TO DATABASE
    # -----------------------------------------------------

    try:

        save_chat_message(
            conversation_id=conversation_id,
            role="user",
            content=question,
            sources=[],
            document_id=st.session_state.selected_document_id,
        )

    except requests.RequestException as error:

        st.error(
            get_error_message(
                error,
                "saving user message",
            )
        )

        # Do not continue to ask the LLM if persistence failed.
        st.stop()

    # -----------------------------------------------------
    # 12.4 STREAM ANSWER FROM RAG BACKEND
    # -----------------------------------------------------

    with st.chat_message("assistant"):

        stream_state = {
            "sources": [],
        }

        try:

            with st.status(
                "Searching your document and generating an answer...",
                expanded=False,
            ) as status:

                answer = st.write_stream(
                    stream_document_answer(
                        question,
                        st.session_state.selected_document_id,
                        stream_state,
                    )
                )

                status.update(
                    label="Answer generated",
                    state="complete",
                    expanded=False,
                )

            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError(
                    "The backend returned an empty answer."
                )

            answer = answer.strip()

            sources = stream_state["sources"]

            render_sources(sources)

            save_chat_message(
                conversation_id=conversation_id,
                role="assistant",
                content=answer,
                sources=sources,
                document_id=st.session_state.selected_document_id,
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

        except requests.RequestException as error:

            st.error(
                get_error_message(
                    error,
                    "streaming or saving the assistant response",
                )
            )

        except Exception as error:

            st.error(
                f"Unable to complete the response: {error}"
            )

            # -------------------------------------------------
            # 12.5 SAVE ASSISTANT MESSAGE TO DATABASE
            # -------------------------------------------------

            save_chat_message(
                conversation_id=conversation_id,
                role="assistant",
                content=answer,
                sources=sources,
                document_id=st.session_state.selected_document_id,
            )

            # -------------------------------------------------
            # UPDATE STREAMLIT SESSION STATE
            # -------------------------------------------------

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

        except requests.RequestException as error:

            st.warning(
                get_error_message(
                    error,
                    "question processing or saving assistant response",
                )
            )

        