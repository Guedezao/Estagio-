import streamlit as st
import ollama
import time

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --- CONFIG ---
st.set_page_config(
    page_title="Fake Chat GPT",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- DESIGN / CSS ---
st.markdown(
    """
    <style>
        :root {
            --bg: #090d14;
            --panel: #111722;
            --panel-soft: #151c28;
            --border: rgba(255, 255, 255, 0.08);
            --text: #f5f7fb;
            --muted: #98a2b3;
            --accent: #7c5cff;
            --accent-soft: rgba(124, 92, 255, 0.14);
            --success: #57d9a3;
        }

        .stApp {
            background:
                radial-gradient(
                    circle at 78% 0%,
                    rgba(124, 92, 255, 0.12),
                    transparent 30%
                ),
                var(--bg);
            color: var(--text);
        }

        #MainMenu,
        footer,
        .stDeployButton {
            visibility: hidden;
        }

        header {
            background: transparent !important;
        }

        .block-container {
            max-width: 1080px;
            padding-top: 2.5rem;
            padding-bottom: 7rem;
        }

        [data-testid="stSidebar"] {
            background: #111620;
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.6rem;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            letter-spacing: -0.02em;
        }

        .sidebar-text {
            color: var(--muted);
            font-size: 0.86rem;
            line-height: 1.55;
            margin: 0.2rem 0 1.2rem 0;
        }

        .hero {
            background: linear-gradient(
                135deg,
                rgba(20, 27, 40, 0.96),
                rgba(15, 20, 30, 0.92)
            );
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 28px 30px;
            margin-bottom: 1.4rem;
            box-shadow: 0 20px 55px rgba(0, 0, 0, 0.22);
        }

        .hero-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }

        .hero h1 {
            margin: 0;
            color: var(--text);
            font-size: clamp(2rem, 4vw, 2.75rem);
            letter-spacing: -0.045em;
            line-height: 1.05;
        }

        .hero p {
            margin: 0.75rem 0 0 0;
            color: var(--muted);
            font-size: 0.98rem;
        }

        .model-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.55rem 0.8rem;
            border-radius: 999px;
            border: 1px solid rgba(87, 217, 163, 0.22);
            background: rgba(87, 217, 163, 0.10);
            color: #7be0b8;
            font-size: 0.82rem;
            white-space: nowrap;
        }

        .model-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--success);
            box-shadow: 0 0 12px rgba(87, 217, 163, 0.8);
        }

        .welcome-card {
            border: 1px dashed rgba(255, 255, 255, 0.12);
            background: rgba(17, 23, 34, 0.55);
            border-radius: 18px;
            padding: 1.1rem 1.2rem;
            color: var(--muted);
            margin-bottom: 1rem;
        }

        [data-testid="stChatMessage"] {
            background: rgba(17, 23, 34, 0.78);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.12);
        }

        [data-testid="stChatInput"] {
            border: 1px solid var(--border);
            border-radius: 16px;
            background: var(--panel-soft);
            box-shadow: 0 16px 45px rgba(0, 0, 0, 0.30);
        }

        [data-testid="stFileUploaderDropzone"] {
            background: var(--panel-soft);
            border: 1px dashed rgba(255, 255, 255, 0.15);
            border-radius: 14px;
        }

        .stSelectbox [data-baseweb="select"] > div {
            background: var(--panel-soft);
            border-color: var(--border);
            border-radius: 12px;
        }

        .stButton > button {
            width: 100%;
            min-height: 42px;
            border-radius: 12px;
            border: 1px solid var(--border);
            background: var(--panel-soft);
            font-weight: 600;
            transition: 0.2s ease;
        }

        .stButton > button:hover {
            transform: translateY(-1px);
            border-color: rgba(124, 92, 255, 0.70);
            box-shadow: 0 10px 24px rgba(70, 48, 160, 0.18);
        }

        [data-testid="stExpander"] {
            border: 1px solid var(--border);
            border-radius: 14px;
            background: rgba(17, 23, 34, 0.6);
        }

        hr {
            border-color: var(--border) !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- MEMÓRIA ---
if "messages" not in st.session_state:
    st.session_state.messages = []


# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Configurações")

    st.markdown(
        """
        <div class="sidebar-text">
            Escolhe o modelo local e adiciona um PDF para dar contexto às respostas.
        </div>
        """,
        unsafe_allow_html=True,
    )

    model = st.selectbox(
        "Modelo",
        ["gemma2:9b", "llama3:8b", "mistral"],
    )

    uploaded_file = st.file_uploader(
        "📁 Upload PDF",
        type=["pdf"],
    )

    st.divider()

    if st.button("🗑️ Limpar conversa"):
        st.session_state.messages = []
        st.rerun()


# --- PROCESSAR PDF ---
chunks = []

if uploaded_file:
    try:
        reader = PdfReader(uploaded_file)

        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t

        if text.strip():
            chunk_size = 600
            chunks = [
                text[i:i + chunk_size]
                for i in range(0, len(text), chunk_size)
            ]
            st.sidebar.success(
                f"✅ Documento carregado ({len(chunks)} partes)"
            )
        else:
            st.sidebar.warning("⚠️ Não foi possível ler o PDF")

    except Exception as error:
        st.sidebar.error(f"❌ Erro ao ler o PDF: {error}")


# --- CABEÇALHO ---
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-top">
            <div>
                <h1>Chat GPT</h1>
                <p>Conversa com o teu modelo local e analisa documentos PDF.</p>
            </div>

            <div class="model-badge">
                <span class="model-dot"></span>
                Modelo ativo: {model}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --- ESTADO INICIAL ---
if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
            💬 Escreve uma mensagem para começar. Também podes carregar um PDF
            na barra lateral e fazer perguntas sobre o documento.
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- MOSTRAR CHAT ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# --- INPUT ---
user_input = st.chat_input("💬 Escreve a tua mensagem...")


# --- LÓGICA ---
if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.write(user_input)

    start_time = time.time()

    # --- RAG ---
    if chunks:
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform(chunks + [user_input])

        similarity = cosine_similarity(
            vectors[-1],
            vectors[:-1],
        )

        top_indices = similarity.argsort()[0][-3:]

        relevant_text = "\n".join(
            chunks[i] for i in top_indices
        )

        prompt = (
            "Usa o seguinte contexto:\n"
            + relevant_text
            + "\n\nPergunta:\n"
            + user_input
        )

        used_chunks = min(3, len(chunks))

    else:
        prompt = user_input
        used_chunks = 0

    input_tokens = len(prompt.split())

    # --- STREAMING SIMULADO ---
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            with st.spinner("🤖 A pensar..."):
                response = ollama.chat(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                )

                reply = response["message"]["content"]

            for word in reply.split():
                full_response += word + " "
                placeholder.markdown(full_response + "▌")
                time.sleep(0.02)

            placeholder.markdown(full_response)

        except Exception as error:
            full_response = (
                "Ocorreu um erro ao comunicar com o Ollama: "
                f"`{error}`"
            )
            placeholder.error(full_response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
        }
    )

    # --- STATS ---
    end_time = time.time()
    duration = round(end_time - start_time, 2)

    output_tokens = len(full_response.split())

    if duration < 60:
        time_str = f"{duration}s"
    else:
        time_str = f"{round(duration / 60, 2)} min"

    with st.expander("📊 Detalhes"):
        st.write(f"⏱️ Tempo: {time_str}")
        st.write(f"🔢 Input tokens: {input_tokens}")
        st.write(f"🔢 Output tokens: {output_tokens}")
        st.write(f"📄 Chunks usados: {used_chunks}")

