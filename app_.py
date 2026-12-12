import io
import sqlite3
import tempfile
from datetime import datetime
import nltk
import streamlit as st
from faster_whisper import WhisperModel
from gtts import gTTS
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

st.set_page_config(page_title="Atendimento por Voz — Render", layout="centered")

DB_PATH = "chamados.db"


@st.cache_resource
def setup_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    return set(stopwords.words("portuguese"))


@st.cache_resource
def load_whisper():
    return WhisperModel("base", device="cpu", compute_type="int8")


STOP_WORDS = setup_nltk()
whisper_model = load_whisper()


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chamados (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            data_hora TEXT,
            transcricao TEXT,
            categoria TEXT,
            solucao TEXT
        )
    """)
    conn.commit()
    conn.close()


def salvar_chamado(transcricao, categoria, solucao):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    data_hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO chamados (data_hora, transcricao, categoria, solucao) VALUES (?, ?, ?, ?)",
        (data_hora, transcricao, categoria, solucao),
    )
    conn.commit()
    conn.close()


def listar_chamados():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, data_hora, transcricao, categoria, solucao FROM chamados ORDER BY id DESC")
    dados = cursor.fetchall()
    conn.close()
    return dados


def transcrever_bytes_audio(audio_bytes, sufixo=".wav"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=sufixo) as tmp:
        tmp.write(audio_bytes)
        caminho_tmp = tmp.name

    try:
        segmentos, _ = whisper_model.transcribe(caminho_tmp, language="pt")
        return " ".join([seg.text for seg in segmentos]).strip()
    finally:
        import os
        if os.path.exists(caminho_tmp):
            os.remove(caminho_tmp)


def classificar_problema(texto):
    tokens = word_tokenize(texto.lower(), language="portuguese")
    tokens_limpos = [t for t in tokens if t.isalnum() and t not in STOP_WORDS]

    base_conhecimento = {
        "Erro no servidor": {
            "palavras_chave": {"servidor", "500", "502", "503", "banco", "dados", "fora", "ar", "interno", "instabilidade", "caiu"},
            "solucao": "Verifique o status dos serviços no painel, reinicie o serviço da aplicação e valide os logs do banco de dados.",
        },
        "Erro na rede": {
            "palavras_chave": {"rede", "internet", "conexao", "conexão", "wifi", "cabo", "dns", "ping", "lento", "lentidao", "lentidão", "timeout", "ip"},
            "solucao": "Realize o flush de DNS, verifique a conectividade com o gateway local e teste a troca de rota ou VPN.",
        },
        "Erro na requisição": {
            "palavras_chave": {"requisicao", "requisição", "400", "401", "403", "404", "api", "json", "payload", "parametro", "parâmetro", "autenticacao", "autenticação", "token"},
            "solucao": "Valide o formato do JSON enviado, confira os cabeçalhos de autenticação e verifique a URL do endpoint.",
        },
    }

    melhor_categoria = None
    maior_pontuacao = 0

    for categoria, dados in base_conhecimento.items():
        pontuacao = len(set(tokens_limpos).intersection(dados["palavras_chave"]))
        if pontuacao > maior_pontuacao:
            maior_pontuacao = pontuacao
            melhor_categoria = categoria

    if not melhor_categoria or maior_pontuacao == 0:
        return "Não identificado", "Não foi possível classificar automaticamente. Encaminhando para atendimento humano."

    return melhor_categoria, base_conhecimento[melhor_categoria]["solucao"]


def gerar_mp3_resposta(texto):
    mp3_fp = io.BytesIO()
    tts = gTTS(text=texto, lang="pt")
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return mp3_fp.read()


init_db()

st.title("Atendimento por Voz — Produção (Render)")

audio_gravado = st.audio_input("Grave o problema pelo microfone do navegador:")
arquivo_audio = st.file_uploader("Ou envie um arquivo de áudio:", type=["wav", "mp3", "m4a", "ogg"])

audio_bytes = None
sufixo = ".wav"

if audio_gravado is not None:
    audio_bytes = audio_gravado.getvalue()
    sufixo = ".wav"
elif arquivo_audio is not None:
    audio_bytes = arquivo_audio.getvalue()
    nome = arquivo_audio.name.lower()
    if "." in nome:
        sufixo = "." + nome.rsplit(".", 1)[-1]

if audio_bytes and st.button("Processar Chamado", type="primary"):
    with st.spinner("Transcrevendo áudio com Whisper (CPU)..."):
        texto_transcrito = transcrever_bytes_audio(audio_bytes, sufixo=sufixo)

    if texto_transcrito:
        categoria, solucao = classificar_problema(texto_transcrito)
        salvar_chamado(texto_transcrito, categoria, solucao)

        st.subheader("Resultado do Atendimento")
        st.write(f"**Transcrição:** {texto_transcrito}")
        st.info(f"**Categoria:** {categoria}")
        st.success(f"**Solução:** {solucao}")

        mensagem_falada = f"Identifiquei {categoria}. Solução recomendada: {solucao}"
        with st.spinner("Gerando resposta em áudio..."):
            mp3_bytes = gerar_mp3_resposta(mensagem_falada)
        st.audio(mp3_bytes, format="audio/mp3")
    else:
        st.warning("Não foi possível identificar fala clara no áudio.")

st.divider()
st.subheader("Histórico de Chamados (SQLite3)")

chamados = listar_chamados()
if chamados:
    for item in chamados:
        with st.expander(f"Chamado #{item[0]} | {item[3]} ({item[1]})"):
            st.write(f"**Transcrição:** {item[2]}")
            st.write(f"**Solução:** {item[4]}")
            st.audio(gerar_mp3_resposta(item[4]), format="audio/mp3")
else:
    st.caption("Nenhum chamado registrado ainda.")
