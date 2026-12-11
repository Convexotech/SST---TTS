import os
import sqlite3
import tempfile
from datetime import datetime
import numpy as np
import sounddevice as sd
import streamlit as st
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from faster_whisper import WhisperModel
import pyttsx3

st.set_page_config(page_title="Atendimento por Voz com PLN e TTS", layout="centered")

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


def gravar_audio(duracao=5, fs=16000):
    audio = sd.rec(int(duracao * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    return audio.flatten()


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


def config_engine(velocidade=175, volume=1.0):
    engine = pyttsx3.init()
    for voice in engine.getProperty("voices"):
        info = f"{voice.id} {voice.name}".lower()
        if "pt" in info or "brazil" in info or "portuguese" in info:
            engine.setProperty("voice", voice.id)
            break
    engine.setProperty("rate", velocidade)
    engine.setProperty("volume", volume)
    return engine


def falar_resposta(texto, velocidade=175, volume=1.0):
    engine = config_engine(velocidade=velocidade, volume=volume)
    engine.say(texto)
    engine.runAndWait()
    engine.stop()


def gerar_wav_resposta(texto, velocidade=175, volume=1.0):
    engine = config_engine(velocidade=velocidade, volume=volume)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        caminho_wav = tmp.name

    engine.save_to_file(texto, caminho_wav)
    engine.runAndWait()
    engine.stop()

    with open(caminho_wav, "rb") as f:
        audio_bytes = f.read()

    os.remove(caminho_wav)
    return audio_bytes


init_db()

st.title("Atendimento por Voz — Escuta, PLN e Resposta Falada")

duracao = st.slider("Tempo de gravação do microfone (segundos):", 3, 15, 5)

col1, col2 = st.columns(2)
with col1:
    velocidade = st.slider("Velocidade da voz de resposta:", 100, 260, 175, 5)
with col2:
    volume = st.slider("Volume da resposta:", 0.0, 1.0, 1.0, 0.05)

resposta_automatica = st.checkbox("Falar a solução automaticamente após classificar", value=True)
modo_audio = st.radio(
    "Saída de voz:",
    ["Alto-falante do computador", "Player WAV na tela"],
)

if st.button("Falar Problema", type="primary"):
    with st.spinner("Gravando áudio..."):
        audio_array = gravar_audio(duracao=duracao)

    with st.spinner("Transcrevendo com Whisper..."):
        segmentos, _ = whisper_model.transcribe(audio_array, language="pt")
        texto_transcrito = " ".join([seg.text for seg in segmentos]).strip()

    if texto_transcrito:
        categoria, solucao = classificar_problema(texto_transcrito)
        salvar_chamado(texto_transcrito, categoria, solucao)

        st.subheader("Resultado do Atendimento")
        st.write(f"**Você disse:** {texto_transcrito}")
        st.info(f"**Categoria:** {categoria}")
        st.success(f"**Solução:** {solucao}")

        mensagem_falada = f"Identifiquei {categoria}. Solução recomendada: {solucao}"

        if resposta_automatica:
            if modo_audio == "Alto-falante do computador":
                with st.spinner("Reproduzindo resposta por voz..."):
                    falar_resposta(mensagem_falada, velocidade=velocidade, volume=volume)
            else:
                audio_bytes = gerar_wav_resposta(mensagem_falada, velocidade=velocidade, volume=volume)
                st.audio(audio_bytes, format="audio/wav")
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
            if st.button("Ouvir solução novamente", key=f"ouvir_{item[0]}"):
                if modo_audio == "Alto-falante do computador":
                    falar_resposta(item[4], velocidade=velocidade, volume=volume)
                else:
                    st.audio(gerar_wav_resposta(item[4], velocidade=velocidade, volume=volume), format="audio/wav")
else:
    st.caption("Nenhum chamado registrado ainda.")