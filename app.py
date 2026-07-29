import streamlit as st
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization, Dense, Embedding, GlobalAveragePooling1D
from tensorflow.keras.models import Sequential
import numpy as np

# Configuração da página para nível corporativo
st.set_page_config(
    page_title="Enterprise Spam Detector | MKT Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilização visual limpa e profissional
st.markdown("""
    <style>
    .main {
        background-color: #f8fafc;
    }
    .stButton>button {
        width: 100%;
        background-color: #0f172a;
        color: white;
        font-weight: bold;
        border-radius: 6px;
        padding: 0.6rem 1rem;
    }
    .stButton>button:hover {
        background-color: #1e293b;
        color: #ffffff;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def build_and_train_spam_model():
    """
    Constrói e treina um modelo TensorFlow NLP leve para detecção de Spam.
    Utiliza vetorização prévia para evitar erros de tipo de dado.
    """
    # Dataset corporativo de treino (Amostra de mensagens)
    train_emails = [
        # Exemplos de Spam
        "PARABÉNS! Você ganhou um prêmio de R$ 10.000,00. Clique no link para resgatar agora!",
        "Oferta imperdível! Compre remédios sem receita com 80% de desconto. Últimas unidades!",
        "Urgente: Sua conta bancária foi bloqueada. Acesse o link para recadastrar suas credenciais.",
        "Ganhe dinheiro rápido trabalhando em casa apenas 2 horas por dia! Saiba mais aqui.",
        "Empréstimo pré-aprovado sem consulta ao SPC/Serasa! Clique e receba na hora.",
        "Aumente suas vendas em 500% em 24h! Compre nossa lista exclusiva de e-mails de clientes.",
        "Aviso final: Seu domínio expirou. Pague a taxa imediatamente para não perder o site.",
        "PROMOÇÃO EXCLUSIVA! Clique para ganhar um iPhone 15 grátis no nosso sorteio especial.",
        
        # Exemplos de Não-Spam (Ham)
        "Prezado cliente, segue em anexo a fatura consolidada referente ao mês de julho.",
        "Confirmada a reunião de alinhamento de marketing para amanhã às 14h00.",
        "Segue a apresentação da campanha de lançamento em formato PDF para revisão.",
        "Solicito a aprovação do orçamento de mídia paga para as redes sociais desta semana.",
        "Relatório quinzenal de desempenho de e-mail marketing disponível na pasta compartilhada.",
        "Oi equipe, ajustamos o cronograma do projeto conforme discutido na reunião presencial.",
        "Aviso de manutenção programada nos servidores da empresa no próximo domingo.",
        "Agradecemos o envio das propostas. Nossa equipe fará a análise interna em até 3 dias."
    ]
    
    # Rótulos explicitamente tipados
    labels = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)

    # Configuração da vetorização
    max_features = 1000
    sequence_length = 50

    vectorize_layer = TextVectorization(
        max_tokens=max_features,
        output_mode='int',
        output_sequence_length=sequence_length
    )
    
    # Adaptando o texto usando tensor de string explícito
    vectorize_layer.adapt(tf.constant(train_emails))

    # Converte os textos para vetores numéricos antes do treino
    X_train_vect = vectorize_layer(tf.constant(train_emails))

    # Construção da arquitetura da Rede Neural
    core_model = Sequential([
        Embedding(max_features, 16),
        GlobalAveragePooling1D(),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    core_model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Treinamento com os dados numéricos
    core_model.fit(X_train_vect, labels, epochs=35, verbose=0)
    
    # Modelo final encadeado
    full_model = Sequential([
        vectorize_layer,
        core_model
    ])
    
    return full_model

# Carregamento do modelo com cache
model = build_and_train_spam_model()

# Barra lateral informativa
with st.sidebar:
    st.image("https://img.icons8.com/color/96/shield.png", width=60)
    st.title("MKT Security Hub")
    st.markdown("---")
    st.markdown("**Módulo:** Filtro de E-mails")
    st.markdown("**Versão do Modelo:** 1.0.2 (TensorFlow NLP)")
    st.markdown("**Ambiente:** Produção / Auditoria Interna")
    st.markdown("---")
    st.info("Esta ferramenta auxilia a equipe de marketing a analisar o teor de mensagens recebidas ou rascunhos antes do envio em massa.")

# Cabeçalho Principal
st.title("🛡️ Sistema de Auditoria de E-mails & Spam")
st.caption("Insira o conteúdo do e-mail abaixo para realizar a verificação automatizada via Inteligência Artificial.")

st.markdown("---")

# Área de Entrada de Texto
email_text = st.text_area(
    "Conteúdo da Mensagem de E-mail:",
    height=200,
    placeholder="Cole aqui o texto completo do e-mail (Assunto + Corpo da mensagem)..."
)

col1, col2 = st.columns([1, 4])

with col1:
    btn_analisar = st.button("Analisar E-mail")

# Processamento da Análise
if btn_analisar:
    if not email_text.strip():
        st.warning("⚠️ Por favor, insira algum texto de e-mail para análise.")
    else:
        with st.spinner("Processando análise de linguagem natural via TensorFlow..."):
            # CORREÇÃO AQUI: Passando tf.constant em vez de np.array
            input_tensor = tf.constant([email_text], dtype=tf.string)
            prediction = model.predict(input_tensor, verbose=0)[0][0]
            confidence = float(prediction) if prediction > 0.5 else float(1 - prediction)
            
            st.markdown("### 📊 Resultado da Auditoria")
            
            res_col1, res_col2, res_col3 = st.columns(3)
            
            if prediction >= 0.5:
                with res_col1:
                    st.error("🚨 **Classificação: SPAM**")
                with res_col2:
                    st.metric("Confiança do Modelo", f"{confidence * 100:.2f}%")
                with res_col3:
                    st.metric("Ação Recomendada", "Bloquear / Descartar")
                
                st.error("""
                **Atenção:** A mensagem apresenta padrões característicos de mensagens maliciosas, promocionais abusivas ou phishing.
                - Padrões detectados: Termos de urgência, promessas financeiras atípicas ou estruturas genéricas.
                """)
            else:
                with res_col1:
                    st.success("✅ **Classificação: NÃO SPAM (HAM)**")
                with res_col2:
                    st.metric("Confiança do Modelo", f"{confidence * 100:.2f}%")
                with res_col3:
                    st.metric("Ação Recomendada", "Aprovar / Liberar")
                
                st.success("""
                **Mensagem Segura:** O conteúdo está em conformidade com o padrão corporativo legítimo.
                """)

            st.markdown("---")
            st.caption("Nota: Este resultado é gerado por uma rede neural estatística e serve como suporte à decisão técnica da equipe.")