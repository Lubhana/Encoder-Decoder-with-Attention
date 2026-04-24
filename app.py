import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import re
import time
import os
import matplotlib.pyplot as plt
from datetime import datetime

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(page_title="Headline Generator — With Attention", page_icon="📰", layout="centered")

# ─────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Source+Serif+4:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'Source Serif 4', serif; background-color: #0d0d0d; color: #e8e0d0; }
.masthead { border-top: 4px solid #c9972c; border-bottom: 1px solid #c9972c; text-align: center; padding: 12px 0 10px 0; margin-bottom: 8px; }
.masthead-title { font-family: 'Playfair Display', serif; font-size: 3.2rem; font-weight: 900; letter-spacing: -1px; color: #c9972c; margin: 0; }
.masthead-sub { font-size: 0.75rem; letter-spacing: 0.25em; text-transform: uppercase; color: #9c8b6e; margin-top: 4px; }
.dateline { font-size: 0.72rem; color: #6b5c3e; letter-spacing: 0.1em; text-transform: uppercase; text-align: center; margin-bottom: 20px; border-bottom: 1px solid #2a2a2a; padding-bottom: 8px; }
.section-rule { display: flex; align-items: center; gap: 10px; margin: 18px 0 6px 0; }
.section-label { font-size: 0.68rem; letter-spacing: 0.2em; text-transform: uppercase; color: #9c8b6e; white-space: nowrap; }
.section-line { flex: 1; border: none; border-top: 1px solid #2a2a2a; }
.headline-card { background: #1a1208; border: 1px solid #3a3020; border-left: 5px solid #c9972c; padding: 20px 24px; margin: 18px 0; border-radius: 2px; box-shadow: 3px 3px 0 #2a2010; }
.generated-label { font-size: 0.65rem; letter-spacing: 0.22em; text-transform: uppercase; color: #9c8b6e; margin-bottom: 8px; }
.generated-headline { font-family: 'Playfair Display', serif; font-size: 1.7rem; font-weight: 700; line-height: 1.25; color: #ffffff; }
.metrics-bar { display: flex; gap: 20px; background: #161616; border: 1px solid #2a2a2a; padding: 12px 16px; border-radius: 2px; margin-top: 10px; flex-wrap: wrap; }
.metric-item { display: flex; flex-direction: column; }
.metric-value { font-family: 'Playfair Display', serif; font-size: 1.1rem; font-weight: 700; color: #c9972c; }
.metric-label { font-size: 0.62rem; letter-spacing: 0.15em; text-transform: uppercase; color: #6b5c3e; }
.stButton > button { background: #c9972c !important; color: #0d0d0d !important; font-family: 'Source Serif 4', serif !important; font-size: 0.8rem !important; letter-spacing: 0.15em !important; text-transform: uppercase !important; border: none !important; border-radius: 2px !important; padding: 10px 28px !important; width: 100%; font-weight: 700 !important; }
.stButton > button:hover { background: #e8b84b !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────
today = datetime.now().strftime("%A, %B %d, %Y")
st.markdown(f"""
<div class="masthead">
    <div class="masthead-title">THE HEADLINE</div>
    <div class="masthead-sub">BiLSTM Encoder-Decoder · Bahdanau Attention</div>
</div>
<div class="dateline">{today} &nbsp;·&nbsp; BiLSTM + Bahdanau Attention</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Model definition (must match training code)
# ─────────────────────────────────────────────
PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN = '<PAD>', '<SOS>', '<EOS>', '<UNK>'

def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", '', text)
    return text.split()

class BahdanauAttention(nn.Module):
    def __init__(self, encoder_hidden_dim, decoder_hidden_dim):
        super().__init__()
        self.W1 = nn.Linear(encoder_hidden_dim * 2, decoder_hidden_dim, bias=False)
        self.W2 = nn.Linear(decoder_hidden_dim,     decoder_hidden_dim, bias=False)
        self.V  = nn.Linear(decoder_hidden_dim,     1,                  bias=False)
    def forward(self, decoder_hidden, encoder_outputs):
        dec_hidden_expanded = decoder_hidden.unsqueeze(1)
        energy  = torch.tanh(self.W1(encoder_outputs) + self.W2(dec_hidden_expanded))
        scores  = self.V(energy).squeeze(2)
        alpha   = F.softmax(scores, dim=1)
        context = torch.bmm(alpha.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, alpha

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_idx):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm       = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True,
                                   dropout=dropout, bidirectional=True)
        self.dropout    = nn.Dropout(dropout)
        self.fc_hidden  = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_cell    = nn.Linear(hidden_dim * 2, hidden_dim)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.lstm(embedded)
        batch_size = src.shape[0]
        hidden = hidden.view(self.num_layers, 2, batch_size, self.hidden_dim)
        hidden = torch.tanh(self.fc_hidden(torch.cat([hidden[:, 0], hidden[:, 1]], dim=2)))
        cell   = cell.view(self.num_layers, 2, batch_size, self.hidden_dim)
        cell   = torch.tanh(self.fc_cell(torch.cat([cell[:, 0], cell[:, 1]], dim=2)))
        return outputs, hidden, cell

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.attention = BahdanauAttention(hidden_dim, hidden_dim)
        self.lstm      = nn.LSTM(embed_dim + hidden_dim * 2, hidden_dim, num_layers,
                                  batch_first=True, dropout=dropout)
        self.fc_out    = nn.Linear(hidden_dim, vocab_size)
        self.dropout   = nn.Dropout(dropout)
    def forward(self, tgt_token, hidden, cell, encoder_outputs):
        tgt_token  = tgt_token.unsqueeze(1)
        embedded   = self.dropout(self.embedding(tgt_token))
        top_hidden = hidden[-1]
        context, alpha = self.attention(top_hidden, encoder_outputs)
        rnn_input  = torch.cat([embedded, context.unsqueeze(1)], dim=2)
        output, (hidden, cell) = self.lstm(rnn_input, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell, alpha

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

# ─────────────────────────────────────────────
#  Load model
# ─────────────────────────────────────────────
MODEL_PATH = '/Users/arujatiwary/Desktop/ATML_Lab7/EncDecAttn.pt'

@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location='cpu')
    cfg  = ckpt['config']
    w2i  = ckpt['word2idx']
    i2w  = ckpt['idx2word']
    pad  = w2i[PAD_TOKEN]
    vs   = len(w2i)
    enc  = Encoder(vs, cfg['embed_dim'], cfg['hidden_dim'], cfg['num_layers'], cfg['dropout'], pad)
    dec  = Decoder(vs, cfg['embed_dim'], cfg['hidden_dim'], cfg['num_layers'], cfg['dropout'], pad)
    m    = Seq2Seq(enc, dec)
    m.load_state_dict(ckpt['model_state'])
    m.eval()
    return m, w2i, i2w, cfg

result = load_model(MODEL_PATH)

if result is None:
    st.error("❌ `lab2_model.pt` not found. Place it in the same folder as this app.py and restart.")
    st.stop()

model, word2idx, idx2word, config = result
PAD_IDX = word2idx[PAD_TOKEN]
SOS_IDX = word2idx[SOS_TOKEN]
EOS_IDX = word2idx[EOS_TOKEN]
UNK_IDX = word2idx[UNK_TOKEN]
MAX_BODY_LEN     = config['max_body_len']
MAX_HEADLINE_LEN = config['max_headline_len']

# ─────────────────────────────────────────────
#  Inference
# ─────────────────────────────────────────────
def generate_headline(body):
    src_tokens = tokenize(body)[:MAX_BODY_LEN]
    ids        = [word2idx.get(t, UNK_IDX) for t in src_tokens]
    ids        = ids + [PAD_IDX] * max(0, MAX_BODY_LEN - len(ids))
    src        = torch.tensor(ids).unsqueeze(0)
    with torch.no_grad():
        enc_out, hidden, cell = model.encoder(src)
        dec_input = torch.tensor([SOS_IDX])
        words, alphas = [], []
        for _ in range(MAX_HEADLINE_LEN):
            pred, hidden, cell, alpha = model.decoder(dec_input, hidden, cell, enc_out)
            top = pred.argmax(1).item()
            if top == EOS_IDX:
                break
            words.append(idx2word.get(top, UNK_TOKEN))
            alphas.append(alpha.squeeze(0).numpy())
            dec_input = torch.tensor([top])
    return ' '.join(words), alphas, src_tokens

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ℹ️ About This Model")
    st.markdown("""
**Architecture:** BiLSTM Encoder-Decoder  
**Attention:** ✅ Bahdanau (Additive)

At each decode step, attention computes a score for every encoder hidden state and takes a weighted sum — so the decoder can focus on **different parts of the article** for each word it generates.

```
Article → Embedding
        → BiLSTM Encoder → all hidden states
                ↓
        Bahdanau Attention (per decode step)
                ↓
        dynamic context vector
                ↓
        LSTM Decoder → Headline
```
    """)
    st.markdown("---")
    st.markdown(f"**Vocab size:** {len(word2idx):,}")
    st.markdown(f"**Max input:** {MAX_BODY_LEN} words")
    st.markdown(f"**Max output:** {MAX_HEADLINE_LEN} words")

# ─────────────────────────────────────────────
#  Input
# ─────────────────────────────────────────────
st.markdown("""
<div class="section-rule">
    <span class="section-label">Article Body</span>
    <hr class="section-line">
</div>
""", unsafe_allow_html=True)

sample = (
    "Scientists have discovered a new species of deep-sea fish in the Pacific Ocean "
    "at a depth of over 8,000 metres. The creature has large eyes and bioluminescent "
    "patches along its body. It was captured on camera by a remotely operated vehicle "
    "during an international research expedition. Researchers say the discovery highlights "
    "how much of the ocean floor remains unexplored."
)

article = st.text_area("Paste your article body:", value=sample, height=180)
st.caption(f"Word count: {len(article.split())}")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    go = st.button("📰 Generate Headline", use_container_width=True)

# ─────────────────────────────────────────────
#  Output
# ─────────────────────────────────────────────
if go:
    if not article.strip():
        st.error("Please enter some article text.")
    else:
        with st.spinner("Generating..."):
            t0                      = time.time()
            headline, alphas, src_tokens = generate_headline(article)
            elapsed                 = time.time() - t0

        st.markdown("""
<div class="section-rule">
    <span class="section-label">Generated Headline</span>
    <hr class="section-line">
</div>
""", unsafe_allow_html=True)

        st.markdown(f"""
<div class="headline-card">
    <div class="generated-label">Lab 2 · BiLSTM · Bahdanau Attention</div>
    <div class="generated-headline">{headline if headline.strip() else '(no output — try a longer article)'}</div>
</div>
<div class="metrics-bar">
    <div class="metric-item"><span class="metric-value">{len(headline.split())}</span><span class="metric-label">Words</span></div>
    <div class="metric-item"><span class="metric-value">{len(headline)}</span><span class="metric-label">Chars</span></div>
    <div class="metric-item"><span class="metric-value">{elapsed:.2f}s</span><span class="metric-label">Time</span></div>
    <div class="metric-item"><span class="metric-value">Bahdanau</span><span class="metric-label">Attention</span></div>
</div>
""", unsafe_allow_html=True)

        st.code(headline, language=None)

        # ── Attention heatmap ──
        if alphas and src_tokens:
            st.markdown("""
<div class="section-rule">
    <span class="section-label">Attention Heatmap</span>
    <hr class="section-line">
</div>
""", unsafe_allow_html=True)
            tgt_words   = headline.split()
            attn_matrix = np.array(alphas)[:, :len(src_tokens)]

            fig, ax = plt.subplots(figsize=(min(14, len(src_tokens) * 0.65 + 2),
                                            max(2,  len(tgt_words)  * 0.55 + 1)))
            fig.patch.set_facecolor('#0d0d0d')
            ax.set_facecolor('#0d0d0d')
            im = ax.imshow(attn_matrix, aspect='auto', cmap='YlOrRd')
            ax.set_xticks(range(len(src_tokens)))
            ax.set_xticklabels(src_tokens, rotation=70, ha='right', fontsize=8, color='#e8e0d0')
            ax.set_yticks(range(len(tgt_words)))
            ax.set_yticklabels(tgt_words, fontsize=9, color='#e8e0d0')
            ax.set_xlabel('Source Article Words', fontsize=9, color='#9c8b6e')
            ax.set_ylabel('Generated Headline Words', fontsize=9, color='#9c8b6e')
            ax.set_title('Bahdanau Attention Weights — which article words influenced each headline word',
                         fontsize=9, color='#c9972c', pad=10)
            ax.tick_params(colors='#6b5c3e')
            for spine in ax.spines.values():
                spine.set_edgecolor('#2a2a2a')
            cb = plt.colorbar(im, ax=ax, fraction=0.03)
            cb.ax.yaxis.set_tick_params(color='#6b5c3e')
            plt.setp(cb.ax.yaxis.get_ticklabels(), color='#9c8b6e', fontsize=7)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.caption("Each row = one headline word. Brighter cells = higher attention on that source word.")