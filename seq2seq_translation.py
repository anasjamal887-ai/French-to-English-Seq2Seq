import argparse
import unicodedata
import re
import random
import time
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader


device = torch.device("cpu")  
print(f"Using device: {device}")


SOS_token = 0
EOS_token  = 1

class Lang:
    def __init__(self, name):
        self.name = name
        self.word2index = {}
        self.word2count = {}
        self.index2word = {0: "SOS", 1: "EOS"}
        self.n_words = 2

    def add_sentence(self, sentence):
        for w in sentence.split():
            self._add_word(w)

    def _add_word(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1

#  Data preprocessing

MAX_LENGTH = 10

ENG_PREFIXES = (
    "i am ", "i m ",
    "he is", "he s ",
    "she is", "she s ",
    "you are", "you re ",
    "we are", "we re ",
    "they are", "they re ",
)

def unicode_to_ascii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn'
    )

def normalize_string(s):
    s = unicode_to_ascii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z!?.]+", r" ", s)
    return s.strip()

def read_langs(path, reverse=False):
    print(f"Reading {path} …")
    with open(path, encoding='utf-8') as f:
        lines = f.read().strip().split('\n')

    pairs = [
        [normalize_string(s) for s in line.split('\t')[:2]]
        for line in lines if '\t' in line
    ]

    if reverse:                          # fra → eng
        pairs      = [list(reversed(p)) for p in pairs]
        input_lang  = Lang("fra")
        output_lang = Lang("eng")
    else:                                # eng → fra
        input_lang  = Lang("eng")
        output_lang = Lang("fra")

    return input_lang, output_lang, pairs

def filter_pair(pair):
    return (
        len(pair[0].split()) < MAX_LENGTH and
        len(pair[1].split()) < MAX_LENGTH and
        pair[1].startswith(ENG_PREFIXES)   
    )

def prepare_data(path, reverse=True):
    input_lang, output_lang, pairs = read_langs(path, reverse)
    print(f"  Read {len(pairs):,} sentence pairs")
    pairs = [p for p in pairs if filter_pair(p)]
    print(f"  Trimmed to {len(pairs):,} pairs (prefix filter, max_len={MAX_LENGTH})")
    for pair in pairs:
        input_lang.add_sentence(pair[0])
        output_lang.add_sentence(pair[1])
    print(f"  Vocab — {input_lang.name}: {input_lang.n_words} words  |  "
          f"{output_lang.name}: {output_lang.n_words} words")
    return input_lang, output_lang, pairs


class EncoderRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size, dropout_p=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.gru       = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.dropout   = nn.Dropout(dropout_p)

    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        outputs, hidden = self.gru(emb)
        return outputs, hidden


# Bahdanau (additive) Attention

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.Wa = nn.Linear(hidden_size, hidden_size)
        self.Ua = nn.Linear(hidden_size, hidden_size)
        self.Va = nn.Linear(hidden_size, 1)

    def forward(self, query, keys):
        # query : (batch, 1, hidden)   keys: (batch, src_len, hidden)
        scores  = self.Va(torch.tanh(self.Wa(query) + self.Ua(keys)))
        scores  = scores.squeeze(2).unsqueeze(1)          # (batch, 1, src_len)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights, keys)                # (batch, 1, hidden)
        return context, weights

# Decoder with Attention

class AttnDecoderRNN(nn.Module):
    def __init__(self, hidden_size, vocab_size, dropout_p=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.attention  = BahdanauAttention(hidden_size)
        self.gru        = nn.GRU(2 * hidden_size, hidden_size, batch_first=True)
        self.out        = nn.Linear(hidden_size, vocab_size)
        self.dropout    = nn.Dropout(dropout_p)

    def forward(self, encoder_outputs, encoder_hidden, target_tensor=None):
        batch = encoder_outputs.size(0)
        dec_input  = torch.full((batch, 1), SOS_token, dtype=torch.long, device=device)
        dec_hidden = encoder_hidden
        all_outputs, all_attn = [], []

        for i in range(MAX_LENGTH):
            dec_out, dec_hidden, attn = self._step(dec_input, dec_hidden, encoder_outputs)
            all_outputs.append(dec_out)
            all_attn.append(attn)

            if target_tensor is not None:            # teacher forcing
                dec_input = target_tensor[:, i].unsqueeze(1)
            else:                                    # greedy
                dec_input = dec_out.topk(1)[1].squeeze(-1).detach()

        outputs = F.log_softmax(torch.cat(all_outputs, dim=1), dim=-1)
        attns   = torch.cat(all_attn, dim=1)
        return outputs, dec_hidden, attns

    def _step(self, inp, hidden, enc_out):
        emb     = self.dropout(self.embedding(inp))       
        query   = hidden.permute(1, 0, 2)                 
        ctx, w  = self.attention(query, enc_out)        
        gru_in  = torch.cat([emb, ctx], dim=2)             
        out, hid = self.gru(gru_in, hidden)
        out     = self.out(out)                            
        return out, hid, w

def sent2tensor(lang, sentence):
    idxs = [lang.word2index.get(w, 0) for w in sentence.split()]
    idxs.append(EOS_token)
    return torch.tensor(idxs, dtype=torch.long, device=device).unsqueeze(0)

def pair2tensors(in_lang, out_lang, pair):
    return sent2tensor(in_lang, pair[0]), sent2tensor(out_lang, pair[1])

def collate_pad(batch):
    """Pad a batch of (src, tgt) tensor pairs to MAX_LENGTH."""
    srcs, tgts = zip(*batch)
    def pad(t):
        p = torch.zeros(1, MAX_LENGTH, dtype=torch.long, device=device)
        l = min(t.size(1), MAX_LENGTH)
        p[0, :l] = t[0, :l]
        return p
    return (torch.cat([pad(s) for s in srcs]),
            torch.cat([pad(t) for t in tgts]))

# Training
def train_epoch(loader, encoder, decoder, enc_opt, dec_opt, criterion):
    encoder.train(); decoder.train()
    total = 0
    for src, tgt in loader:
        enc_opt.zero_grad(); dec_opt.zero_grad()
        enc_out, enc_hid  = encoder(src)
        dec_out, _, _     = decoder(enc_out, enc_hid, tgt)
        loss = criterion(dec_out.view(-1, dec_out.size(-1)), tgt.view(-1))
        loss.backward()
        enc_opt.step(); dec_opt.step()
        total += loss.item()
    return total / len(loader)

def fmt_time(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s"

def train(loader, encoder, decoder, n_epochs, lr=0.001):
    enc_opt   = optim.Adam(encoder.parameters(), lr=lr)
    dec_opt   = optim.Adam(decoder.parameters(), lr=lr)
    criterion = nn.NLLLoss()
    t0 = time.time()
    print(f"\nTraining {n_epochs} epoch(s) …")
    for ep in range(1, n_epochs + 1):
        loss = train_epoch(loader, encoder, decoder, enc_opt, dec_opt, criterion)
        elapsed = time.time() - t0
        eta     = elapsed / ep * (n_epochs - ep)
        print(f"  [{ep:>{len(str(n_epochs))}}/{n_epochs}] "
              f"loss={loss:.4f}  elapsed={fmt_time(elapsed)}  ETA={fmt_time(eta)}")

# Evaluation
def evaluate(encoder, decoder, in_lang, out_lang, sentence):
    encoder.eval(); decoder.eval()
    with torch.no_grad():
        src = sent2tensor(in_lang, sentence)
        enc_out, enc_hid = encoder(src)
        dec_out, _, attns = decoder(enc_out, enc_hid)
        _, topi = dec_out.topk(1)
        words = []
        for idx in topi.squeeze():
            if idx.item() == EOS_token:
                break
            words.append(out_lang.index2word.get(idx.item(), '<UNK>'))
    return words, attns

def evaluate_randomly(encoder, decoder, in_lang, out_lang, pairs, n=10):
    print(f"\n{'─'*60}")
    print(f"  Random evaluation  ({n} samples)")
    print(f"{'─'*60}")
    for pair in random.sample(pairs, min(n, len(pairs))):
        words, _ = evaluate(encoder, decoder, in_lang, out_lang, pair[0])
        print(f"  Input  (fra): {pair[0]}")
        print(f"  Target (eng): {pair[1]}")
        print(f"  Output (eng): {' '.join(words)}")
        print()
#  Main
def main():
    parser = argparse.ArgumentParser(
        description="Seq2Seq + Bahdanau Attention  French → English")
    parser.add_argument("--data",     default="eng-fra.txt")
    parser.add_argument("--hidden",   type=int,   default=128)
    parser.add_argument("--epochs",   type=int,   default=5)
    parser.add_argument("--batch",    type=int,   default=32)
    parser.add_argument("--lr",       type=float, default=0.001)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--save",     default="")
    args = parser.parse_args()

   
    in_lang, out_lang, pairs = prepare_data(args.data, reverse=True)
    print(f"\nExample pair (fra → eng): {random.choice(pairs)}")

    tensor_pairs = [pair2tensors(in_lang, out_lang, p) for p in pairs]
    loader = DataLoader(tensor_pairs, batch_size=args.batch,
                        shuffle=True, collate_fn=collate_pad)

  
    encoder = EncoderRNN(in_lang.n_words,  args.hidden).to(device)
    decoder = AttnDecoderRNN(args.hidden,  out_lang.n_words).to(device)

    n_enc = sum(p.numel() for p in encoder.parameters())
    n_dec = sum(p.numel() for p in decoder.parameters())
    print(f"\nModel  hidden={args.hidden}  "
          f"params: encoder={n_enc:,}  decoder={n_dec:,}  total={n_enc+n_dec:,}")


    train(loader, encoder, decoder, args.epochs, lr=args.lr)

    if args.save:
        torch.save(encoder.state_dict(), args.save + "_encoder.pt")
        torch.save(decoder.state_dict(), args.save + "_decoder.pt")
        print(f"Saved → {args.save}_encoder.pt / _decoder.pt")


    if args.evaluate:
        evaluate_randomly(encoder, decoder, in_lang, out_lang, pairs, n=10)

    
    print("\n── Interactive ──────────────────────────────────")
    print("  Type a French sentence to translate. Enter 'quit' to exit.")
    print("  Examples: 'je suis heureux'  |  'elle est etudiante'  |  'nous sommes prets'\n")
    while True:
        try:
            sentence = input("  fra> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if sentence.lower() in ('quit', 'exit', 'q', ''):
            break
        norm = normalize_string(sentence)
        try:
            words, _ = evaluate(encoder, decoder, in_lang, out_lang, norm)
            print(f"  eng> {' '.join(words)}\n")
        except KeyError as e:
            print(f"  [Unknown word {e}. Try simpler input.]\n")

if __name__ == "__main__":
    main()
