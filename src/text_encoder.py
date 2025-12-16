import torch
import torch.nn as nn
import re
from collections import Counter

# Простой токенизатор для русского текста
class SimpleTokenizer:
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.vocab = set()

    def fit(self, texts):
        all_words = []
        for text in texts:
            words = self.preprocess(text)
            all_words.extend(words)
        word_counts = Counter(all_words)
        most_common = word_counts.most_common(self.vocab_size - 2)
        for word, _ in most_common:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        self.vocab = set(self.word2idx.keys())

    def preprocess(self, text):
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        words = text.split()  # Простой split вместо nltk
        return words

    def encode(self, text, max_len=50):
        words = self.preprocess(text)
        indices = [self.word2idx.get(word, 1) for word in words]
        if len(indices) < max_len:
            indices += [0] * (max_len - len(indices))
        else:
            indices = indices[:max_len]
        return torch.tensor(indices, dtype=torch.long)

class TextEncoder(nn.Module):
    def __init__(self, vocab_size=10000, embed_dim=256, hidden_dim=512, output_dim=256):
        super(TextEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.bigru = nn.GRU(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)  # (batch, seq_len, embed_dim)
        _, h = self.bigru(emb)  # h: (2, batch, hidden_dim)
        h = torch.cat([h[0], h[-1]], dim=1)  # (batch, hidden_dim*2)
        out = self.fc(h)  # (batch, output_dim)
        return out

if __name__ == "__main__":
    # Пример
    tokenizer = SimpleTokenizer()
    sample_texts = ["сделать волосы длиннее", "осветлить кожу", "добавить очки"]
    tokenizer.fit(sample_texts)

    encoder = TextEncoder()
    text = "сделать волосы длиннее"
    tokens = tokenizer.encode(text)
    tokens = tokens.unsqueeze(0)  # batch=1
    vec = encoder(tokens)
    print(vec.shape)  # (1, 256)