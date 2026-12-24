import torch
import torch.nn as nn
from torch.nn import functional as F

# helps me memorize things

batch_size = 32
block_size = 8
max_iterations = 5000
eval_iterations = 500
learning_rate = 3e-4
eval_iters = 200
d_model = 32
n_head = 6
n_layer = 6

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = { ch:i for i, ch in enumerate(chars) }
itos = { i:ch for i, ch in enumerate(chars) }
# decoder and encoder, char level
encode = lambda s: [ stoi[ch] for ch in s ] # i am trying to encode things, something 
decode = lambda l: ''.join([itos[i] for i in l]) # given a list of ints, convert it into string

data = torch.tensor(encode(text), dtype = torch.long)
n = int(0.9 * len(data))
train_data = data[:n] #0->n-1
val_data = data[n:]# n->EOS

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,)) # return a list of random numbers of batch_size
    x = torch.stack([data[i: i + block_size] for i in ix])
    y = torch.stack([data[i + 1: i + block_size + 1] for i in ix])
    return x, y

def softmax(x, dim=-1):
    """
    x: any shape
    dim: dimension to normalize over
    returns: softmax(x) along `dim`, same shape as x
    """
    # max should only be in some dimension (dim)
    x = x - torch.max(x, dim=dim, keepdim = True).values # why values? returns a tuple but we want a tensor
    x = torch.exp(x)/torch.sum(torch.exp(x), dim=dim, keepdim = True)
    return x

def build_combined_mask(seq_len, pad_lengths, device):
    """
    seq_len: int, the padded sequence length for this batch
    pad_lengths: (batch,) tensor — actual (unpadded) length of each sequence in the batch
                 e.g. pad_lengths = [3, 5] with seq_len=5 means:
                 sequence 0 has 3 real tokens + 2 padding tokens
                 sequence 1 has 5 real tokens + 0 padding tokens

    returns: boolean mask of shape (batch, 1, seq_len, seq_len)
             True = allowed to attend, False = must be masked out (-inf)
             (the middle dim of size 1 is so it broadcasts across num_heads)

    A position (i, j) should be allowed only if BOTH:
      - j <= i   (causal: can't attend to future)
      - j < pad_lengths[batch]   (padding: key position j must be a real token)
    """
    batch_size = pad_lengths.shape

    causal = torch.tril(torch.ones(seq_len, seq_len), dtype=torch.bool, device=device) # normal tril
    causal = causal.view(1, 1, seq_len, seq_len)
    positions = torch.arange(seq_len, device = device) 
    padding = positions.unsqueeze(0) < pad_lengths.unsqueeze(1) # batch_size, seq len
    padding = padding.view(batch_size, 1, 1, seq_len)

    return causal & padding


class Head(nn.Module):

    def __init__(self, head_size, causal=True):
        super().__init__()
        self.head_size = head_size
        self.causal = causal
        self.key = nn.Linear(d_model, head_size, bias = False)
        self.query = nn.Linear(d_model, head_size, bias = False)
        self.value = nn.Linear(d_model, head_size, bias = False)
        if causal:
            self.register_buffer('tril', torch.tril(torch.ones(seq_len, seq_len)))
    
    def forward(self, x, mask=None):

        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        wei = q @ k.transpose(-2, -1) * self.head_size**-0.5
        if mask is not None:
            wei = wei.masked_fill(mask == 0, float('-inf'))
        elif self.causal:
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim = -1)

        out = wei @ v

        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.num_heads = num_heads
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, d_model)

    def forward(self, x, mask=None):
        out = torch.cat([h(x, mask) for h in self.heads], dim=-1)
        out = self.proj(out)    
        return out

class MultiHeadFusedAttention(nn.Module):

    def __init__(self, num_heads, d_model):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_size = d_model // num_heads # assume perfectly divides
        self.qkv_projection = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape

        qkv = self.qkv_projection(x)
        Q, K, V = qkv.split(self.d_model, dim = -1)
        
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_size)
        Q = Q.transpose(1, 2) # (batch_size, num_heads, seq_len, head_size)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_size)
        K = K.transpose(1, 2) # batch_size, num_heads, seq_len, head_size
        V = V.view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1, 2) # batch_size, num_heads, seq_len, head_size
        # Q: (batch_size, num_heads, seq_len, head_size), K : (batch_size, num_heads, head_size, seq_len)
        wei = Q @ K.transpose(-2, -1) * self.head_size**-0.5 # batch_size, num_heads, seq_len, seq_len
        if mask is not None:
            wei = wei.masked_fill(mask == 0, float('-inf'))
        
        wei = F.softmax(wei, dim=-1) # batch_size, num_heads, seq_len, seq_len
        out = wei @ V # batch_size, num_heads, seq_len, head_size
        # merge back now
        out = out.transpose(1,2).contiguous().view(batch_size, seq_len, d_model)

        out = self.out_proj(out)

        return out
        
class KVCache(nn.Module):

    def __init__(self, batch_size, num_heads, head_size, dtype, device):
        super().__init__()
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.head_size = head_size
        self.dtype = dtype
        self.device = device
        self.curr_write = 0
        # assume that MAX_SEQ_LEN is a global var somewhere
        self.register_buffer('K_cache', torch.zeros((batch_size, num_heads, MAX_SEQ_LEN, head_size), dtype=dtype, device=device))
        self.register_buffer('V_cache', torch.zeros((batch_size, num_heads, MAX_SEQ_LEN, head_size), dtype=dtype, device=device))

        # size of kvcache (batch_size, num_heads, num_kv_vectors, seq_len, head_size)
        # at each point the sequence length increases 

    
    def update(self, new_k, new_v):
        """
        new_k, new_v: (batch_size, num_heads, 1, head_size) — K/V for a single new token
        Appends to the cache and returns the FULL K, V accumulated so far
        (i.e. what attention needs: (batch_size, num_heads, seq_len_so_far, head_size))
        """
        self.K_cache[:, :, self.curr_write: self.curr_write + 1, :] = new_k
        self.V_cache[:, :, self.curr_write: self.curr_write + 1, :] = new_v
        self.curr_write = self.curr_write + 1

        return self.K_cache[:, :, :self.curr_write, :], self.V_cache[:, :, :self.curr_write, :]

class GQA():

    def __init__(self):
        super().__init__()
    
    def repeat_kv_heads(self, kv, num_q_heads):
        """
        kv: (batch, num_kv_heads, seq_len, head_size)  -- K or V
        num_q_heads: total number of query heads (num_q_heads must be a multiple of num_kv_heads)

        Goal: expand kv so it has num_q_heads in the head dimension, by repeating
        each kv head (num_q_heads // num_kv_heads) times, so it can be used
        directly in Q @ K^T where Q has num_q_heads heads.

        returns: (batch, num_q_heads, seq_len, head_size)
        """
        B, num_kv_heads, seq_len, head_size = kv.shape
        num_groups = num_q_heads // num_kv_heads

        kv = kv.unsqueeze(2) # batch, num_kv_heads, 1, seq_len, head_size
        kv = kv.expand(B, num_kv_heads, num_groups, seq_len, head_size) # broadcast no copy yet
        kv = kv.reshape(B, num_q_heads, seq_len, head_size)

        return kv



class BiGLM(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.tok_emb_table = nn.Embedding(vocab_size, d_model)
        self.pos_emb_table = nn.Embedding(block_size, d_model)
        self.head = Head(head_size=d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def compute_rope_freqs(head_size, base=10000.0, device='cpu'):
        """
        Goal: produce one frequency per PAIR of dimensions.
        head_size is the full vector length (e.g. 128) — but RoPE works on PAIRS,
        so there are head_size / 2 pairs (e.g. 64 pairs).

        Formula for the i-th pair's frequency (i = 0, 1, ..., head_size/2 - 1):
            freq_i = base ** (-2i / head_size)

        Notice: as i increases, the exponent (-2i/head_size) becomes more negative,
        so freq_i gets SMALLER. Smaller freq -> slower rotation as position increases.
        So pair 0 rotates fastest, the last pair rotates slowest. This mirrors the
        same idea as sinusoidal positional encodings.

        1. Build a tensor `i` containing [0, 1, 2, ..., head_size/2 - 1]
           (use torch.arange — think about what step size you need if the formula
           uses "2i" but you want to generate exponents directly)
        2. Compute freqs = base ** (-i_term / head_size) for the right i_term
        3. Return a 1D tensor of shape (head_size / 2,)
        """
        
        i = torch.arange(head_size // 2)
        freqs = base ** (- 2 * i / head_size)
        return freqs
    
    def compute_rope_angles(positions, freqs):
        """
        positions: (seq_len,)         e.g. [0, 1, 2, 3, ...] — one integer per token
        freqs:     (head_size // 2,)  from compute_rope_freqs above

        Goal: produce angles of shape (seq_len, head_size // 2), where
              angles[p, i] = positions[p] * freqs[i]

        This is exactly an outer product: every position paired with every frequency.

        TODO:
        1. positions is currently 1D (seq_len,). You need it as (seq_len, 1) so it
           can broadcast against freqs' (head_size//2,) shape and produce a 2D result.
           What operation reshapes a 1D tensor of shape (seq_len,) into (seq_len, 1)?
        2. Multiply the reshaped positions against freqs. Rely on broadcasting rather
           than an explicit loop.
        """
        positions = positions.unsqueeze(-1) # (seq_len, 1)
        angles = positions * freqs # (seq_len, 1) * (head_size//2, )
        return angles # (seq_len, head_size//2)

    def apply_rope(self, x, positions, base=10000.0):
        """
        x: (batch, num_heads, seq_len, head_size) -- Q or K
        positions: (seq_len,)
        """
        batch, num_heads, seq_len, head_size = x.shape

        freqs = self.compute_rope_freqs(head_size, base, device=x.device)
        angles = self.compute_rope_angles(positions, freqs)   # (seq_len, head_size//2)
        cos = angles.cos()   # (seq_len, head_size//2)
        sin = angles.sin()   # (seq_len, head_size//2)

        # --- design decision: which elements form a "pair"? ---
        # Convention A (split-half): pair i = (x[..., i], x[..., i + head_size//2])
        #   i.e. first half of the vector pairs with second half
        # Convention B (interleaved): pair i = (x[..., 2i], x[..., 2i+1])
        #   i.e. adjacent elements are pairs

        # We'll use Convention A (split-half) here -- it's what LLaMA/GPT-NeoX use.
        x1 = x[..., : head_size // 2]   # "first half" of each pair,  shape (..., head_size//2)
        x2 = x[..., head_size // 2 :]   # "second half" of each pair, shape (..., head_size//2)

        # cos/sin are (seq_len, head_size//2); x1/x2 are (batch, num_heads, seq_len, head_size//2)
        # broadcasting lines up seq_len and head_size//2 from the right automatically

        x1_rot = x1 * cos - x2 * sin
        x2_rot = x2 * cos + x1 * sin

        return torch.cat([x1_rot, x2_rot], dim=-1)   # back to (batch, num_heads, seq_len, head_size)

    def forward(self, idx, targets = None):
        B, T = idx.shape
        tok_emb = self.tok_emb_table(idx)
        pos_emb = self.pos_emb_table(torch.arange(T))
        x = tok_emb + pos_emb
        x = self.head(x)
        logits = self.lm_head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C  = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples = 1)
            idx = torch.cat((idx, idx_next), dim=1)

model = BiGLM()
optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)

for iter in range(max_iterations):

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none = True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long)
print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))