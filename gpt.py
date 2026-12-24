import torch
import torch.nn as nn
from torch.nn import functional as F
## this is decoder only transformer, here we learn to predict the next token given the previous tokens
## but there is nothing to condition the input so the encoder block is used for that

batch_size = 32 # describes the number of independent sequences we will process in parallel
block_size = 8 # maximum context length for predictions
max_iterations = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200 # 
n_embd = 32 # size of the embedding vector for each token (this is d_model in the original transformer paper)
n_head = 6 # number of self-attention heads in each transformer block
n_layer = 6 # number of transformer blocks in the model
# d_head is the head_size
torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()


chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers

stoi = { ch:i for i, ch in enumerate(chars)}
itos = { i:ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

#train and test splits

data = torch.tensor(encode(text), dtype = torch.long)
n = int(0.9 * len(data)) # first 90% will be train, rest is validation
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i: i + block_size] for i in ix])
    y = torch.stack([data[i + 1: i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad() # tells PyTorch not to compute gradients for the operations in this function, which saves memory and computations during evaluation
# pytorch usually stores all the intermediate results of computations to compute gradients during backpropagation, 
# but during evaluation we don't need gradients, so we can save memory and computations by disabling gradient tracking
def estimate_loss(): # averages loss over multiple batches to get a more accurate estimate of the loss
    out = {}
    model.eval() # puts the model in evaluation mode, which affects certain layers like dropout and batch normalization that behave differently during training and evaluation
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train() # puts the model back in training mode
    return out

class Head(nn.Module): # this is derived from nn.Module, so it is a PyTorch module, which means it can be used as a layer in a neural network
    "one head of self-attention, it is called self attention as the QKV are derived from the same input"
    # Karpathy said: ATTENTION IS A COMMUNICATION MECHANISM
    # Here we describe nodes in a directed graph, and how they talk to each other
    def __init__(self, head_size): # Is init a constructor? yes it is, it is called when we create an instance of the class
        super().__init__() # what does this do? It calls the constructor of the parent class (nn.Module) to initialize the module. This is necessary because nn.Module has its own initialization that needs to be done for the module to work properly.
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size, bias=False) # what info do I contain?
        self.query = nn.Linear(n_embd, head_size, bias=False) # what info I am looking for?
        # value is essentially the aggregation mechanism
        self.value = nn.Linear(n_embd, head_size, bias=False) # what info do I communicate to others?
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) # lower triangular matrix to mask out future tokens - decoder
        # why register buffer? it tells pytorch that this is not a parameter to be learned, but it is a tensor that should be part of the module's state (e.g., saved and loaded with the model)'
        # if we would have done self.tril = ... then it would work locally but it wouldnt move the model to GPU
        # if we made it a parameter then it would show up in model parameters and it would be updated during training which we dont want
        self.dropout = nn.Dropout(0.2) # dropout to prevent overfitting

    def forward(self, x):

        B, T, C = x.shape
        k = self.key(x) # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)
        v = self.value(x) # (B, T, head_size)

        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2, -1) * self.head_size**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T) - mask out future tokens
        wei = F.softmax(wei, dim = -1 ) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        out = wei @ v # (B, T, head_size)
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel, each head has its own QKV and they are
        concatenated at the end and projected down to the original embedding size
    """

    def __init__(self, num_heads, head_size):
        super().__init__()
        # create a list of heads, each head is an instance of the Head class, this lets the model learn different types of attention patterns in parallel
        # and concatenation later will allow the model to combine these different patterns into a richer representation
        # so num_heads * head_size = n_embd, so that the concatenated output of all heads has the same dimension as the input embedding size
        # this can be passed down to the layer below
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd) # project the concatenated output of all heads back down to the original embedding size
        self.dropout = nn.Dropout(0.2) # dropout to prevent overfitting
    
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
    # concatenate the outputs of each head along the last dimension (which is head_size), so the output has shape (B, T, num_heads * head_size)

class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity, this is used to transform
        the output of the self-attention multiple heads into a richer representation"""
    # this mlp would allow the model to "think" about the info it has received from the multiple self attention blocks
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), # project up to 4 times the embedding size
            nn.ReLU(), # non-linearity
            nn.Linear(4 * n_embd, n_embd), # project back down to the original embedding size
            nn.Dropout(0.2) # dropout to prevent overfitting
        )
    
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation"""

    def __init__(self, n_embd, n_head):
        # n_head is the number of self-attention heads, n_embd is the embedding size
        super().__init__()
        head_size = n_embd // n_head
        self.sa  = MultiHeadAttention(n_head, head_size)
        self.mlp = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd) # layer normalization, this normalizes the input to the self-attention block
        self.ln2 = nn.LayerNorm(n_embd) # layer normalization, this normalizes the input to the feed forward block

    def forward(self, x):
        x = self.sa(self.ln1(x)) + x # residual connection, this allows the model to learn an identity function if it wants to, which helps with training deep networks
        x = self.mlp(self.ln2(x)) + x # residual connection
        return x

class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # each position also gets its own embedding, which is added to the token embeddings to give the model a sense of order in the sequence
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # self.sa_head = Head(n_embd) # one self-attention head
        # self.sa_heads = MultiHeadAttention(num_heads = 4, head_size = n_embd//4) # 4 heads of self-attention
        # self.mlp = FeedForward(n_embd) # feed forward layer to transform the output of the self-attention heads
        # self.blocks = nn.Sequential(
        #     Block(n_embd, n_head = 4),
        #     Block(n_embd, n_head = 4),
        #     Block(n_embd, n_head = 4),
        #     nn.LayerNorm(n_embd),
        # )
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)
    
    def forward(self, idx, targets = None):
        B, T = idx.shape
        # idx and targets are both (B, T) tensor of integers
        tok_embd = self.token_embedding_table(idx) # (B, T, n_embd)
        pos_embd = self.position_embedding_table(torch.arange(T, device=device)) # (T, n_embd)
        x = tok_embd + pos_embd # (pos_embd is right aligned to add a batch dimension and then broadcasted to (B, T, n_embd))
        # x = self.sa_heads(x) # (B, T, n_embd)
        # x = self.mlp(x) # (B, T, n_embd)
        x = self.blocks(x) # (B, T, n_embd)
        logits = self.lm_head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C) # this makes them a 2D tensor into a 1D tensor and collapses the T dimension which is the context length

            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            #crop the context to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # take only the last token and produce the next token (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # for each batch B produce one token so output is (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

model = BigramLanguageModel()
m = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)

for iter in range(max_iterations):

    #every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True) # zero out the gradients before running the backward pass
    loss.backward() # compute the gradients
    optimizer.step() # update the parameters based on the gradients


context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
