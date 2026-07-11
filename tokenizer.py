# find all the unique characters in the text
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
print("unique characters:", ''.join(chars))
print("vocab size:", vocab_size)

# build a mapping from characters to integers and back
stoi = { ch:i for i,ch in enumerate(chars) }   # string to int
itos = { i:ch for i,ch in enumerate(chars) }   # int to string

def encode(s):
    return [stoi[c] for c in s]        # string -> list of ints

def decode(l):
    return ''.join([itos[i] for i in l])  # list of ints -> string

# quick test
print(encode("hii there"))
print(decode(encode("hii there")))

# find all the unique characters in the text
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

import torch

# encode the entire text dataset into a tensor of integers
data = torch.tensor(encode(text), dtype=torch.long)
print(data.shape, data.dtype)
print(data[:100])  # first 100 tokens as integers

# split into train and validation sets
n = int(0.9 * len(data))  # first 90% is train, rest is val
train_data = data[:n]
val_data = data[n:]

block_size = 8  # how many characters of context the model looks at, to predict the next one

x = train_data[:block_size]
y = train_data[1:block_size+1]
for t in range(block_size):
    context = x[:t+1]
    target = y[t]
    print(f"when input is {context.tolist()} the target is: {target}")

torch.manual_seed(1337)  # for reproducibility
batch_size = 4   # how many independent sequences we process in parallel
block_size = 8   # context length (already defined above, just noting it)

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))  # pick batch_size random starting points
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

xb, yb = get_batch('train')
print('inputs:')
print(xb.shape)
print(xb)
print('targets:')
print(yb.shape)
print(yb)

print('----')

for b in range(batch_size):     # batch dimension
    for t in range(block_size): # time dimension
        context = xb[b, :t+1]
        target = yb[b,t]
        print(f"when input is {context.tolist()} the target is: {target}")