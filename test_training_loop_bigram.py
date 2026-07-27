import torch 
import torch.nn as nn
import torch.nn.functional as F 

with open ('wizard_of_oz.txt', 'r', encoding = 'utf-8') as f:
    text  = f.read()
device = "Cuda" if torch.cuda.is_available() else 'cpu'

print("-------Current Device for Training is : ---------")
print(device)

block_size = 16
batch_size = 16
max_iters = 30000
learning_rate = 3e-4
eval_iters  = 250


chars = sorted(set(text))
vocab_size = len(chars)
string_to_int = {ch:i for i, ch in enumerate(chars)}
int_to_string = {i:ch for i, ch in enumerate(chars)}
encode  = lambda s : [string_to_int[c] for c in s]
decode  = lambda l : ''.join([int_to_string[i] for i in l])

data = torch.tensor(encode(text), dtype = torch.long)


print('------- Data Extracted and Made into Tensor----------')
print('------- The first 100 characters is as follows----------')
print(data[:100])

n = int(len(data)*0.8)
train_data = data[:n]
valid_data = data[n:]


def get_batch (split):
    data = train_data if split == 'train'  else  valid_data
    ix = torch.randint(len(data)-block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1 :i+block_size+1] for i in ix])
    x,y = x.to(device), y.to(device)

    return x , y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval() 
    for split in ['train', 'val']:
        losses  = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model.forward(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
                                                                                                           
    model.train()
    return out

class BigramLanModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table  = nn.Embedding(vocab_size, vocab_size)
    def forward(self, index , targets = None):
        logits = self.token_embedding_table(index)
        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape                               
            logits = logits.view(B * T, C) 
            targets = targets.view(B * T) 
            loss = F.cross_entropy(logits, targets) 
        return logits, loss
    def generate(self , index, max_new_tokens): 
        for _ in range (max_new_tokens):
            logits, loss  = self.forward(index)  
            logits = logits[:, -1 , :] 
            probs = F.softmax(logits, dim = -1) 
            index_next  = torch.multinomial(probs, num_samples = 1)           
            index = torch.cat((index, index_next), dim = 1)
        return index


model = BigramLanModel(vocab_size)
model.to(device)

print('----------Optimizer Start----------------------')
optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)
counter = 1
for iter in range(max_iters):
    #print (f"===Optimizer Loop {counter} Start ===")
    if iter % eval_iters == 0:
        losses = estimate_loss()
        print(f"At steps{iter}, train loss is {losses['train']:.4f}, val losses is{losses['val']:.4f}")

    xb, yb  = get_batch('train')
    logits , loss  = model.forward(xb, yb) 
    optimizer.zero_grad(set_to_none = True)
    loss.backward() 
    optimizer.step() 
    xb, yb  = get_batch('train')
    #print (f"===Optimizer Loop {counter} End ===")
    counter=counter+1
print(loss.item())

print('----------Optimizer End ----------------------')

context = torch.zeros((1,1), dtype = torch.long, device = device) # create tensor([[0]])
generate_chars  = decode(model.generate(context, max_new_tokens = 500)[0].tolist())
print(generate_chars)



