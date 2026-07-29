import torch 
import torch.nn as nn
import torch.nn.functional as F 

# This is the updated  rough model  following the tutorial directly 


# Can you read over the GPT implmentation ? and answer  the inline question 
# First, why we do not need an encoder layer anymore
# For me I am also very hard to follow the dementions of embedding metrix, can you also add illstrition of that 
# Can you write  line by line commment on what the line/blcok of code does and 
# Also points out which steps does the GPT strcture (1.0, or 4.1.2 etc )
#Also using the commenting in python, can visualize a flow chart on the conponent blocksof a GPT
with open ('vocab.txt', 'r', encoding = 'utf-8') as f:
    text  = f.read()
device = "cuda" if torch.cuda.is_available() else 'cpu'
device = "mps" if torch.mps.us_available() else 'cpu'

print("-------Current Device for Training is : ---------")
print(device)

block_size = 128
batch_size = 16
max_iters = 10000
learning_rate = 3e-4
eval_iters  = 250
n_embd = 350
n_head = 4 
n_layer =4 # defines how man layers of decoder we have
dropout =0.2 




chars = sorted(set(text))
vocab_size = len(chars)
string_to_int = {ch:i for i, ch in enumerate(chars)}
int_to_string = {i:ch for i, ch in enumerate(chars)}
encode  = lambda s : [string_to_int[c] for c in s]
decode  = lambda l : ''.join([int_to_string[i] for i in l])




with open("output_train.txt","r",encoding="utf-8") as file:
     train_text = file.read()
with open("output_val.txt","r",encoding="utf-8") as file:
     validation_text = file.read()
 
train_data = torch.tensor(encode(train_text),dtype=torch.long)
 
valid_data = torch.tensor(encode(validation_text), dtype= torch.long)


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

class Head(nn.Module):
    def __init__(self, head_szie):
        super().__init__()
        self.key = nn.Linear(n_embd, head_szie, bias = False) #turns ( B, T, C) => (B, T, H)
        self.query = nn.Linear (n_embd, head_szie, bias  = False)
        self.value = nn.Linear(n_embd, head_szie, bias  = False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        #so here we are making masj matrixs , but why use register buffer (to saave time)?
        #block size is the length of tokens in a batch right, it used to be the number ofCharacters in the bigram model 
        self.dropout = nn.Dropout(dropout) # still do not under stand the dropout bit 

    def forward(self, x):
        #input size(B, T, C) batch, time steps(which is number of tokens in a batch), channels
        #output size(B,T, H) batch, time , head size 

        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x) # both keys and query use the same nn.Linear with same input, so are they going to get same results

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        # to put it in simple terms, transpose make sure the  attention score matrix is aligned in the following way 
        #  a , b, c ,d  
        # a
        # b
        # c
        # d 
        # it flips the last and second last dementions 
        # so query (B, T, H) is multiplaying with key (B, H, T)
        # also it applys the 1/sqrt scaling (helps to even out the dot products ( attention score), so it helps the transformer to understand more evenly ) 
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v  = self.value(x)
        out = wei @ v
        return  out
class MultiHeadAttention(nn.Module):
    def __init__(self, n_head,head_szie):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_szie) for _ in range (n_head)]) #Allows multiple heads running in parrale 
        self.proj = nn.Linear(head_szie * n_head, n_embd)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim = -1 ) #(B, T, F) ==> (B,T,[h1,h1,h1,h2,h2...])
        out = self.dropout(self.proj(out))
        return out 


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)) 
        #what does the drop out do?
        #where doe sthe "4" comes from 
        #what does nn.linear do ? what does it return 

    def  forward(self, x):
        return  self.net(x)

class Block(nn.Module):
    #These blocks are decoders
    def __init__(self, n_embd, n_head):
        super().__init__()
        #rememebr n_embd is number of features this token has 

        head_szie  = n_embd // n_head # how many features each head is capturing 
        # What is head? is it a vector 
        # Each decoder contains Multihead Attention --> Residual Connection /Normalization --> Feed Forearw---> Residual Connection and then Normalization  ataing   
        self.sa = MultiHeadAttention(n_head , head_szie)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        y=self.sa(x) #self attentional 
        x=self.ln1(x+y) # normalization
        y=self.ffwd(x) #feedforward 
        x=self.ln2(x+y) #layer norm
        return x
'''============================================================'''

def generate_from_prompt( model: nn.Module, prompt: str,max_new_tokens: int) -> str: 
    """  
    Encode a prompt, generate additional tokens, and decode the result.
    """

    if not prompt:
        # Use one starting token when the prompt is empty.
        prompt_ids = [0]
    else:                                                                                                                                                                                                          
        prompt_ids = encode(prompt)

    context = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    model.eval()

    generated_ids = model.generate(
        context,
        max_new_tokens=max_new_tokens
    )

    return decode(
        generated_ids[0].tolist()
    )



class GPTV1Model(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table  = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size,n_embd) 
        #Creating a embedding vector of size n-embed, each element in the vector stores some information about the token
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)]) # This line above makes  4 layers of decoder.
        #Also what is this python syntax *[]
    
        self.ln_f = nn.LayerNorm(n_embd) # final layer of normalization 
        self.lm_head = nn.Linear(n_embd, vocab_size) # after decoder is  done output into linear to product logits
        self.apply(self._init_weights)
    def _init_weights(self, modelue):
        # Taking care of case where the initial parameters results init
        # the loss is too big, too much outlier, result in unstable model 
        # the loss is too small, there is nothing to learn for the model
        # the weight here are used to make the stanadrd deviation stable so  the model can learn effectively
        if isinstance(modelue, nn.Linear):
            torch.nn.init.normal_(modelue.weight, mean = 0.0 , std = 0.02)
            if modelue.bias is not None:
                torch.nn.init.zeros_(modelue.bias)
        elif isinstance (modelue, nn.Embedding):
            torch.nn.init.normal_(modelue.weight, mean = 0.0,  std = 0.02)




    def forward(self, index , targets = None):
        
        
        B,T = index.shape                              
        tok_emb = self.token_embedding_table(index) #(B,T,C)
        pos_emb= self.position_embedding_table(torch.arange(T, device = device)) #(T,C)
        x = tok_emb + pos_emb  # Finished  Embeding and pos encoding
        x = self.blocks(x) # Feeding the lays of decoder 
        x = self.ln_f(x)  # Apply final layer normalization
        logits = self.lm_head(x)  # Apply linearnizaion fro logits 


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
            
            # Keep only the most recent block_size tokens.
            index_condition = index[:, -block_size:]
            # The model now receives no more than block_size tokens.
            logits, _ = self(index_condition)
            #logits, loss  = self.forward(index)  
            logits = logits[:, -1 , :] 
            probs = F.softmax(logits, dim = -1) 
            index_next  = torch.multinomial(probs, num_samples = 1)           
            index = torch.cat((index, index_next), dim = 1)
        return index


model = GPTV1Model(vocab_size)
model.to(device)



print('----------Optimizer Start----------------------')
optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)
counter = 1
for iter in range(max_iters):
    print (f"===Optimizer Loop {counter} Start ===")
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

prompts = [
    "The",
    "The history of",
    "Artificial intelligence is",
    (
        "The development of modern computing has changed "
        "the way people communicate and work"
    )
]


for prompt in prompts:
    print("\n" + "=" * 70)
    print(f"Prompt length: {len(encode(prompt))} tokens")
    print(f"Prompt: {prompt!r}")
    print("-" * 70)

    result = generate_from_prompt(
        model=model,
        prompt=prompt,
        max_new_tokens=300
    )

    print(result)



context = torch.zeros((1,1), dtype = torch.long, device = device) # create tensor([[0]])
generate_chars  = decode(model.generate(context, max_new_tokens = 500)[0].tolist())
print(generate_chars)

