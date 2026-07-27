import torch 
import torch.nn as nn 
import torch.nn.functional as F 

with open ('wizard_of_oz.txt', 'r', encoding = 'utf-8') as f:
    text  = f.read()
device = "Cuda" if torch.cuda.is_available() else 'cpu'
print(device)
block_size  = 8
batch_size = 4
max_iters = 10000
learning_rate = 1e-4
eval_iters  = 250 
# Tokenizer include encoder and decoder
# This is a character level tokenizer
# It convert each character int integer 

# Character Level Tokenizer VS Word Level Tokenizer 
# Small Vocab Base ------ Larger Vocab Base 
# Many Tokens to Encode (worse  attention)  ------- Less Tokens to Encode(better attention)
chars = sorted(set(text))
vocab_size = len(chars)

string_to_int ={ch:i for i, ch in enumerate(chars)}
int_to_string ={i:ch for i, ch in enumerate(chars)}
encode  = lambda s : [string_to_int[c] for c in s]
decode  = lambda l : ''.join([int_to_string[i] for i in l])

encoded_hello = encode('hello')
#print(encoded_hello)
#decoded_hello = decode(encoded_hello)
#print (decoded_hello)
data = torch.tensor(encode(text), dtype = torch.long)
print(data[:100])

## Training/Val Split & the Bigram Premise
## Bigram means give the current data predict the next
n = int(len(text)*0.8)
train_data = data[:n]
val_data  = data [n:]


def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data)-block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    # This make x has a demention of [Batch, Time(Block Size)]
    y = torch.stack([data[i+1 :i+block_size+1] for i in ix])
    x,y = x.to(device), y.to(device) 
    return x,y 
x,y = get_batch('train')


# tell pytorch to not track  gradient within this function 
@torch.no_grad()
def estimate_loss():
    out = {}
    #turn on the eval mode of the model 
    model.eval() 
    #checking loss for both training data set and validation data set 
    for split in ['train', 'val']:
        losses  = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model.forward(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    #switch the model back to training mode 

    model.train()
    return out



'''
x = train_data[:block_size]
y = train_data[1:block_size+1]

for t in range(block_size):
    context = x[:t+1]
    target = y[t]
    print(f"when input is {context.tolist()} the target is {target}")
'''
## A full training loop 
##1. Model makes prediction on the learning vertors  (weight bias etc )
##2. Loss function measures how wrong it was
##3. Backpropagation calculates which parameters caused the error by calculate gradients on the loss function 
##4. Optimizer adjusts those parameters to reduce future loss base on the gradients/gradients decents 
    ## Paramters optimizer might adjust 
    ## embedding vectors
    ## linear layer weights
    ## bias values
    ## attention weights
    ## neural network parameters
## Learning rate
    ## Defines how large of a step a slope should change
## Backpropagation and Optimizer 
    ## Chain rule → ud by backpropagation
    ## Backpropagation → calculates gradients
    ## Gradient descent / optimizer → updates parameters
    
class BigramLanguageModel (nn.Module):
    def __init__ (self, vocab_size):
        super().__init__()
        #For this model 
        #For each input character, directly store a vector of logits for the next character.  
        #Example Suppose each the vocab size is 4 
        #input "a" -> scores for next [a, b, c, space]
        #input "b" -> scores for next [a, b, c, space]
        #input "c" -> scores for next [a, b, c, space]
        #input " " -> scores for next [a, b, c, space]
        self.token_embedding_table  = nn.Embedding(vocab_size, vocab_size)
        
    def forward(self, index , target):
        # Logit are pre_softmax (softmax are normalized probablity by Expontinating), raw unormalized  that scores that represent the likelyhood of the next  token given a token initially. It is not probability yet
        logits = self.token_embedding_table(index, targets = None)
        if targets is None:
            loss = None 
        else:
            #Batch, Time(Sequence of possible char in this case or the block size), Chanles (Vocab Size)
            B,T,C = logits.shape # return torch.Size([x,x,x])                               
            logits = logits.view(B * T, C) # put them back into a tensor via different demention
            targets = targets.view(B * T) 
            loss = F.cross_entropy(logits, targets) # the flattening of the tensor above is to make sure it works with the entropy function =
        return logits, loss
    def generate(self , index, max_new_tokens):
        # index is B,T array of indices in the current context 
        for _ in range (max_new_tokens):
            logits, loss  = self.forward(index) # prediction of the sequence 
            logits = logits[:, -1 , :] # focus on last time setup 
            probs = F.softmax(logits, dim = -1) #apply softmaxt to get probablity
            index_next  = torch.multinomial(probs, num_samples = 1) #sample one next  token  from the dirstibution           
            index = torch.cat((index, index_next), dim = 1) # append the sampled next index into the sequene

        # note the model does not contain the full training loop, it meresly make the prediction 
        return index


model = BigramLanguageModel(vocab_size)
model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)
#Types of Possible optimizer 
#Means Square Error - Simplest - CommonLost Function 
#Gradient Descent - adjust the parameter so the loss function's' gradient is going flat
#Moementum - add additional Moementum parameters to , helps the optimizer move in the right direction 
#RMSprop - helps parameter oscilation 
#Adam 
#AdamW 




for iter in range(max_iters):
    if iter % eval_iters == 0;
        losses = estimate_loss()
        print(f"At steps{iter}, loss is {losses")        

    xb, yb  = get_batch('train')

    logits , loss  = model.forward(xb, yb) # Make Prediction , generate loss
    #removes them and recreates them when needed.
    optimizer.zero_grad(set_to_none = True) 
    #By the pytorch desgin  if we do not use  zero_grad() then the gradient is added after loss.backward() each iteration 
    #iteration 1 gradient: 0.5
    #iteration 2 gradient: 0.5 + new gradient
    #iteration 3 gradient: previous gradients + new gradient

    #For normal training this is wrong, as each iteration only needs to care
    loss.backward() # Backpropagation calculates the gradient of the loss with respect to each parameter. 
    optimizer.step()# Optimizer adjustment 

print(loss.item())
'''
Brief Comparison 

LR = 3e-4 , Iteration = 3k --> Loss  3.688
LR = 3e-4,  Iteration = 10k--->Loss  3.87    
LR = 2e-4 , Iteration = 3k --> Loss  4.355
'''



context = torch.zeros((1,1), dtype = torch.long, device = device) # create tensor([[0]])
# 0 is the index of token ID, Token ID 0 is stored as a (1,1) tensor, where Batch Size = 1 and Time Sequence = 1 
generate_chars  = decode(m.generate(context, max_new_tokens = 500)[0].tolist()) 
print(generate_chars)
 

