# Embedding uses vectors to represent each character in the vocabulary. These vectors are random and meaningless at first, but during training they are adjusted so they capture useful patterns for the model’s task.

import torch
import torch.nn as nn

chars = ["a", "b", "c", " "]
vocab_size = 1000

embedding_dim = 100

embedding = nn.Embedding(vocab_size, embedding_dim)

x = torch.LongTensor([1, 5, 3, 2])  # a, b, c

out = embedding(x)

print(out)
print(out.shape)

## Matrix Multiplicatication
## Simple case 3 by 2 @ 2 by 3  ==> 3 by 3  
## A = [
##  [1, 2],
##  [3, 4],
##  [5, 6]
##  ]

##  B  = [
##  [7,  8,  9],
##  [10, 11, 12]
##  ]

##A @ B = [
##  [27,  30,  33],
##  [61,  68,  75],
##  [95, 106, 117]
## ]
A = torch.tensor([
    [1, 2],
    [3, 4],
    [5, 6]
])

B = torch.tensor([
    [7,  8,  9],
    [10, 11, 12]
])

C = A @ B

print(C)
print(C.shape)

## make sure the data type is the sameb between the 2 multiplying matrix 
int_64 = torch.randint(0,4,(3,2)).float() #low bound, high bound, size of the matrix
## remeber to cast the type 
float_32 = torch.rand(2,3) #size of hte Matrix
res = int_64 @ float_32


