import torch 

randint  = torch.randint(-100, 200, (6,))
print("this is rand int")
print(randint)
tensor = torch.tensor([[1,2], [2,4.2], [5.9,8.8]])
print("this tenosr \n")
print(tensor)
zeros = torch.zeros(2,3)
print("this zeros \n")
print(zeros)
ones  = torch.ones(3,4)
print("this ones \n")
print(ones)

arrange = torch.arange(5)
print("this arrange \n")
print(arrange)

linspace = torch.linspace(3,10, steps = 5)
print("this line space  \n")
print(linspace)


logspace = torch.logspace(start=-10, end=10, steps=5)
print("this logspace \n")
print(logspace)

eye = torch.eye(5)
print("this eye \n")
print(eye)

probs = torch.tensor([0.1, 0.3, 0.6])
samples =  torch.multinomial(probs, num_samples = 1)
print("this nultinomal")
print(samples)

out = torch.tril(torch.ones(4,4))
print("this  tril")
print(out)

out = torch.triu(torch.ones(4,4))
print("this  triu")
print(out)

mask_fill = torch.zeros(5,5).masked_fill(torch.tril(torch.ones(5,5)) == 0, float('-inf'))
print("this masked fill")
print(mask_fill)

input = torch.zeros(2,3,4)
out = input.transpose(0,2)
print("this is transpose")
print(out.shape )


ten1 = torch.tensor([1,2,3])

ten2 = torch.tensor([4,5,6])

ten3 = torch.tensor([7,8,9])

# Stack multiple tensor upon each other and increse the dimention 
stacked_tensor = torch.stack([ten1, ten2, ten3])
print ("this is stack\n")
print(stacked_tensor)


import torch.nn as nn 
sample = torch.tensor([10.,10.,10])
linear = nn.Linear(3,3, bias = False )
print(linear(sample))


import  torch.nn.functional as F 
#[e², e⁴, e⁶] 
#[7.39, 54.60, 403.43]
#7.39 + 54.60 + 403.43 = 465.42
'''
7.39 / 465.42   = 0.0159
54.60 / 465.42  = 0.1173
403.43 / 465.42 = 0.8668

'''
#[0.0159, 0.1173, 0.8668]

'''
2.0 → small probability
4.0 → medium probability
6.0 → high probability
'''
softmax_output=F.softmax(torch.tensor([2.0, 4.0, 6.0]), dim =-1)
print(softmax_output)
