
import  torch
import time 
import numpy as np 
import torch.nn  as nn 
from torch.nn import functional as F 

device  = 'cuda' if torch.cuda.is_available() else 'cpu'
print (device)

#torch_rand1 = torch.rand(1000,1000,1000).to(device)
#torch_rand2 = torch.rand(1000,1000, 1000).to(device)
#np_rand1  = torch.rand(1000,1000)
#np_rand2  = torch.rand(1000,1000)

#start_time  = time.time()
#Matric Mulplitcation in pytorch used  "@"
#rand = (torch_rand1 @ torch_rand2)
#end_time = time.time()

#elapsed_time  = end_time-start_time
#print(f"{elapsed_time:.8f}")


#Activation Funvtions
#Activation function add  non-linearity into a linear newwork, so the model can handle more complex pattern 
#Note linearn network only result in linearn result 

#ReLu : If a input is below 0 then it output 0, else it output the original value 
#ReLu is a non linearn:
x = torch.tensor([-0.05], dtype = torch.float32)

y = nn.ReLu(x)
print(y)
#Sigmod :  1/(1+exp(-x))
#Generalized a input into (-1 , 1)

z = F.sigmod(x)
w = F.tanh(x)







