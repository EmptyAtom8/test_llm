import  torch
import time 
import numpy as np 

device  = 'cuda' if torch.cuda.is_available() else 'cpu'
print (device)

torch_rand1 = torch.rand(1000,1000,1000).to(device)
torch_rand2 = torch.rand(1000,1000, 1000).to(device)
np_rand1  = torch.rand(1000,1000)
np_rand2  = torch.rand(1000,1000)

start_time  = time.time()
#Matric Mulplitcation in pytorch used  "@"
rand = (torch_rand1 @ torch_rand2)
end_time = time.time()

elapsed_time  = end_time  - start_time
print(f"{elapsed_time:.8f}
"
