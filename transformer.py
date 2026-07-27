### Transformer

# 1. Input 
# 2. Embedding, storing vector on what a token might means, it is totally random in the beginning  but will be adjusted as training progress 
# 3. Positional Encoding(using learnable parameters), word's meaning in a sentence is also related to its position in the sentence. For the same word in different position of the sentence means differently. These days it mostly use positional embedding rather than encoding. 
# 4. N layers of encoder 
# 4.1 Each Encoder start with Multi Head Attention 
# 4.1.1  Multihead (Self Attentional uses Keys, Query, Value to determine which word will should get most attention)
# 4.1.2 Keys is a tensor for each word in a sentence representing  "their meaning, what they can offer " 
# 4.1.3 Query is a tensor for each word represetning ('what am I looking for'), if another word in the sentence contents a key that related to the query, then it is good  (high attention score)
# 4.1.4 Dot Product (K, Q) output to scaling
# 4.1.5 Scale by 1 /sqrt(row count in the Keys) dont know why we need scaling here
# 4.1.6 use the torch.tril for masking, this is to keep the learning focus on the current context without looking at what is coming next 
# 4.1.7 Softwmax  to normalize ( to give confidence to a model on what is more important in a sentence ?) this output the final attention score for the layer 
# 4.1.8 Mulply the attention score matrix with the Value (Value is the information passed onto  antoher token when the word is maching with other token )  


# 4.2 Resuidual Connection (add) then normalize, it is a connector that allows the feed forward loop to add  the original input and calcualted output. This is to pervent forgetting things (Add & Norm, Post Norm), there is also  (Norm & Add) , Pre Norm
# 4.3 Feed Forward (Lineaer -> ReLu -> Linear -> ReLu) then to the next encoder 

# 5. out put of the last encoder will output into each individual decoder 
# 6. After the the last decoder , output into nn.Linearn, 
# 7. Then output into softmax to generate probalility
# 8 Use the parabability to generate  answers 

# Though we are not going build encoder -decoder transformer 

# GPT stands for Genrated Pretrained Transformer, does not have encoder part.


### Decoder Only Transformer Archetechture

#1. Input token IDs

#2. Token embedding
#   Converts each token ID into a learned vector.

#3. Positional embedding
#   Adds information about where each token occurs in the sequence.
#   Attention by itself does not understand token order.

#4. Pass the embeddings through N Transformer blocks.

#4.1 Layer normalization

#4.2 Masked multi-head self-attention

#    4.2.1 Create query, key and value vectors from each token representation.
#
#    4.2.2 Queries describe what information each token is looking for.
#
#    4.2.3 Keys describe how each token can be matched by queries.
#
#    4.2.4 Values contain the information that will actually be retrieved.
#
#    4.2.5 Calculate query-key similarity:
#          Q @ K transpose
#
#    4.2.6 Scale by:
#          1 / sqrt(head_size)
#
#    4.2.7 Apply a causal lower-triangular mask so a token cannot
#         attend to future tokens.

#    4.2.8 Apply softmax to convert scores into attention weights.

#    4.2.9 Multiply attention weights by the value vectors.

#    4.2.10 Run several attention heads, concatenate their outputs,
#           and apply a final projection.

#4.3 Add the attention output to the original representation
#    using a residual connection.

#4.4 Apply another layer normalization.

#4.5 Feed-forward network:
#    Linear → ReLU/GELU → Linear

#4.6 Add the feed-forward output using another residual connection.

#5. Repeat the Transformer block N times.

#6. Apply a final layer normalization.

#7. Apply nn.Linear(n_embd, vocab_size) to produce logits.

#8. During training:
#   pass logits directly into cross-entropy loss.

#9. During generation:
#   apply softmax to the final-position logits and sample the next token.



































