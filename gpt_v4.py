import torch
import torch.nn as nn
import torch.nn.functional as F

# In this refined model, traiing dat ais no longer the wizard of oz 

# ============================================================
# GPT FLOW CHART
# ============================================================
#
# Text
#   │
#   ▼
# Character token IDs                         [Step 1.0]
# Shape: (B, T)
#   │
#   ├──► Token embedding                     [Step 2.0]
#   │     Shape: (B, T, C)
#   │
#   └──► Position embedding                  [Step 3.0]
#         Shape: (T, C)
#                │
#                ▼
#       Add token + position embeddings
#                │
#                ▼
#   ┌──────────────────────────────────────┐
#   │ Transformer block × n_layer         │ [Step 4.0]
#   │                                      │
#   │ LayerNorm                            │ [Step 4.1]
#   │     ↓                                │
#   │ Masked multi-head attention          │ [Step 4.2]
#   │     ↓                                │
#   │ Residual addition                    │ [Step 4.3]
#   │     ↓                                │
#   │ LayerNorm                            │ [Step 4.4]
#   │     ↓                                │
#   │ Feed-forward network                 │ [Step 4.5]
#   │     ↓                                │
#   │ Residual addition                    │ [Step 4.6]
#   └──────────────────────────────────────┘
#                │
#                ▼
#       Final LayerNorm                    [Step 5.0]
#                │
#                ▼
#       Linear language-model head         [Step 6.0]
#                │
#                ▼
#       Logits: (B, T, vocabulary_size)
#          ┌─────┴─────┐
#          ▼           ▼
#   Cross-entropy   Softmax + sampling
#    training          generation
#   [Step 7.0]       [Step 8.0]
# ============================================================


# Makes random operations reproducible while learning/debugging.
torch.manual_seed(1337)


# PyTorch expects the lowercase string "cuda", not "Cuda".
device = "cuda" if torch.cuda.is_available() else "cpu"

print("------- Current training device -------")
print(device)


# ============================================================
# MODEL HYPERPARAMETERS
# ============================================================

# Maximum number of tokens one sequence can contain.
#
# Because this is a character tokenizer, one token is one character.
# Each training sample therefore contains 16 characters.
block_size = 128

# Number of separate sequences processed together.
batch_size = 16

max_iters = 30_000
learning_rate = 3e-4

# How often training/validation loss is displayed.
eval_interval = 250

# Number of batches used to estimate average loss.
eval_iters = 100

# C: number of features representing each token.
n_embd = 350

# Number of parallel attention heads.
n_head = 5

# Number of Transformer blocks.
n_layer = 4

# Probability must be between 0 and 1.
# dropout = 2 would be invalid.
dropout = 0.2


# n_embd must divide evenly between the attention heads.
#
# Here:
#
# 300 / 4 = 75 features per head
assert n_embd % n_head == 0


# ============================================================
# STEP 1.0: LOAD AND TOKENIZE THE TEXT
# ============================================================

with open("vocab.txt", "r", encoding="utf-8") as f:
    text = f.read()


# Get all unique characters in the training text.
chars = sorted(set(text))

# Number of possible characters the model can predict.
vocab_size = len(chars)


# Character -> integer ID.
#
# Example:
# {
#     "\n": 0,
#     " ": 1,
#     "!": 2,
#     ...
# }
string_to_int = {
    character: integer
    for integer, character in enumerate(chars)
}


# Integer ID -> character.
int_to_string = {
    integer: character
    for integer, character in enumerate(chars)
}


def encode(value: str) -> list[int]:
    """Convert a string into character token IDs."""
    return [string_to_int[character] for character in value]


def decode(token_ids: list[int]) -> str:
    """Convert character token IDs back into a string."""
    return "".join(int_to_string[token_id] for token_id in token_ids)


# Entire book represented as one long 1D tensor of token IDs.
#
# Shape:
#     (number_of_characters,)


train_text = ""
validation_text = ""

with open("output_train.txt","r",encoding="utf-8") as file:
    train_text = file.read()
with open("output_val.txt","r",encoding="utf-8") as file:
    validation_text = file.read()

train_data = torch.tensor(encode(train_text),dtype=torch.long)

valid_data = torch.tensor(encode(validation_text), dtype= torch.long)


def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return one batch of input sequences and their shifted targets.

    x shape: (B, T)
    y shape: (B, T)

    Example:

        x = "Hello worl"
        y = "ello world"

    At every position, y contains the next token that x should predict.
    """

    selected_data = train_data if split == "train" else valid_data

    # Select batch_size random sequence starting positions.
    #
    # Shape:
    #     (B,)
    ix = torch.randint(
        len(selected_data) - block_size,
        (batch_size,)
    )

    # Create B input sequences, each containing T tokens.
    #
    # Shape:
    #     (B, T)
    x = torch.stack([
        selected_data[start:start + block_size]
        for start in ix
    ])

    # Targets are shifted forward by one token.
    #
    # Shape:
    #     (B, T)
    y = torch.stack([
        selected_data[start + 1:start + block_size + 1]
        for start in ix
    ])

    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss() -> dict[str, torch.Tensor]:
    """
    Estimate average training and validation losses.

    @torch.no_grad() prevents PyTorch from constructing a
    backpropagation graph, saving memory and computation.
    """

    output = {}

    # Turns dropout off and puts modules in evaluation mode.
    model.eval()

    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)

        for iteration in range(eval_iters):
            inputs, targets = get_batch(split)

            # Calling model(...) is preferred over model.forward(...).
            logits, loss = model(inputs, targets)

            losses[iteration] = loss.item()

        output[split] = losses.mean()

    # Turns dropout back on for training.
    model.train()

    return output


# ============================================================
# ONE SELF-ATTENTION HEAD
# ============================================================

class Head(nn.Module):
    """
    One masked self-attention head.

    Input:
        x: (B, T, C)

    Output:
        out: (B, T, H)

    Where:
        B = batch size
        T = sequence length
        C = embedding dimension
        H = head size
    """

    def __init__(self, head_size: int):
        super().__init__()

        self.head_size = head_size

        # ====================================================
        # STEP 4.2.1: Q, K AND V PROJECTIONS
        # ====================================================
        #
        # Every Linear layer maps:
        #
        #     C features -> H features
        #
        # Input shape:
        #     (B, T, C)
        #
        # Output shape:
        #     (B, T, H)
        #
        # These three layers have different learned weights,
        # even though they receive the same x.

        self.key = nn.Linear(
            n_embd,
            head_size,
            bias=False
        )

        self.query = nn.Linear(
            n_embd,
            head_size,
            bias=False
        )

        self.value = nn.Linear(
            n_embd,
            head_size,
            bias=False
        )

        # Causal mask:
        #
        # True  False False False
        # True  True  False False
        # True  True  True  False
        # True  True  True  True
        #
        # Rows represent query positions.
        # Columns represent key positions.
        causal_mask = torch.tril(
            torch.ones(
                block_size,
                block_size,
                dtype=torch.bool
            )
        )

        # register_buffer means:
        #
        # 1. tril belongs to this module.
        # 2. It moves automatically when model.to(device) is called.
        # 3. It is stored in the model state_dict.
        # 4. It is not a trainable parameter.
        # 5. The optimizer will not update it.
        #
        # It is not primarily about saving time, although it does
        # also avoid recreating the mask during every forward pass.
        self.register_buffer("tril", causal_mask)

        # During training, randomly remove some attention connections.
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape:
        #     (B, T, C)
        B, T, C = x.shape

        # ====================================================
        # STEP 4.2.1: CREATE K, Q AND V
        # ====================================================

        # k shape:
        #     (B, T, H)
        k = self.key(x)

        # q shape:
        #     (B, T, H)
        q = self.query(x)

        # v shape:
        #     (B, T, H)
        #
        # Your original code used self.value() without x.
        # nn.Linear requires an input tensor.
        v = self.value(x)

        # Although q and k receive the same x, they will normally
        # be different because self.query and self.key contain
        # separate trainable weight matrices.

        # ====================================================
        # STEPS 4.2.2 AND 4.2.3:
        # QUERY-KEY DOT PRODUCTS AND SCALING
        # ====================================================
        #
        # q:
        #     (B, T, H)
        #
        # k.transpose(-2, -1):
        #     (B, H, T)
        #
        # Matrix multiplication:
        #
        #     (B, T, H) @ (B, H, T)
        #             =
        #         (B, T, T)
        #
        # Each row represents one query position.
        # Each column represents one key position.

        attention_scores = q @ k.transpose(-2, -1)

        # Divide by sqrt(H).
        #
        # H is the number of features in one key/query vector.
        # This prevents dot products from becoming excessively large.
        attention_scores = attention_scores * (
            self.head_size ** -0.5
        )

        # ====================================================
        # STEP 4.2.4: CAUSAL MASK
        # ====================================================
        #
        # Future positions become negative infinity.
        #
        # After softmax:
        #
        #     softmax(-infinity) = 0
        #
        # Therefore, future tokens receive zero attention.
        attention_scores = attention_scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # ====================================================
        # STEP 4.2.5: SOFTMAX
        # ====================================================
        #
        # Converts raw scores into attention weights.
        #
        # Shape remains:
        #     (B, T, T)
        #
        # Before dropout, each row sums to 1.
        attention_weights = F.softmax(
            attention_scores,
            dim=-1
        )

        # ====================================================
        # STEP 4.2.6: ATTENTION DROPOUT
        # ====================================================
        attention_weights = self.dropout(attention_weights)

        # ====================================================
        # STEP 4.2.7: COLLECT VALUE INFORMATION
        # ====================================================
        #
        # attention_weights:
        #     (B, T, T)
        #
        # v:
        #     (B, T, H)
        #
        # Multiplication:
        #
        #     (B, T, T) @ (B, T, H)
        #             =
        #         (B, T, H)
        #
        # Each output token receives a weighted mixture of value
        # vectors from the current and previous token positions.
        out = attention_weights @ v

        return out


# ============================================================
# MULTI-HEAD SELF-ATTENTION
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    Runs several independent attention heads in parallel.

    Input:
        (B, T, C)

    Each head:
        (B, T, H)

    Concatenated output:
        (B, T, H * number_of_heads)

    Because H = C / number_of_heads:

        H * number_of_heads = C

    Final output:
        (B, T, C)
    """

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()

        assert n_embd % n_head == 0

        head_size = n_embd // n_head

        # ModuleList registers all heads as model submodules.
        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(n_head)
        ])

        # After concatenating all heads, mix their information.
        #
        # Input:
        #     (B, T, H * n_head)
        #
        # Output:
        #     (B, T, C)
        self.proj = nn.Linear(
            head_size * n_head,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run every head using the same input x.
        #
        # Each h(x):
        #     (B, T, H)
        #
        # Concatenating along the final feature dimension:
        #     (B, T, H * n_head)
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        # STEP 4.2.8:
        # Project the concatenated heads back into C dimensions.
        out = self.proj(out)

        out = self.dropout(out)

        return out


# ============================================================
# FEED-FORWARD NETWORK
# ============================================================

class FeedForward(nn.Module):
    """
    Processes every token position independently.

    Attention communicates between token positions.
    The feed-forward network transforms the information stored
    inside each individual token representation.
    """

    def __init__(self, n_embd: int):
        super().__init__()

        self.net = nn.Sequential(
            # Expand:
            #     C -> 4C
            nn.Linear(n_embd, 4 * n_embd),

            # ReLU introduces non-linearity.
            #
            # The correct spelling is ReLU, not ReLu.
            nn.ReLU(),

            # Contract:
            #     4C -> C
            nn.Linear(4 * n_embd, n_embd),

            # Regularisation during training.
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================
# ONE GPT TRANSFORMER BLOCK
# ============================================================

class Block(nn.Module):
    """
    One causal Transformer block.

    This is decoder-like, but it is not a complete original
    Transformer decoder because it has no cross-attention layer.
    """

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()

        self.sa = MultiHeadAttention(
            n_embd=n_embd,
            n_head=n_head
        )

        self.ffwd = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ====================================================
        # STEPS 4.1, 4.2 AND 4.3
        # ====================================================
        #
        # Pre-normalisation structure:
        #
        #     x = x + attention(layer_norm(x))
        #
        # x on the right-hand side is the residual connection.
        x = x + self.sa(self.ln1(x))

        # ====================================================
        # STEPS 4.4, 4.5 AND 4.6
        # ====================================================
        #
        #     x = x + feed_forward(layer_norm(x))
        x = x + self.ffwd(self.ln2(x))

        return x


# ============================================================
# COMPLETE GPT LANGUAGE MODEL
# ============================================================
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

    def __init__(self, vocab_size: int):
        super().__init__()

        # ====================================================
        # STEP 2.0: TOKEN EMBEDDING TABLE
        # ====================================================
        #
        # Table shape:
        #     (vocab_size, n_embd)
        #
        # Each vocabulary token has one row containing C features.
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        # ====================================================
        # STEP 3.0: POSITION EMBEDDING TABLE
        # ====================================================
        #
        # Table shape:
        #     (block_size, n_embd)
        #
        # Every possible sequence position has one learned vector.
        #
        # Your original nn.Embedding(n_embd) was invalid because
        # nn.Embedding requires:
        #
        #     nn.Embedding(number_of_embeddings, embedding_dimension)
        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

        # ====================================================
        # STEP 4.0: STACK n_layer TRANSFORMER BLOCKS
        # ====================================================
        #
        # The list:
        #
        #     [Block(...), Block(...), Block(...), Block(...)]
        #
        # is unpacked using *.
        #
        # Therefore:
        #
        #     nn.Sequential(*blocks)
        #
        # behaves like:
        #
        #     nn.Sequential(block1, block2, block3, block4)
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head)
            for _ in range(n_layer)
        ])

        # STEP 5.0:
        # Final normalisation after all Transformer blocks.
        self.ln_f = nn.LayerNorm(n_embd)

        # STEP 6.0:
        #
        # Convert each C-dimensional token representation into
        # one score for every possible vocabulary token.
        #
        # Input:
        #     (B, T, C)
        #
        # Output:
        #     (B, T, vocab_size)
        self.lm_head = nn.Linear(
            n_embd,
            vocab_size
        )

        # Recursively initialise Linear and Embedding modules.
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """
        Initialise trainable parameters with reasonably small values.

        This helps keep activations and gradients at sensible scales
        at the start of training.
        """

        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(
        self,
        index: torch.Tensor,
        targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:

        # index shape:
        #     (B, T)
        B, T = index.shape

        if T > block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size "
                f"{block_size}."
            )

        # ====================================================
        # STEP 2.0: TOKEN EMBEDDINGS
        # ====================================================
        #
        # index:
        #     (B, T)
        #
        # Embedding lookup result:
        #     (B, T, C)
        tok_emb = self.token_embedding_table(index)

        # ====================================================
        # STEP 3.0: POSITION EMBEDDINGS
        # ====================================================
        #
        # torch.arange(T):
        #     [0, 1, 2, ..., T-1]
        #
        # Shape:
        #     (T,)
        position_ids = torch.arange(
            T,
            device=index.device
        )

        # Position embedding result:
        #     (T, C)
        pos_emb = self.position_embedding_table(position_ids)

        # tok_emb:
        #     (B, T, C)
        #
        # pos_emb:
        #     (T, C)
        #
        # PyTorch broadcasts pos_emb across all B batches.
        #
        # Result:
        #     (B, T, C)
        x = tok_emb + pos_emb

        # STEP 4.0:
        #
        # Every Transformer block preserves the shape:
        #
        #     (B, T, C) -> (B, T, C)
        x = self.blocks(x)

        # STEP 5.0:
        x = self.ln_f(x)

        # STEP 6.0:
        #
        # logits shape:
        #     (B, T, vocab_size)
        logits = self.lm_head(x)

        if targets is None:
            loss = None

        else:
            # STEP 7.0:
            #
            # Cross-entropy expects:
            #
            # predictions:
            #     (number_of_examples, number_of_classes)
            #
            # targets:
            #     (number_of_examples,)
            #
            # Here, every position in every sequence is considered
            # one prediction example.
            B, T, V = logits.shape

            logits_for_loss = logits.reshape(B * T, V)
            targets_for_loss = targets.reshape(B * T)

            loss = F.cross_entropy(
                logits_for_loss,
                targets_for_loss
            )

        # Return the original unflattened logits.
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        index: torch.Tensor,
        max_new_tokens: int
    ) -> torch.Tensor:
        """
        Generate tokens autoregressively.

        One new character is generated during every loop.
        """

        for _ in range(max_new_tokens):

            # GPT can only examine at most block_size tokens.
            #
            # Keep only the most recent context.
            index_condition = index[:, -block_size:]

            # STEP 8.0:
            #
            # logits:
            #     (B, current_T, vocab_size)
            logits, _ = self(index_condition)

            # Only the final position predicts the next token.
            #
            # Shape:
            #     (B, vocab_size)
            logits = logits[:, -1, :]

            # Convert logits to probabilities.
            probs = F.softmax(logits, dim=-1)

            # Sample one token ID from each batch.
            #
            # Shape:
            #     (B, 1)
            index_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # Append the generated token.
            #
            # Sequence shape changes:
            #
            #     (B, T) -> (B, T + 1)
            index = torch.cat(
                (index, index_next),
                dim=1
            )

        return index


# ============================================================
# CREATE THE GPT MODEL
# ============================================================

# Your original code created BigramLanModel.
# The Transformer model is GPTV1Model.
model = GPTV1Model(vocab_size)

model = model.to(device)

number_of_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print(f"Model parameters: {number_of_parameters:,}")


# ============================================================
# TRAINING
# ============================================================

print("---------- Optimizer start ----------")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

for iteration in range(max_iters):

    if iteration % eval_interval == 0:
        losses = estimate_loss()

        print(
            f"Step {iteration}: "
            f"train loss {losses['train']:.4f}, "
            f"validation loss {losses['val']:.4f}"
        )

    # Get one random training batch.
    xb, yb = get_batch("train")

    # Forward pass.
    logits, loss = model(xb, yb)

    # Remove gradients from the previous iteration.
    optimizer.zero_grad(set_to_none=True)

    # Calculate gradients using backpropagation.
    loss.backward()

    # Update all trainable parameters.
    optimizer.step()


print(f"Final batch loss: {loss.item():.4f}")
print("---------- Optimizer end ----------")


# ============================================================
# GENERATION
# ============================================================

# Turn off dropout.
model.eval()

# Start generation using token ID 0.
#
# Shape:
#     (1, 1)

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

context = torch.zeros(
    (1, 1),
    dtype=torch.long,
    device=device
)

generated_token_ids = model.generate(
    context,
    max_new_tokens=500
)

generated_text = decode(
    generated_token_ids[0].tolist()
)

print(generated_text)

