# CSC 8614 — TP2: Fine-tuning a Language Model for Text Classification

**Name:** Boukadida Soumaya

## Question 1 — Working Environment and Reproducibility

The experiments were performed on Google Colab using a Tesla T4 GPU (15 GiB of GPU memory).

- **Operating system:** Linux
- **Python:** 3.13.16
- **Installation command:** `pip install -r requirements.txt`
- **Main libraries:**
  - PyTorch: 2.9.1
  - Tiktoken: 0.12.0
  - Pandas: 2.3.3
  - Matplotlib: 3.10.8
  - TensorFlow: 2.20.0
  - JupyterLab: 4.5.1
- **Random seed:** 123

## Preparing the Model

### Question 2 — Structure of `settings`

`settings` is a Python dictionary containing five GPT-2 configuration parameters:

| Key | Value | Description |
|---|---:|---|
| `n_vocab` | 50257 | Vocabulary size |
| `n_ctx` | 1024 | Maximum context length |
| `n_embd` | 768 | Embedding dimension |
| `n_head` | 12 | Number of attention heads |
| `n_layer` | 12 | Number of Transformer blocks |

### Question 3 — Structure of `params`

`params` is a nested Python dictionary containing the pretrained weights as NumPy arrays.

Its main keys and shapes are:

| Key | Shape / structure |
|---|---|
| `blocks` | List of 12 dictionaries |
| `b` | `(768,)` |
| `g` | `(768,)` |
| `wpe` | `(1024, 768)` |
| `wte` | `(50257, 768)` |

`wte` and `wpe` represent token and positional embeddings. `b` and `g` are the final normalization bias and scale.

Each Transformer block contains `attn`, `ln_1`, `ln_2` and `mlp`.

### Question 4 — Model Configuration Mapping

The `GPTModel` constructor (`__init__`) requires a configuration dictionary called `cfg`.

The required keys are:

- `vocab_size`: vocabulary size.
- `context_length`: maximum sequence length.
- `emb_dim`: embedding dimension.
- `n_heads`: number of attention heads.
- `n_layers`: number of Transformer blocks.
- `drop_rate`: dropout rate.
- `qkv_bias`: enables or disables bias in the Query, Key and Value layers.

The original `settings` dictionary is not in the correct format because it uses different key names and does not contain `drop_rate` or `qkv_bias`.

Therefore, I mapped the original keys to the required configuration:

```python
model_config = {
    "vocab_size": settings["n_vocab"],
    "context_length": settings["n_ctx"],
    "emb_dim": settings["n_embd"],
    "n_heads": settings["n_head"],
    "n_layers": settings["n_layer"],
    "drop_rate": 0.1,
    "qkv_bias": True,
}
```

The mapping makes `model_config` compatible with the `GPTModel` constructor. The model was then successfully initialized and the pretrained weights were loaded.

## Preparing the Data

### Question 5.1 — Dataset Shuffling

`df.sample(frac=1, random_state=123)` shuffles the dataset before splitting it into training and testing sets.

This avoids depending on the original data order. The fixed random state makes the operation reproducible.

### Question 5.2 — Class Distribution and Imbalance

The SMS Spam Collection contains 5,572 messages. After the 80/20 split, I used 2,000 training samples to reduce computation and kept all 1,115 test samples.

| Class | Training count | Training % | Test count | Test % |
|---|---:|---:|---:|---:|
| Ham (0) | 1726 | 86.30% | 965 | 86.55% |
| Spam (1) | 274 | 13.70% | 150 | 13.45% |
| Total | 2000 | 100% | 1115 | 100% |

The dataset is imbalanced, with approximately 6.30 ham messages for every spam message.

This can make the model favor the majority class (ham). To reduce this problem, I used weighted cross-entropy, which gives more importance to spam classification.

### Question 6 — DataLoaders

I created two DataLoaders with a batch size of 16.

- The training DataLoader uses `shuffle=True`.
- The test DataLoader uses `shuffle=False`.

Messages are tokenized, truncated or padded to 120 tokens using padding token ID 50256.

Observed output:

```text
Input batch shape: torch.Size([16, 120])
Target batch shape: torch.Size([16])
```

Each batch contains 16 messages, represented by 120 token IDs, and their corresponding labels.

### Question 7 — Number of Batches

The training dataset contains 2,000 samples and the batch size is 16.

Therefore:

- Batches per epoch: 125
- Last batch size: 16
- Total training steps over 3 epochs: 375

## Fine-tuning

### Question 8.1 — Number of Output Classes

There are two output classes:

- Ham (0)
- Spam (1)

Therefore, `num_classes = 2`.

### Question 8.2 — Original and Updated Output Heads

Observed output:

```text
Original output head:
Linear(in_features=768, out_features=50257, bias=False)

New output head:
Linear(in_features=768, out_features=2, bias=True)
```

The original output head predicts vocabulary tokens. The new output head predicts two classes instead of 50,257 tokens.

The last non-padding token position is used for classification.

### Question 8.3 — Freezing Internal Layers

We freeze the internal layers to preserve the pretrained GPT-2 weights and reduce computation.

Only the new classification head and the final LayerNorm (`norm2`) are trained. This allows the model to adapt to spam detection without updating all its parameters.

### Question 9 — Training Loop

**9.1 — Reset gradients**

`optimizer.zero_grad()` clears the gradients from the previous batch.

**9.2 — Calculate the loss**

`torch.nn.functional.cross_entropy()` calculates the weighted cross-entropy loss between the predictions and the true labels.

The class weights are:

```text
tensor([1.0000, 6.2993])
```

Spam receives a higher weight because it is the minority class.

**9.3 — Backward pass**

`loss.backward()` calculates the gradients for the trainable parameters.

**9.4 — Optimizer step**

`optimizer.step()` updates the trainable parameters using AdamW.

**9.5 — Calculate accuracy**

`calc_accuracy()` measures the overall accuracy and spam recall on both training and test datasets.

Spam recall measures the percentage of actual spam messages correctly detected by the model.

### Question 10 — Training Results and Loss Evolution

The model was trained using the following configuration:

| Parameter | Value |
|---|---|
| Model | GPT-2 (124M) |
| Device | Tesla T4 GPU |
| Training samples | 2000 |
| Batch size | 16 |
| Sequence length | 120 |
| Epochs | 3 |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 0.1 |
| Loss function | Weighted cross-entropy |

**Average training loss and accuracy:**

| Epoch | Average loss | Train accuracy | Train spam recall | Test accuracy | Test spam recall |
|---|---:|---:|---:|---:|---:|
| 1 | 3.9537 | 13.70% | 100.00% | 13.45% | 100.00% |
| 2 | 1.4742 | 59.00% | 83.94% | 60.18% | 88.67% |
| 3 | 0.6968 | 85.70% | 68.98% | 86.73% | 70.67% |

**Interpretation:**

The average training loss decreases from 3.9537 to 0.6968, showing that the model is learning.

Accuracy improves significantly over the three epochs. However, spam recall decreases after the first epoch, meaning that the model becomes less sensitive to spam messages.

The model achieves better overall classification, but it still misses some spam messages.

## Question 11 — Additional Experiments (Optional)

I performed two additional experiments to study the effect of training data size and learning rate.

- **Experiment 1:** Used the full training dataset (4,457 samples) with a learning rate of 5e-5.
- **Experiment 2:** Used the same full dataset with a higher learning rate of 5e-4.

Both experiments used three epochs and a batch size of 16.

**Results:**

| Experiment | Training samples | Learning rate | Final loss | Test accuracy | Spam recall |
|---|---:|---:|---:|---:|---:|
| Baseline (Q10) | 2000 | 5e-5 | 0.6968 | 86.73% | 70.67% |
| Full dataset | 4457 | 5e-5 | 0.3098 | 96.59% | 95.33% |
| Higher learning rate | 4457 | 5e-4 | 0.0885 | 98.83% | 97.33% |

**Interpretation:**

Using the full training dataset significantly improves performance. Test accuracy increases from 86.73% to 96.59%.

Increasing the learning rate to 5e-4 improves the results further, reaching 98.83% test accuracy and 97.33% spam recall.

The best result comes from using the full dataset with a higher learning rate.

This shows that both training data size and learning rate have an important effect on model performance.

## Question 12 — Testing on My Own Text (Optional)

I tested the models using six new messages: three spam messages and three normal messages.

Examples included:

- "URGENT! You have won a FREE prize."
- "Hi, are we still meeting for lunch tomorrow?"
- "Exclusive offer! Get 90% off your next purchase."

**Results:**

| Model | Correct predictions |
|---|---:|
| Baseline (2,000 samples) | 3/6 |
| Full dataset | 5/6 |
| Higher learning rate | 6/6 |

The baseline model classified every message as NOT SPAM.

The full dataset model correctly identified five messages but missed one spam message.

The higher learning rate model correctly classified all six messages.

**Conclusion:**

The additional experiments show that using more training data and a higher learning rate improves spam detection. The final model achieved the best results on both the test dataset and my own example messages.