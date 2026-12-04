# CSC 8614 — TP1: Language Models

**Boukadida Soumaya**

## Exercise 1 — Environment and Reproducibility

### 1.b. Working Environment

I used my existing local Conda environment `deeplearning`.

Environment activation and installation commands:

```bash
conda activate deeplearning
python -m pip install torch transformers plotly
python -m pip install "numpy>=1.23.5,<2.5.0"
python -m pip install "traitlets<6" jupyter-client jupyter-core
```

Software versions:

| Component | Version |
|---|---|
| Operating system | Windows 11 |
| Python | 3.12.14 |
| PyTorch | 2.15.0+cpu |
| Transformers | 5.25.1 |
| Plotly | 7.2.0 |
| Scikit-learn | 1.6.1 |
| NumPy | 2.4.6 |
| SciPy | 1.15.2 |
| CUDA | Not available |

The experiments will be performed on the CPU. The main random seed selected for the text generation experiments is 42.

I verified dependency compatibility, the correct functioning of PCA, and the successful import of the GPT-2 classes.

## Exercise 2 — Exploring the GPT-2 Tokenizer

### 2.a. Sentence Tokenization

![GPT-2 tokenization results](img/tokenizer_2a.png)

Input sentence:

> Artificial intelligence is metamorphosing the world!

Tokenization output:

```python
['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

The sentence is split into 10 tokens.

The special symbol `Ġ` indicates that a token is preceded by
a space in the original text. For example, `Ġintelligence`
represents " intelligence", including the leading space.

GPT-2 uses byte-level Byte Pair Encoding (BPE), which preserves information about whitespace.
Consequently, the same word may have different token representations depending on whether it is preceded by a space.
This mechanism allows the tokenizer to accurately reconstruct the original text during decoding.

### 2.b. Token IDs
![alt text](img/tokenizer_2b.png)
The token IDs obtained using the GPT-2 tokenizer are:

```python
[8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

| Token | Token ID | Remark |
|---|---:|---|
| `Art` | 8001 | Beginning of "Artificial" |
| `ificial` | 9542 | Continuation of "Artificial" |
| `Ġintelligence` | 4430 | Word with a leading space |
| `Ġis` | 318 | Word with a leading space |
| `Ġmet` | 1138 | Beginning of "metamorphosing" with a leading space |
| `amorph` | 37670 | Intermediate subword |
| `osing` | 2752 | Final subword |
| `Ġthe` | 262 | Word with a leading space |
| `Ġworld` | 995 | Word with a leading space |
| `!` | 0 | Punctuation |

A token is a textual unit produced by the tokenizer, such as a word,
a subword, or a punctuation mark. A token ID is the unique numerical
identifier associated with that token in the model's vocabulary.

### 2.c. Tokenization Analysis

- **Common words:** "intelligence", "is", "the", and "world" are represented by a single token each.
- **Long or rare words:** "metamorphosing" is split into three subwords (`Ġmet`, `amorph`, `osing`), while "Artificial" is split into two (`Art`, `ificial`).
- **Punctuation:** The exclamation mark `!` is treated as a separate token.
- **Whitespace:** The `Ġ` prefix represents a leading space.

BPE iteratively merges frequent pairs of symbols during training. This allows frequent words or fragments to form individual tokens, while less frequent words are represented by reusable subwords, limiting the vocabulary size.

### 2.d. Rare Word Tokenization

![alt text](img/tokenizer_2d.png)


Tokenization output:

```python
['G', 'PT', 'Ġmodels', 'Ġuse', 'ĠB', 'PE', 'Ġtoken', 'ization', 'Ġto', 'Ġprocess', 'Ġunusual', 'Ġwords', 'Ġlike', 'Ġant', 'idis', 'establishment', 'arian', 'ism', '.']
```

The word `antidisestablishmentarianism` is split into **5 sub-tokens**:

```python
['Ġant', 'idis', 'establishment', 'arian', 'ism']
```

BPE splits this rare and long word into reusable subword fragments.
Instead of requiring a vocabulary entry for the entire word,
it combines existing tokens such as `establishment` and `ism`.
This allows GPT-2 to represent rare or unseen words while
maintaining a limited vocabulary size.

## Exercise 3 — Positional Embeddings in GPT-2

### 3.a. Extraction of Positional Embeddings

Execution output:

```text
Shape position embeddings: torch.Size([1024, 768])
n_embd: 768
n_positions: 1024
```

The positional embedding matrix has two dimensions:

- **1024:** Number of supported token positions.
- **768:** Dimension of the learned embedding vector for each position.

In GPT-2, `n_positions = 1024` defines the maximum context length in tokens. As a causal language model, GPT-2 predicts the next token based on preceding tokens within this context window.

### 3.b. PCA Visualization of the First 50 Positions

![PCA visualization of the first 50 positional embeddings](img/positions_50.png)

**Observations:**

Position 0 is clearly isolated from the other positions, while positions 1 to 49 follow a continuous, curved trajectory. Consecutive positions are generally close to each other, with distances tending to decrease along the trajectory. The color gradient highlights the sequential organization of the positions. This structure suggests that GPT-2 has learned an organized and continuous representation of token positions.

**Role of PCA:**

PCA reduces the original 768-dimensional embeddings to two dimensions while preserving as much variance as possible. This makes their structure and relationships easier to visualize.

### 3.c. PCA Visualization of the First 200 Positions

![PCA visualization of the first 200 positional embeddings](img/positions_200.png)

**Comparison:**

While the first 50 positions form a curved trajectory, the first 200 positions form an almost circular structure. The larger number of positions reveals a clearer global organization, although individual points are more difficult to distinguish due to their density. Position 0 is also less isolated in the second projection. The PCA axes differ because PCA is fitted separately on each set of embeddings.

**Hypothesis:**

The continuous trajectory suggests that GPT-2 learns structured positional representations rather than independent, unrelated embeddings.
Nearby positions generally have similar representations in the projection.
The almost circular shape suggests a gradual and potentially periodic organization of positional information.
This structure may help the model capture sequential relationships between tokens.
However, the two-dimensional PCA projection alone cannot establish periodicity in the original 768-dimensional space.

## Exercise 4 — Probabilities and Text Generation with GPT-2

### 4.a. Conditional Token Probabilities

![Conditional Token Probabilities](img/ex4-a.png)

Execution output:

```text
1 'ificial'       1.920e-05
2 ' intelligence' 1.505e-01
3 ' is'           1.955e-01
4 ' fascinating'  6.504e-04
5 '.'             1.773e-01
```

GPT-2 is a causal language model: the logits at position `t-1` predict the next token at position `t`, using only the preceding tokens. Therefore, the probability of token `t` is extracted from the logits at position `t-1`. The first token is excluded because it has no preceding context in this experiment.

### 4.b. Log-probability and Perplexity

Execution output:

```text
total_logp: -23.45488440990448
avg_neg_logp: 4.690976881980896
perplexity: 108.95956847345798
```

Perplexity measures how uncertain a language model is when predicting the observed tokens.
A lower perplexity indicates that the model assigns higher probabilities to the correct tokens, while a higher value indicates greater uncertainty.
It is computed as the exponential of the average negative log-probability.
A perplexity of 108.96 corresponds to an effective uncertainty of approximately 109 equally probable choices per predicted token.
This relatively high value is partly explained by the low probabilities assigned to `ificial` and ` fascinating`.

### 4.c. English Sentence Comparison

| Sentence | Total log-probability | Perplexity |
|---|---:|---:|
| Artificial intelligence is fascinating. | -23.4549 | 108.96 |
| Artificial fascinating intelligence is. | -42.1646 | 4595.93 |

The grammatically incorrect sentence has a perplexity approximately
42 times higher than the correct sentence. GPT-2 learns statistical
and grammatical patterns from its training data. The correct sentence
follows familiar linguistic structures, making its tokens more
predictable. In contrast, the unusual word order leads to lower
conditional probabilities and higher perplexity. This shows that
GPT-2 captures grammatical regularities through language modeling.

### 4.d. French Sentence Comparison

| Sentence | Total log-probability | Perplexity |
|---|---:|---:|
| Artificial intelligence is fascinating. | -23.4549 | 108.96 |
| Artificial fascinating intelligence is. | -42.1646 | 4595.93 |
| L'intelligence artificielle est fascinante. | -59.4815 | 383.04 |

The French sentence has a higher perplexity than the correct English sentence but a lower perplexity than the grammatically incorrect English sentence. This can be explained by GPT-2 being trained predominantly on English text. French words and linguistic patterns are less frequent in its training data, making them less predictable. Differences in BPE tokenization may also influence the perplexity.

### 4.e. Top 10 Next-token Predictions


Execution output:

```text
' a'        1.205e-01
' the'      5.254e-02
' not'      4.324e-02
' an'       3.092e-02
' now'      2.062e-02
' one'      1.890e-02
' also'     1.880e-02
' already'  1.716e-02
' becoming' 1.606e-02
' just'     1.422e-02
```

The predictions are grammatically plausible continuations of the prefix. The most probable token is ` a`, with a probability of 12.05%. All ten tokens contain a leading space, and none contains punctuation. This is consistent with the expectation of a new word after "is".

## Exercise 5 — Exploration of GPT-2 Text Generation Methods

### 5.a. Model Initialization and Seed

The random seed is set to **42** to ensure reproducibility of stochastic text generation experiments under the same execution conditions.

Input prompt:

> The future of artificial intelligence is

### 5.b. Greedy Decoding

Parameters: `max_length=50`.

![Greedy decoding results](img/greedy_5b.png)

Generated text:

```text
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not
```


All three executions produced identical text. Greedy decoding is deterministic because it selects the token with the highest conditional probability at each step. Therefore, the same prompt and model produce the same output under identical execution conditions.

### 5.c. Sampling

Parameters: `max_length=50`, `temperature=0.7`, `top_k=50`, `top_p=0.95`.

**Seed 1:**

```text
The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting for the technology to be perfected so that we can take it to the next level.

The
```

**Seed 3:**

```text
The future of artificial intelligence is bright and bright. The future of the Internet of Things, and the future of the future of the Internet of Things industry.

The future of the Internet of Things, and the future of the Internet of Things industry
```

**Comparison with greedy decoding:**

Unlike greedy decoding, sampling produces different outputs depending on the random seed.
Seed 1 generates a relatively coherent continuation, while seed 3 contains significant repetitions.
Sampling therefore increases diversity but does not guarantee coherence.
Greedy decoding is more predictable but lacks variation.
Sampling provides greater flexibility by selecting tokens probabilistically rather than always choosing the most probable one.


**Role of the parameters:**

- **Temperature:** Controls the sharpness of the probability distribution. A lower temperature favors more probable tokens.
- **Top-k:** Restricts sampling to the 50 most probable tokens.
- **Top-p:** Restricts sampling to the smallest set of tokens whose cumulative probability reaches at least 0.95, before sampling from the remaining candidates.

### 5.d. Repetition Penalty

Both experiments use seed 1 and identical sampling parameters, except for the repetition penalty.

**Without repetition penalty:**

```text
The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting for the technology to be perfected so that we can take it to the next level.

The
```

**With repetition penalty = 2.0:**

```text
The future of artificial intelligence is up in the air, and it may not be as interesting or useful to us humans. But we're going down a path where our ability for thinking about things could become less important than ever before."
 (Photo:
```

The repetition penalty reduces repeated phrases, particularly "the future of artificial intelligence". However, a high penalty may negatively affect grammatical consistency and fluency, as illustrated by the awkward wording and unexpected ending in the second output.

### 5.e. Temperature Comparison

Both experiments use seed 1, `top_k=50` and `top_p=0.95`.

**Temperature = 0.1:**

```text
The future of artificial intelligence is uncertain. But the future of artificial intelligence is not.

The future of artificial intelligence is not.

The future of artificial intelligence is not.

The future of artificial intelligence is not.

The
```

**Temperature = 2.0:**

```text
The future of artificial intelligence is up in the air again in 2014 as Google unveils its new platform called MachineStory-AI called Watson from the Stanford Institute for Artificial Intelligence (SetBorg). For IBM and for everyone trying to get their heads in
```

A low temperature concentrates the probability distribution around the most likely tokens.
This reduces diversity and, in this experiment, produces repetitive sentences.
A high temperature makes less probable tokens more likely to be selected.
The resulting text is more diverse but contains questionable factual associations and reduced coherence.
These results illustrate the trade-off between coherence and diversity.
An intermediate temperature may provide a better balance between the two.

### 5.f. Beam Search

Parameters: `num_beams=5`, `max_length=50`, `early_stopping=True`.

Generated text:

```text
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
```

Unlike greedy decoding, beam search explores multiple candidate sequences to find a sequence with a high overall score. Compared with sampling, it is deterministic and less diverse. In this experiment, beam search produces a grammatically coherent but highly repetitive and generic continuation.

### 5.g. Beam Search Execution Time

All experiments were performed on CPU with `max_length=50` and `early_stopping=True`.

| Number of beams | Generation time (s) |
|---:|---:|
| 5 | 1.5480 |
| 10 | 1.7888 |
| 20 | 2.5934 |

Increasing the number of beams increases computation because more candidate sequences must be maintained, evaluated, and compared at each generation step. Increasing the number of beams from 5 to 20 results in approximately a 67.5% increase in execution time. However, all three configurations produce identical text in this experiment, meaning that the additional computation does not improve the observed output.
