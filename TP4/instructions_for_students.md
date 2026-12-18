# CSC 8614 – Language Models

## Lab 4: Retrieval-Augmented Generation (RAG)

In this lab, you will implement a local **Retrieval-Augmented Generation (RAG)** pipeline, combining a language model (LLM) and a knowledge base built from documents. The goal is to produce an assistant that can answer questions based on explicit sources, in order to improve the reliability and traceability of the answers. The corpus mixes two types of realistic documents: emails (communications and instructions) and administrative PDFs (regulations/procedures).

You will use **Ollama** to run a model locally (on your machine) or via the cluster provided (GPU access). Vector storage will be handled by **Chroma**, and the whole index will be persistent to avoid recomputing the embeddings at each run. 

The lab is (moderately) guided: much of the code is provided, but you will have to complete the sections marked with `_______`. 

We provide you with: 
- the instructions (this .md file),
- five .py scripts; four to complete (`build_index.py`, `test_retrieval.py`, `rag_answer.py`, `eval_recall.py`) and one ready to use (`download_emails_imap.py`); they are in the `TP4` folder.

You will have to **hand in a short report in Markdown format**, in the usual git repo. 
When providing additional files (screenshots), make sure to use names that indicate the questions that they refer to.


**Objectives:**
- Build a vector index (Chroma) from a multi-source corpus (emails + PDFs).
- Set up a complete RAG pipeline: top-k retrieval → context construction → generation with Ollama.
- Force grounded answers: mandatory citations and an abstention policy if the context is insufficient.
- Design a mini evaluation test set (questions) and produce a simple performance analysis (retrieval + answer quality).
- Write the report, aiming at a short and usable report (screenshots, commands, result excerpts, reflections, ...).

## Exercise 1: Starting Ollama (local or cluster)

### Question 1.a.
**Choose your execution mode.**

You have two options to run the LLM via Ollama:
- **Option A — On your machine** (easy, but slower depending on the model)
- **Option B — On the cluster** (useful if you need a GPU or if your machine is too slow)

In all cases, your goal is to get an Ollama endpoint reachable at `http://127.0.0.1:PORT`.

> **Note:** Since the documents are in French, choose a model that behaves correctly in French. In Ollama, "instruct" models such as Mistral/Llama/Qwen generally work well. You will set the model name in the `MODEL_NAME` variable below.

### Question 1.b.
**Option A — Install Ollama on your machine (Linux / macOS / Windows).**

If Ollama is already installed, you can skip to the next question.

- Simple method (recommended for this TP): native installation from the Ollama website https://docs.ollama.com/quickstart, then start the service.
- Alternative method: installation via Docker (if you prefer to containerise). See the blog post https://ollama.com/blog/ollama-is-now-available-as-an-official-docker-image

> If you use Docker: you will need to expose the Ollama port. By default, Ollama listens on 11434 (local).

```bash

# Launch ollama
ollama serve

# Check whether Ollama responds (default port)
curl http://127.0.0.1:11434

# (Docker option) Minimal example if you want to run Ollama via Docker
docker run -d --name ollama \
  -p 11434:11434 \
  -v ollama:/root/.ollama \
  ollama/ollama

# Check again
curl http://127.0.0.1:11434
```

### Question 1.c.
**Option B — Use the cluster: SSH configuration.**

Edit your `~/.ssh/config` file so that you can connect to the GPU nodes via ProxyJump.

Copy/paste the block provided in the instructions (node1-tsp … node4-tsp).

```
Host node1-tsp
    User YOUR_USERNAME
    HostName arcadia-slurm-node-1
    IdentitiesOnly yes
    IdentityFile YOUR_SSH_KEY
    ServerAliveInterval 60
    ServerAliveCountMax 2
    ProxyJump tsp-client

Host node2-tsp
    User YOUR_USERNAME
    HostName arcadia-slurm-node-2
    IdentitiesOnly yes
    IdentityFile YOUR_SSH_KEY
    ServerAliveInterval 60
    ServerAliveCountMax 2
    ProxyJump tsp-client

Host node3-tsp
    User YOUR_USERNAME
    HostName arcadia-slurm-node-3
    IdentitiesOnly yes
    IdentityFile YOUR_SSH_KEY
    ServerAliveInterval 60
    ServerAliveCountMax 2
    ProxyJump tsp-client

Host node4-tsp
    User YOUR_USERNAME
    HostName arcadia-slurm-node-4
    IdentitiesOnly yes
    IdentityFile YOUR_SSH_KEY
    ServerAliveInterval 60
    ServerAliveCountMax 2
    ProxyJump tsp-client
```

### Question 1.d.
**Option B — Reserve a GPU node with Slurm.**

From the cluster, make an interactive reservation (example below). Once reserved, identify the node name (via `hostname`).

```bash
# Example reservation
srun --time=3:00:00 --gres=gpu:1 --cpus-per-task=2 --mem=8G --pty bash

# Check which node you are on
hostname
```

### Question 1.e.
**Option B — Start Ollama on the reserved node.**

> **Warning: each student must use a different port.**

Choose a port (e.g. 11435) and replace the port in the command below. If you get an error message, pick another port (and write it down).

```bash
# Choose a unique port for yourself (e.g. 11435)
export OLLAMA_PORT=_______

# Start the Ollama server on the node (in the background)
OLLAMA_HOST=127.0.0.1:${OLLAMA_PORT} ollama serve &

# Check on the node side
curl http://127.0.0.1:${OLLAMA_PORT}
```

### Question 1.f.
**Option B — Create an SSH tunnel from your machine to the node.**

On your machine, create an SSH tunnel to the Ollama port of your node (example with node1-tsp for node 1). Then test access to `http://127.0.0.1:PORT`.

```bash
# On your machine (if needed, replace node1-tsp in the example below)
export OLLAMA_PORT=_______

ssh -N -L ${OLLAMA_PORT}:127.0.0.1:${OLLAMA_PORT} node1-tsp

# In another terminal on your machine
curl http://127.0.0.1:${OLLAMA_PORT}
```

### Question 1.g.
**Download a model (local or cluster) and test it.**

Choose a model ([here](https://ollama.com/search)) suited to English and French. Do **not** take a model that is too large (8b max). 
The smaller the model, the faster it runs (but the less accurate it is).

Fill in `MODEL_NAME`, then run the `ollama pull` command and a first test.

Examples of models that often work well in French (adapt to your resources):
- `mistral`
- `llama3.2`
- `qwen2.5:7b`
- `qwen3:8b`

> If your machine is limited, prefer a smaller model.

```bash
# Set your model
export MODEL_NAME="_______"

# Download the model
# If running locally, remove OLLAMA_HOST=...
OLLAMA_HOST=127.0.0.1:${OLLAMA_PORT} ollama pull ${MODEL_NAME}

# Quick test (answer in French expected)
OLLAMA_HOST=127.0.0.1:${OLLAMA_PORT} ollama run ${MODEL_NAME} "Réponds en français : donne 3 avantages du RAG."
```

### Question 1.h.
**To include in the report (screenshots).**

Take a screenshot showing:
- the result of `curl http://127.0.0.1:PORT`
- the result of `ollama run MODEL_NAME ...`
- the chosen port (and, if using the cluster: the SSH tunnel command)

### Question 1.i
Choose an embedding model from ([here](https://ollama.com/search?c=embedding)) suited to English and French. Do **not** take a model that is too large. 

Examples of models:
- `qwen3-embedding:4b`;
- `qwen3-embedding:0.6b`;
- `bge-m3`.

Fill in `EMBEDDING_MODEL`, then run the `ollama pull` command.
You will need to use the same `EMBEDDING_MODEL` in the four scripts.

```bash
export EMBEDDING_MODEL="_______"

# If running locally, remove OLLAMA_HOST=...
OLLAMA_HOST=127.0.0.1:${OLLAMA_PORT} ollama pull ${EMBEDDING_MODEL}

# List the ollama models
# If running locally, remove OLLAMA_HOST=...
OLLAMA_HOST=127.0.0.1:${OLLAMA_PORT} ollama list
```

### Question 1.j.
**To include in the report (screenshots).**

Take a screenshot showing:
- the result of `ollama list`


## Exercise 2: Build the dataset (administrative PDFs + IMAP emails) and install the dependencies

### Question 2.a.
**Create the data structure in `TP4/`.**

At the root of the repository, all your work must be in the `TP4/` folder.

Create the following tree:
- `TP4/data/admin_pdfs/` (your administrative PDFs)
- `TP4/data/emails/` (emails exported as text files)
- `TP4/data/cache/` (SQLite cache / logs)

```bash
# From the root of the Git repository
mkdir -p TP4/data/admin_pdfs
mkdir -p TP4/data/emails
mkdir -p TP4/data/cache
```

### Question 2.b.
**Download a few administrative PDFs (2 to 5 files).**

For the PDFs, use the files found on ecampus containing various regulations ([here](https://ecampus.imtbs-tsp.eu/uPortal/f/Pers-TSP-Administration/p/TSP-Reglements-chartes.u78l1n15/max/render.uP?pCp)). Put them in `TP4/data/admin_pdfs/`. For example, the FISE regulations and the internal regulations.

The goal is to have a small, realistic corpus, without useless files.

> **Note:** We will avoid deliverables that are too large: you will **not** have to hand in the PDFs in your repository. However, in the report, include screenshots showing the files present in `TP4/data/admin_pdfs/`.

### Question 2.c.
**Install the Python libraries needed for the lab.**

Explicitly install all the useful dependencies (LangChain + Chroma + PDF).

You can install them in a venv or a conda environment.

```bash
# venv option (recommended)
python -m venv .venv
source .venv/bin/activate

# Lab 4 dependencies (explicit)
pip install -U \
  langchain \
  langchain-community \
  langchain-ollama \
  chromadb \
  langchain-chroma \
  pypdf \
  tqdm
```

> **Note: why these packages?**
> - `langchain`, `langchain-community`: loaders, splitters, chains
> - `langchain-ollama`: Ollama integration on the LangChain side (Chat + Embeddings)
> - `chromadb` + `langchain-chroma`: local vector database + LangChain wrapper
> - `pypdf`: PDF text extraction
> - `tqdm`: progress bar (convenience)

### Question 2.d.
**Retrieve your emails via IMAP (z.imt.fr) and save them in `TP4/data/emails/`.**

You will use a small Python program provided in the file `download_emails_imap.py`. It:
- connects via IMAP SSL to `host = "z.imt.fr"`, `port = 993`
- asks for your email address, then your password (hidden input)
- downloads all the emails after a given date (default: ~30 days)
- saves each email in a `.md` file that is easy to index afterwards
- uses an SQLite cache to avoid downloading the same emails again

> If you have many emails, keep a short period (30 days) so that the lab stays fast and manageable.


Run the script. Check that `.md` files are created in `TP4/data/emails/`.


```bash
# From the root of the repository
python TP4/download_emails_imap.py
```

```bash
# Check the list of files
ls -la TP4/data/emails | head
```

### Question 2.e.
**To include in the report (screenshots).**

Take a screenshot showing:
- the command used to run the script
- the number of files created in `TP4/data/emails/`
- the content of an email (start of the file) with `head`

## Exercise 3: Indexing: load PDFs + emails, chunk, create the (persistent) Chroma index

### Question 3.a.
**Create the indexing script.**

The script `TP4/build_index.py`:
- loads the emails (`TP4/data/emails/`) and the PDFs (`TP4/data/admin_pdfs/`)
- adds minimal metadata (`doc_type`, `source`)
- splits into chunks (chunking)
- computes the embeddings and creates a persistent Chroma index

The index will be stored in `TP4/chroma_db/`.

> **Engineering goal:** the index must be reproducible and reusable. If the `TP4/chroma_db/` folder already exists, the script can either:
> - reuse it as is,
> - or delete/rebuild it (your choice, but document your choice in the report).

### Question 3.b.
**Fill in the configuration parameters (fill-in-the-blanks).**

In the file `build_index.py`, fill in the values marked `_______` (`EMBEDDING_MODEL`, `PORT`, `CHUNK_SIZE`, `CHUNK_OVERLAP`).

> **Note:** Depending on the number of emails and the model used, this script can take a very long time. Try to reduce the number of emails and the size of the model (with `qwen3-embedding:0.6b` for example).

### Question 3.c.
**Run the indexing.**

Once the script is in `TP4/build_index.py` and you have filled in the blanks, run the script.

```bash
python TP4/build_index.py
```

### Question 3.d.
**Smoke test: check that the index exists.**

Check that the `TP4/chroma_db/` folder contains files and is not empty.

```bash
ls -la TP4/chroma_db | head
```

### Question 3.e.
**To include in the report (screenshots).**

Take a screenshot showing:
- the console output of `python TP4/build_index.py` (number of docs + number of chunks)
- an `ls -la TP4/chroma_db` proving that the index is created

## Exercise 4: Retrieval: test the top-k search (without the LLM) and diagnose its quality

### Question 4.a.
**Create a retrieval test script (without generation).**

The script `TP4/test_retrieval.py`:
- loads the persistent Chroma index (`TP4/chroma_db/`)
- queries the retriever with a question
- displays the top-k chunks returned (source + excerpt)

The goal is to check that the right documents come up before calling the LLM.

### Question 4.b.
**Complete the script `test_retrieval.py`.**

The script that you have to complete is available in file `test_retrieval.py`.
Fill in the blanks `_______`: embedding model (the same as for the index) and value of k.


### Question 4.c.
**Run the script on 3 "reference" questions.**

Test at least the following 3 questions. We can ask both in French (most of the corpus is in French) and English:
- *Quels sont les sujets de PFE proposés ?*
- *Comment valider une UE ?*
- *What is the date of the exam of the Language Models course?*

Check that the sources returned look consistent (emails vs PDF).

```bash
python TP4/test_retrieval.py "Quels sont les sujets de PFE proposés ?"
python TP4/test_retrieval.py "Comment valider une UE ?"
python TP4/test_retrieval.py "What is the date of the exam of the Language Models course?"
```

### Question 4.d.
**Quickly diagnose whether the retrieval is "good".**

For each question, look at:
- Do the first 1–3 chunks already contain the answer?
- Are the chunks redundant (same source repeated)?
- Does the document type seem logical (emails vs PDF)?

If not, you will need to adjust `CHUNK_SIZE`, `CHUNK_OVERLAP` or `TOP_K` in your scripts.

If the results are too noisy:
- decrease `TOP_K`
- decrease `CHUNK_SIZE` if the chunks are too long (e.g. 800 → 500)

If the right information never shows up:
- increase `TOP_K`
- slightly increase the overlap

### Question 4.e.
**To include in the report (screenshots).**

Take a screenshot showing:
- the command run (at least one question)
- the first 3 results (sources + excerpts)
- your value of `TOP_K`

## Exercise 5: Complete RAG: generation with Ollama + mandatory citations

### Question 5.a.
**Goal: move from retrieval to a generated, sourced answer.**

The script `TP4/rag_answer.py`:
- retrieves the relevant top-k chunks
- builds a numbered context (with `doc_id`)
- calls an LLM via Ollama
- returns an answer with citations

You must forbid invention: if the information is not in the context, the output must state that it is insufficient.

### Question 5.b.
**Complete the script `rag_answer.py`.**

Fill in the blanks `_______` (LLM model, embedding model, k, and possibly the prompt) in the file `rag_answer.py`.


### Question 5.c.
**Run the RAG pipeline on the 3 reference questions.**

Check that:
- the answer is in French or English
- the citations `[doc_i]` appear
- if the evidence is missing, the model answers `Insufficient information.`

```bash
python TP4/rag_answer.py "Quels sont les sujets de PFE proposés ?"
python TP4/rag_answer.py "Comment valider une UE ?"
python TP4/rag_answer.py "What is the date of the exam of the Language Models course?"
```

### Question 5.d.
**"Robustness" test: ask an out-of-corpus question.**

Ask a question that cannot be answered by your emails/PDFs. Check that the system does not hallucinate and does trigger abstention.


```bash
python TP4/rag_answer.py "Quelle est la météo à Paris demain ?"
```

If the model still hallucinates:
- make the prompt stricter (mandatory abstention)
- decrease `TOP_K` if the context is too noisy
- reduce `CHUNK_SIZE` for more targeted evidence

### Question 5.e.
**To include in the report (screenshots).**

Take a screenshot showing:
- a complete run of `TP4/rag_answer.py`
- the generated answer with citations
- the list of retrieved sources displayed at the end

## Exercise 6: Evaluation: create a mini dataset of questions + measure Recall@k + error analysis

### Question 6.a.
**Goal: evaluate your system, even in a simple way.**

You will:
- create a mini dataset of realistic questions (10 to 15)
- measure a retrieval-only metric (Recall@k on the document type)
- qualitatively evaluate a few generated answers
- analyse 2 failure cases and propose an improvement


### Question 6.b.
**Create a dataset file.**

Create the file `TP4/eval/questions.json` with 10 to 15 questions.

For each question, give the expected source type:
- `email` if the answer is rather in the emails
- `admin_pdf` if the answer is rather in the PDF regulations

Your dataset can contain a mix of:
- questions about PFEs, deadlines, instructions (often emails)
- questions about official rules (often PDFs)
- ambiguous or difficult questions (interesting for the error analysis)

```bash
mkdir -p TP4/eval
```

File `TP4/eval/questions.json`:

```json
[
  {
    "id": "q1",
    "question": "Quels sont les sujets de PFE proposés ?",
    "expected_doc_type": "email"
  },
  {
    "id": "q2",
    "question": "Comment valider une UE ?",
    "expected_doc_type": "admin_pdf"
  }
]
```

### Question 6.c.
**Create a retrieval-only evaluation script.**

Write `TP4/eval_recall.py`, which:
- reads `TP4/eval/questions.json`
- runs a top-k retrieval for each question
- checks whether at least one chunk in the top-k has the expected `doc_type`
- computes an overall score (Recall@k proxy)

### Question 6.d.
**Complete the script `eval_recall.py`.**

Fill in the blanks `_______` -- embedding model (the same one), value of k -- in the file `eval_recall.py`.

### Question 6.e.
**Run the evaluation and interpret the score.**

Run the script and look at the errors. A perfect score is not necessary: what matters is being able to explain why it fails.

```bash
python TP4/eval_recall.py
```

### Question 6.f.
**Qualitative evaluation: score 3 generated answers.**

Choose 3 questions from your dataset and generate an answer via `TP4/rag_answer.py`. For each, give a score:
- **2**: correct + sourced + actionable
- **1**: partially correct / incomplete / weak citations
- **0**: wrong, hallucinated, or off-topic

### Question 6.g.
**Error analysis: document 2 concrete failures.**

Choose 2 cases where the result is bad (retrieval or generation) and analyse:
- probable cause: retrieval miss / chunks too long / noise / prompt too weak
- proposed fix: change `TOP_K`, chunking, prompt, filter, etc.

You must propose at least one improvement action.

### Question 6.h.
**To include in the report (screenshots).**

Take a screenshot showing:
- your `questions.json` file (an excerpt)
- the output of `python TP4/eval_recall.py` with the final score
- at least one run of `TP4/rag_answer.py` on a question from your dataset

### Question 6.i.
**To include in the report (last item).**

Add a very short final paragraph (5–8 lines max):
- what worked well
- the main limitation you encountered
- one priority improvement if you had to deploy it
