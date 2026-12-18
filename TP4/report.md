# CSC 8614 – Lab 4: Retrieval-Augmented Generation (RAG)

**Student:** Boukadida Soumaya

## Exercice 1 :

### 1. LLM Setup and Test

![Available Ollama models](images/image1.png)

I used Ollama on the Arcadia cluster with the following models:

- **LLM:** `qwen3:8b`
- **Embedding model:** `qwen3-embedding:0.6b`

I configured Ollama to run on port `11435` and verified that the server was working correctly.

I then tested the LLM with a question about RAG (Retrieval-Augmented Generation).

![Qwen3 response](images/rag-1.png)
![Qwen3 response](images/rag-2.png)


The model successfully explained three advantages of RAG:

1. **Improved accuracy and relevance:** RAG uses external sources to provide more precise, relevant and up-to-date information.
2. **Reduced hallucinations:** Retrieving information from external sources helps reduce the risk of generating incorrect or invented answers.
3. **Adaptability to specific domains:** RAG can use domain-specific documents to generate specialized answers without retraining the entire model.

The test confirmed that Qwen3:8B was running correctly and could generate clear answers in French.

### 2. Administrative PDF Documents

I selected three administrative PDF documents from Télécom SudParis and placed them in the `data/admin_pdfs/` directory.

These documents are:

- `reglement_FISE_2026.pdf`
- `reglement_FISA_2026.pdf`
- `reglement_admission_FISE.pdf`

![Administrative PDF documents](images/doc.png)

These documents will be used as a source of information for the RAG system. They will be loaded and indexed alongside the emails in the next exercise.

### Exercise 2 – Data Preparation

#### Question 2.e – Email Retrieval via IMAP

I used the `download_emails_imap.py` script to retrieve emails using the IMAP protocol.

![Command used to retrieve emails](images/2-e.png)

The script successfully retrieved and saved **141 emails** in Markdown format in the `data/emails/` directory. It also used an SQLite cache to keep track of the downloaded emails.

![Email files and their content](images/head.png)

I checked the generated files and displayed the beginning of an email using the `head` command to verify that the content had been saved correctly.

### Exercise 3 – Indexing: Load PDFs and Emails, Create the Chroma Index

#### Question 3.e

![alt text](images/3-e.png)

I ran the `build_index.py` script to load the emails and administrative PDF documents, split them into chunks and generate their embeddings using the `qwen3-embedding:0.6b` model.


The script successfully loaded:
- **141 emails**
- **64 PDF pages**
- **205 raw documents** in total

After splitting the documents, I obtained **2,276 chunks**. The embedding process completed successfully.


Also, I checked that the persistent Chroma index was correctly created in the `TP4/chroma_db/` directory.

The directory contains the `chroma.sqlite3` database file and the collection data.


### Exercise 4 – Retrieval Without LLM

#### Question 4.d – Analysis and Adjustment of Retrieval Parameters

I analysed the first three retrieved chunks for each reference question.

- **PFE subjects:** The first three chunks did not contain the answer. Two came from the same FISE regulation, making the results partially redundant. The document types were not appropriate for this question. Even with `TOP_K = 10`, no relevant information was retrieved.
- **UE validation:** The first three chunks contained relevant information. The first two came from the FISE regulation and provided complementary details, while the third came from the FISA regulation. The document types were appropriate.
- **Language Models exam date:** The first chunk contained the answer in the email announcing the exam schedule. The three results came from different emails, with no repeated source. The document types were appropriate.

Based on these observations, I reduced `TOP_K` from 5 to **3** to limit unnecessary results. I kept `CHUNK_SIZE = 800` and `CHUNK_OVERLAP = 120` because there was no clear evidence that changing them would improve retrieval.

The main limitation is that the current document collection does not contain the information needed to answer the PFE question.

### Question 4.e – Retrieval Results

![Retrieval results with TOP_K = 3](images/4-e.png)

### Exercise 5

The following screenshot shows a complete RAG execution with the generated answer, citations and retrieved sources.

![RAG answer with citations and retrieved sources](images/5-e.png)

I also tested the system with an out-of-corpus question about the weather in Paris. The model correctly returned `Insufficient information.`

![Robustness test: weather question](images/5-weather.png)

### Exercise 6 – Evaluation

#### Question 6.e – Retrieval Evaluation

I evaluated the retrieval system using 12 questions. The expected document type was found in the top 3 results for all questions, giving a Recall@3 proxy score of **12/12 (1.00)**.

![Retrieval evaluation – Part 1](images/6-eval.png)

![Retrieval evaluation – Part 2](images/6-eval-2.png)

### Question 6.f – Qualitative Evaluation

I tested the RAG system with three questions.

**1. UE validation – Score: 2/2**

![UE validation](images/6-f-ue.png)

 The system correctly explained the validation conditions and provided relevant citations (2/2).
**2. CSC 8614 final exam – Score: 2/2**

![CSC 8614 exam](images/6-f-exam.png)

The system correctly returned the exam date and time with a relevant source citation (2/2).

**3. PFE subjects – Score: 1/2**

![PFE question](images/6-f-pfe.png)

The system returned "Insufficient information" because the corpus did not contain the requested information. The system avoided hallucinating an answer (1/2).

The total qualitative evaluation score was **5/6**.


### Question 6.g – Error Analysis

**1. Missing PFE information**

![PFE retrieval failure](images/6-f-pfe.png)

The system returned "Insufficient information" because the corpus does not contain emails or documents describing the proposed PFE subjects. The retrieved documents were unrelated to the question.

To improve this, I could add relevant PFE offer emails and rebuild the index.

**2. Incomplete ENV 5001 answer**

![ENV 5001 incomplete answer](images/6-g-env.png)

The system retrieved the correct email but omitted several important details, including the limits of the socio-environmental analysis and the expected updates and attachments in the Grist tracking table.

The probable cause is incomplete answer generation. To improve this, I could refine the prompt to encourage the model to include all the requested information from the retrieved documents.

### Question 6.h – Evaluation Questions

The following screenshots show the 12 evaluation questions used in my dataset.

![Evaluation questions – Part 1](images/6-questions.png)

![Evaluation questions – Part 2](images/6-questions-2.png)

The evaluation script achieved a final Recall@3 proxy score of 12/12 (1.00).

![Recall@3 evaluation – Part 1](images/6-eval.png)

![Recall@3 evaluation – Part 2](images/6-eval-2.png)

I also tested the RAG system with a question from the dataset.

![RAG answer for UE validation](images/6-rag.png)
### Question 6.i – Conclusion

The RAG system successfully indexed the emails and administrative documents.  
It retrieved relevant information for several questions and generated answers with citations.  
The Recall@3 proxy score was 1.00 on the 12 evaluation questions.  
However, this score does not guarantee that the retrieved content is relevant.  
The system also struggled when information was missing or retrieval results were redundant.  
My main improvement would be to enrich the document collection and improve retrieval diversity.