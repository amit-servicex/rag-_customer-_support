# RAG Customer Support Assistant

A portfolio-ready Retrieval-Augmented Generation (RAG) project that answers customer support questions using a local PDF knowledge base, ChromaDB retrieval, and a fine-tuned Phi-3 model with a Gradio interface.

![Gradio UI Preview 1](assets/gradio-ui-query.png)
![Gradio UI Preview 2](assets/gradio-ui-response.png)

## Overview

This project turns customer support documents into a searchable knowledge base and uses them to answer user questions with grounded responses. It was built as a practical end-to-end AI application that combines:

- PDF ingestion with PyMuPDF
- Document chunking with LangChain splitters
- Embeddings with `sentence-transformers`
- Vector search with ChromaDB
- Response generation with `transformers` + `peft`
- Interactive testing with Gradio

## Features

- Loads support PDFs from a local `pdfs/` folder
- Splits and filters document chunks for retrieval quality
- Stores embeddings in a persistent ChromaDB vector store
- Retrieves the most relevant support passages for each query
- Uses a fine-tuned Phi-3 model for grounded answers when acceleration is available
- Falls back to retrieval-only fast mode when the model is running on CPU
- Displays sources in the UI for transparency

## Project Structure

```text
.
|-- assets/
|   |-- gradio-ui-preview.png
|   |-- gradio-ui-query.png
|   `-- gradio-ui-response.png
|-- pdfs/
|   `-- support_guide.pdf
|-- week2_rag_customer_support.py
|-- week2_rag_customer_support(1).ipynb
`-- README.md
```

## Demo

The Gradio app lets users ask customer support questions such as:

- How do I return a damaged product?
- My refund has not arrived yet.
- Do you accept PayPal?
- My package shows delivered but I did not get it.

The app then:

1. Retrieves the most relevant document chunks
2. Builds a grounded prompt from the retrieved context
3. Returns an answer and optionally shows the source passages

### Screenshots

#### Query Screen

![Customer Support RAG Query UI](assets/gradio-ui-query.png)

#### Response Screen

![Customer Support RAG Response UI](assets/gradio-ui-response.png)

## Run Locally

Create and activate a virtual environment, install the required packages, and then run the script.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision torchaudio transformers peft chromadb sentence-transformers pymupdf matplotlib scikit-learn gradio langchain langchain-text-splitters
```

Launch the UI:

```bash
python3 week2_rag_customer_support.py --launch-ui --model-path /path/to/lora_adapter_v2
```

Run a single query from the terminal:

```bash
python3 week2_rag_customer_support.py --query "How do I return a damaged product?" --model-path /path/to/lora_adapter_v2
```

Build only the vector database:

```bash
python3 week2_rag_customer_support.py --build-db
```

## Notes

- If PyTorch is not installed with the correct ROCm build on AMD hardware, generation may fall back to CPU and become slow.
- The script includes a retrieval-only fast path to keep the UI responsive when full generation is not practical.
- The included PDF is a sample support document for local testing.

## Why This Project Matters

This project demonstrates practical applied AI engineering:

- building a local retrieval pipeline
- grounding LLM responses in source documents
- handling real-world environment issues gracefully
- packaging the result as an interactive product instead of just a notebook

## Author

Built by Amit as part of hands-on practice in RAG, vector search, and LLM application development.
