#!/usr/bin/env python3
"""
Week 2 RAG pipeline over PDF knowledge base, converted from the notebook into a
plain Python script for local execution.

Example usage:
    python3 week2_rag_customer_support.py --build-db
    python3 week2_rag_customer_support.py --query "How do I return a damaged product?"
    python3 week2_rag_customer_support.py --query "How long do refunds take?" --model-path /path/to/lora_adapter_v2
    python3 week2_rag_customer_support.py --launch-ui --model-path /path/to/lora_adapter_v2
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
import warnings
from pathlib import Path

import chromadb
import fitz
import matplotlib.pyplot as plt
import torch
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    # Newer LangChain versions expose Document from langchain_core.
    from langchain_core.documents import Document
except ImportError:
    # Older versions kept it under langchain.schema.
    from langchain.schema import Document

try:
    # Newer LangChain versions split text splitters into a separate package.
    from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
except ImportError:
    # Older versions kept them under langchain.text_splitter.
    from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter

warnings.filterwarnings("ignore")

# Base paths are kept relative to this script so the project is portable.
BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "pdfs"
CHROMA_DIR = BASE_DIR / "chroma_db"
CHUNK_PLOT_PATH = BASE_DIR / "chunk_size_distribution.png"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION = "support_docs"
DEFAULT_LOCAL_ADAPTER = Path("/home/amitks/Documents/Practice/fine_tune_phi3_customer_support/lora_adapter_v2")

SYSTEM_PROMPT = """You are a professional customer support agent.
Answer the customer's question using ONLY the provided context.
If the context doesn't contain the answer, say: "I don't have specific information about this. Please contact our support team directly."
Do not make up information that is not in the context."""

SAMPLE_TEXT = """
ACME E-Commerce Customer Support Guide v2.1

RETURNS AND REFUNDS POLICY
We accept returns within 30 days of purchase for most items.
Items must be unused and in original packaging.
Electronics have a 15-day return window due to manufacturer policies.
To initiate a return, visit your Order History and click 'Return Item'.
Refunds are processed within 5-7 business days after we receive the item.
Original shipping charges are non-refundable unless the error was ours.
Damaged or defective items qualify for free return shipping.

ORDER TRACKING
Once your order ships, you will receive a tracking email within 24 hours.
Standard delivery takes 3-5 business days.
Express delivery takes 1-2 business days and costs an additional fee.
International orders may take 7-14 business days.
If your tracking shows delivered but you haven't received your package,
please wait 24 hours as carriers sometimes update early.
After 24 hours, contact us and we will file a trace with the carrier.

PAYMENT ISSUES
We accept Visa, Mastercard, American Express, PayPal, and UPI.
If your payment fails, first check with your bank for any blocks.
Duplicate charges are automatically reversed within 3-5 business days.
For subscription billing issues, go to Account > Subscription > Billing History.
We do not store full card numbers - only last 4 digits are visible.

ACCOUNT MANAGEMENT
To reset your password, click 'Forgot Password' on the login page.
Email changes require verification from both old and new email addresses.
You can have up to 5 saved addresses in your account.
To delete your account, contact support - this action is irreversible.
Account data is retained for 90 days after deletion per our privacy policy.

PRODUCT ISSUES
For defective products, please provide photos/video evidence.
Warranty claims must be submitted within the warranty period shown on your receipt.
We offer replacement first; if unavailable, a full refund is provided.
Wear and tear is not covered under warranty.
Third-party accessories are not covered under our warranty.
""".strip()


def ensure_sample_pdf(pdf_dir: Path) -> Path:
    # Create the local PDF folder if it does not exist yet.
    pdf_dir.mkdir(parents=True, exist_ok=True)
    sample_pdf_path = pdf_dir / "support_guide.pdf"
    if sample_pdf_path.exists():
        return sample_pdf_path

    # If the user has not added real PDFs yet, create one sample document so
    # the rest of the RAG pipeline can still be tested end-to-end.
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), SAMPLE_TEXT, fontsize=11)
    doc.save(sample_pdf_path)
    doc.close()
    return sample_pdf_path


def load_pdfs(pdf_dir: Path) -> list[dict]:
    # Each page is stored separately because page-level metadata is helpful for
    # debugging retrieval quality later.
    documents = []
    for pdf_file in sorted(pdf_dir.glob("*.pdf")):
        doc = fitz.open(str(pdf_file))
        print(f"\nLoading: {pdf_file.name} ({len(doc)} pages)")
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            # Skip pages that are effectively empty after extraction.
            if len(text.strip()) < 50:
                continue
            documents.append(
                {
                    "text": text,
                    "source": pdf_file.name,
                    "page": page_num + 1,
                    "total_pages": len(doc),
                }
            )
        doc.close()

    print(f"\nTotal pages loaded: {len(documents)}")
    return documents


def convert_to_langchain_docs(raw_docs: list[dict]) -> list[Document]:
    # LangChain splitters and vector-store helpers work nicely with Document objects.
    return [
        Document(
            page_content=doc["text"],
            metadata={"source": doc["source"], "page": doc["page"]},
        )
        for doc in raw_docs
    ]


def chunk_documents(lc_docs: list[Document]) -> tuple[list[Document], list[Document], list[Document]]:
    # Fixed chunking is included only for comparison with the smarter recursive approach.
    fixed_splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=0,
        separator="\n",
    )
    # Recursive splitting tries larger separators first, which preserves more
    # natural text boundaries like paragraphs and sentences.
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    fixed_chunks = fixed_splitter.split_documents(lc_docs)
    recursive_chunks = recursive_splitter.split_documents(lc_docs)
    # Very tiny chunks are often poor retrieval candidates, so we drop them.
    good_chunks = [chunk for chunk in recursive_chunks if len(chunk.page_content) >= 100]

    print(f"Fixed chunking: {len(fixed_chunks)} chunks")
    print(f"Recursive chunking: {len(recursive_chunks)} chunks")
    print(f"After filtering small chunks: {len(good_chunks)} chunks")

    return fixed_chunks, recursive_chunks, good_chunks


def save_chunk_histogram(chunks: list[Document], output_path: Path) -> None:
    # This chart helps inspect whether the chosen chunk size is too small or too uneven.
    chunk_lengths = [len(chunk.page_content) for chunk in chunks]
    plt.figure(figsize=(10, 4))
    plt.hist(chunk_lengths, bins=30, color="steelblue", edgecolor="white")
    plt.xlabel("Chunk length (chars)")
    plt.ylabel("Count")
    plt.title("Chunk size distribution")
    plt.axvline(x=100, color="red", linestyle="--", label="Min useful size")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Chunk distribution plot saved to: {output_path}")


def inspect_embeddings(embed_model_name: str) -> SentenceTransformer:
    # Load the embedding model once and run a quick sanity-check on semantic similarity.
    print("Embedding model load ho raha hai...")
    embed_model = SentenceTransformer(embed_model_name)
    print("Model ready.")

    test_sentences = [
        "How do I return a product?",
        "What is the return policy?",
        "I want to send back my order.",
        "How do I track my shipment?",
        "What payment methods do you accept?",
    ]
    embeddings = embed_model.encode(test_sentences)
    sim_matrix = cosine_similarity(embeddings)

    print(f"Embedding shape: {embeddings.shape}")
    print("\n--- Similarity scores (query: 'How do I return a product?') ---")
    for sentence, score in zip(test_sentences, sim_matrix[0]):
        # ASCII bar keeps terminal output readable across different systems.
        bar = "#" * int(score * 20)
        print(f"{score:.3f} {bar} | {sentence}")

    return embed_model


def build_vector_store(
    chunks: list[Document],
    chroma_dir: Path,
    collection_name: str = DEFAULT_COLLECTION,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
):
    # Persistent storage means the Chroma database lives on disk locally.
    chroma_dir.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        # Recreate the collection each run so you always start from a clean DB.
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass

    # Chroma can call the sentence-transformer embedding model internally.
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embed_model_name)
    collection = chroma_client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    print("Chunks embed karke ChromaDB mein store kar rahe hain...")
    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        # Batch inserts reduce memory spikes and keep large ingests manageable.
        batch = chunks[i : i + batch_size]
        collection.add(
            documents=[chunk.page_content for chunk in batch],
            metadatas=[chunk.metadata for chunk in batch],
            ids=[f"chunk_{i + j}" for j in range(len(batch))],
        )
        print(f"  {min(i + batch_size, len(chunks))}/{len(chunks)} chunks stored...", end="\r")

    print(f"\nDone! Total chunks in DB: {collection.count()}")
    return collection


def retrieve(collection, query: str, n_results: int = 3, threshold: float = 0.3) -> list[dict]:
    # Ask Chroma for the nearest chunks to the user query.
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "distances", "metadatas"],
    )

    retrieved = []
    for doc, dist, meta in zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0],
    ):
        # Chroma returns cosine distance, so convert it into a similarity score.
        similarity = 1 - dist
        if similarity >= threshold:
            retrieved.append(
                {
                    "text": doc,
                    "similarity": similarity,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", "?"),
                }
            )

    return retrieved


def load_generation_model(model_path: str):
    # Try Unsloth first when available, but fall back to plain transformers + peft
    # because that is often easier to run on local machines.
    unsloth_error = None
    try:
        from unsloth import FastLanguageModel
        print(f"Model load ho raha hai with Unsloth: {model_path}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
        print("Model ready via Unsloth.")
        return model, tokenizer
    except Exception as exc:
        unsloth_error = exc
        print("Unsloth load failed. Falling back to transformers + peft.")

    from peft import PeftModel
    from transformers import AutoConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_path = Path(model_path)
    base_model_name = model_path
    if adapter_path.exists() and adapter_path.is_dir():
        adapter_config_path = adapter_path / "adapter_config.json"
        if adapter_config_path.exists():
            adapter_config = json.loads(adapter_config_path.read_text())
            base_model_name = adapter_config.get("base_model_name_or_path", model_path)

    # The Unsloth 4-bit base model is convenient on GPU, but plain transformers
    # on CPU generally wants the standard Hugging Face base model instead.
    if not torch.cuda.is_available() and "phi-3-mini-4k-instruct-bnb-4bit" in base_model_name.lower():
        base_model_name = "microsoft/Phi-3-mini-4k-instruct"

    print(f"Base model: {base_model_name}")
    print(f"Adapter path: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path if adapter_path.exists() else base_model_name,
        trust_remote_code=True,
    )

    # Phi-3 config formats vary across transformers/model-code combinations.
    # Normalize rope_scaling so the downloaded remote model code can construct the model.
    config = AutoConfig.from_pretrained(base_model_name, trust_remote_code=True)
    rope_scaling = getattr(config, "rope_scaling", None)
    if isinstance(rope_scaling, dict):
        rope_type = rope_scaling.get("type") or rope_scaling.get("rope_type")
        if rope_type in (None, "default"):
            config.rope_scaling = None
        else:
            normalized_rope_scaling = dict(rope_scaling)
            normalized_rope_scaling["type"] = rope_type
            config.rope_scaling = normalized_rope_scaling
    config._attn_implementation = "eager"

    model_kwargs = {
        "config": config,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"
        model_kwargs["torch_dtype"] = torch.float16
    else:
        model_kwargs["torch_dtype"] = torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    model = PeftModel.from_pretrained(base_model, model_path)
    model.eval()

    if torch.cuda.is_available():
        print("Model ready via transformers + peft on GPU.")
    else:
        print("Model ready via transformers + peft on CPU. Generation may be slow.")
    if unsloth_error is not None:
        print(f"Unsloth error was: {unsloth_error}")
    return model, tokenizer


def get_model_device(model) -> str:
    # device_map="auto" models may not match torch.cuda.is_available(), so inspect the model itself.
    try:
        return str(next(model.parameters()).device)
    except (StopIteration, AttributeError, TypeError):
        return "cuda" if torch.cuda.is_available() else "cpu"


def build_retrieval_only_answer(query: str, retrieved: list[dict]) -> str:
    # Keep the UI responsive on CPU-only runs by returning a grounded summary from retrieved chunks.
    if not retrieved:
        return "I don't have specific information about this. Please contact our support team directly."

    top_chunk = retrieved[0]["text"].strip().replace("\n", " ")
    if len(top_chunk) > 500:
        top_chunk = top_chunk[:500].rsplit(" ", 1)[0] + "..."

    return (
        "Running in retrieval-only fast mode because the generation model is on CPU or unavailable. "
        f"Based on the knowledge base, the most relevant information for '{query}' is:\n\n{top_chunk}"
    )


def rag_answer(query: str, collection, model, tokenizer, n_chunks: int = 3, verbose: bool = True) -> dict:
    # First pull relevant knowledge-base chunks for the user question.
    retrieved = retrieve(collection, query, n_results=n_chunks)

    if verbose:
        print(f"\nQuery: {query}")
        print(f"Retrieved {len(retrieved)} chunks:")
        for i, item in enumerate(retrieved, start=1):
            print(f"  [{i}] Score={item['similarity']:.3f} | {item['text'][:100]}...")

    if retrieved:
        # Attach source metadata so the model sees where each text snippet came from.
        context = "\n\n".join(
            [f"[Source: {item['source']}, Page {item['page']}]\n{item['text']}" for item in retrieved]
        )
        user_message = f"Context from knowledge base:\n{context}\n\nCustomer question: {query}"
    else:
        # Explicitly tell the model no context was found, which reduces guessing.
        user_message = f"No relevant context found in knowledge base.\n\nCustomer question: {query}"

    # Build a chat-style prompt expected by the fine-tuned Phi-style model.
    prompt = (
        f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n"
        f"<|user|>\n{user_message}<|end|>\n"
        f"<|assistant|>\n"
    )

    model_device = get_model_device(model)
    device = "cuda" if model_device.startswith("cuda") else "cpu"
    is_cpu = device == "cpu"

    if is_cpu:
        return {
            "query": query,
            "retrieved_chunks": retrieved,
            "answer": build_retrieval_only_answer(query, retrieved),
            "had_context": bool(retrieved),
        }

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    generation_kwargs = {
        "max_new_tokens": 96,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    with torch.no_grad():
        try:
            outputs = model.generate(
                **inputs,
                **generation_kwargs,
            )
        except AttributeError as exc:
            # Some Phi/transformers combinations break on DynamicCache internals.
            # Fall back to uncached generation instead of failing the whole request.
            if "seen_tokens" not in str(exc):
                raise
            generation_kwargs["use_cache"] = False
            outputs = model.generate(
                **inputs,
                **generation_kwargs,
            )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    )

    return {
        "query": query,
        "retrieved_chunks": retrieved,
        "answer": answer,
        "had_context": bool(retrieved),
    }


def answer_without_rag(query: str, model, tokenizer) -> str:
    # This helper is only for comparing model behavior with and without retrieval context.
    prompt = (
        "<|system|>\nYou are a professional customer support agent.<|end|>\n"
        f"<|user|>\n{query}<|end|>\n"
        "<|assistant|>\n"
    )
    model_device = get_model_device(model)
    device = "cuda" if model_device.startswith("cuda") else "cpu"
    is_cpu = device == "cpu"
    if is_cpu:
        return "Skipping no-RAG generation because the model is running on CPU."
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    generation_kwargs = {
        "max_new_tokens": 80,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    with torch.no_grad():
        try:
            outputs = model.generate(
                **inputs,
                **generation_kwargs,
            )
        except AttributeError as exc:
            if "seen_tokens" not in str(exc):
                raise
            generation_kwargs["use_cache"] = False
            outputs = model.generate(
                **inputs,
                **generation_kwargs,
            )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def run_retrieval_smoke_test(collection) -> None:
    # Quick checks to see whether retrieval is returning sensible chunks.
    test_queries = [
        "How do I return a damaged product?",
        "My order hasn't arrived yet, what should I do?",
        "Can I change my delivery address?",
    ]
    for query in test_queries:
        print(f"\nQuery: {query}")
        results = retrieve(collection, query, n_results=2)
        if not results:
            print("  [No relevant chunks found - below threshold]")
        for item in results:
            print(f"  Score: {item['similarity']:.3f} | Source: {item['source']} p.{item['page']}")
            print(f"  Text: {item['text'][:150]}...")


def run_stress_test(collection, model, tokenizer) -> None:
    # These prompts intentionally include vague and out-of-scope questions to expose failure modes.
    stress_test_queries = [
        "Do you offer student discounts?",
        "Can I use cryptocurrency to pay?",
        "It's broken",
        "Help",
        "What is your return policy and how long does the refund take and what payment methods do you accept?",
        "How do I return a defective product?",
        "What is the warranty policy?",
    ]

    print("STRESS TEST RESULTS")
    print("=" * 60)
    for query in stress_test_queries:
        result = rag_answer(query, collection, model, tokenizer, verbose=False)
        print(f"\nQ: {query}")
        print(f"Chunks retrieved: {len(result['retrieved_chunks'])}")
        if result["retrieved_chunks"]:
            print(f"Best score: {result['retrieved_chunks'][0]['similarity']:.3f}")
        print(f"A: {result['answer'][:200]}...")
        print("Grade: ___ | Failure type: ___ | Notes: ___")


def run_rag_vs_no_rag(collection, model, tokenizer) -> None:
    # Compare grounded answers against answers produced from model memory alone.
    comparison_queries = [
        "How many days do I have to return a product?",
        "How long does a refund take?",
        "What happens if my package shows delivered but I didn't receive it?",
    ]

    print("RAG vs No-RAG COMPARISON")
    print("=" * 60)
    for query in comparison_queries:
        print(f"\nQuestion: {query}")
        print("-" * 40)
        no_rag = answer_without_rag(query, model, tokenizer)
        rag_result = rag_answer(query, collection, model, tokenizer, verbose=False)
        print(f"WITHOUT RAG:\n{no_rag[:300]}")
        print(f"\nWITH RAG:\n{rag_result['answer'][:300]}")
        print("\nWinner: ___ | Reason: ___")


def launch_gradio_ui(collection, model, tokenizer) -> None:
    # Gradio gives a simple local web UI for trying the pipeline interactively.
    import gradio as gr

    def chat_interface(query: str, show_sources: bool):
        if not query.strip():
            return "Please enter a question.", ""

        if model is None or tokenizer is None:
            return (
                "Generation model is not loaded. Relaunch with --model-path pointing to your LoRA adapter or model repo.",
                "",
            )

        try:
            result = rag_answer(query, collection, model, tokenizer, verbose=False)
            answer = result["answer"].strip() or "Model returned an empty answer."

            sources = ""
            if show_sources and result["retrieved_chunks"]:
                sources = "**Sources used:**\n"
                for i, chunk in enumerate(result["retrieved_chunks"], start=1):
                    sources += f"\n[{i}] Score: {chunk['similarity']:.2f} | {chunk['source']} p.{chunk['page']}\n"
                    sources += f"```{chunk['text'][:200]}...```\n"
            elif not result["retrieved_chunks"]:
                sources = "No relevant chunks retrieved from knowledge base."

            return answer, sources
        except Exception as exc:
            traceback.print_exc()
            return f"Request failed: {exc}", "Check the terminal for the full Python traceback."

    with gr.Blocks(title="Customer Support RAG") as demo:
        gr.Markdown("## Customer Support Assistant (RAG + Fine-tuned Phi-3)")
        gr.Markdown("Powered by: PDF knowledge base + QLoRA fine-tuned Phi-3-mini")

        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="Your question",
                    placeholder="e.g. How do I return a damaged product?",
                    lines=2,
                )
                show_sources = gr.Checkbox(label="Show retrieved sources", value=True)
                submit_btn = gr.Button("Ask", variant="primary")

        with gr.Row():
            answer_output = gr.Textbox(label="Answer", lines=6)
            sources_output = gr.Markdown(label="Sources")

        gr.Examples(
            examples=[
                ["How do I return a product?", True],
                ["My refund hasn't arrived yet.", True],
                ["Do you accept PayPal?", True],
                ["My package shows delivered but I didn't get it.", True],
            ],
            inputs=[query_input, show_sources],
        )

        submit_btn.click(
            fn=chat_interface,
            inputs=[query_input, show_sources],
            outputs=[answer_output, sources_output],
        )
        query_input.submit(
            fn=chat_interface,
            inputs=[query_input, show_sources],
            outputs=[answer_output, sources_output],
        )

    demo.queue()
    demo.launch(share=False, show_error=True)


def parse_args() -> argparse.Namespace:
    # Command-line flags let the same script handle DB building, querying, testing, and UI launch.
    parser = argparse.ArgumentParser(description="Run the Week 2 RAG customer support pipeline locally.")
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR, help="Directory containing PDF files.")
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR, help="Directory for ChromaDB persistence.")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="SentenceTransformer embedding model.")
    parser.add_argument(
        "--model-path",
        default=os.getenv("HF_MODEL_REPO"),
        help=(
            "Local LoRA adapter folder or Hugging Face repo to use for generation. "
            "Example: /home/amitks/Documents/Practice/fine_tune_phi3_customer_support/lora_adapter_v2"
        ),
    )
    parser.add_argument("--query", help="Single query to answer.")
    parser.add_argument("--threshold", type=float, default=0.3, help="Retrieval similarity threshold.")
    parser.add_argument("--n-results", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument("--build-db", action="store_true", help="Build the vector DB and exit.")
    parser.add_argument("--stress-test", action="store_true", help="Run the stress-test queries.")
    parser.add_argument("--compare-no-rag", action="store_true", help="Run the RAG vs no-RAG comparison.")
    parser.add_argument("--launch-ui", action="store_true", help="Launch the Gradio UI.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # If the user has not added PDFs yet, create one sample file so the script remains runnable.
    if not any(args.pdf_dir.glob("*.pdf")):
        sample_pdf = ensure_sample_pdf(args.pdf_dir)
        print(f"No PDFs found. Sample PDF created at: {sample_pdf}")

    # Read and inspect the source documents before building embeddings.
    raw_docs = load_pdfs(args.pdf_dir)
    if not raw_docs:
        raise RuntimeError(f"No readable PDF content found in {args.pdf_dir}")

    print("\n--- First document preview ---")
    print(raw_docs[0]["text"][:500])
    print(f"\nSource: {raw_docs[0]['source']}, Page: {raw_docs[0]['page']}")

    lc_docs = convert_to_langchain_docs(raw_docs)
    fixed_chunks, recursive_chunks, chunks = chunk_documents(lc_docs)

    print("\n--- Fixed chunk example ---")
    print(repr(fixed_chunks[0].page_content[:200]))
    print("\n--- Recursive chunk example ---")
    print(repr(recursive_chunks[0].page_content[:200]))

    save_chunk_histogram(chunks, CHUNK_PLOT_PATH)
    if chunks:
        avg_chunk = sum(len(chunk.page_content) for chunk in chunks) / len(chunks)
        print(f"\nFinal chunk count: {len(chunks)}")
        print(f"Average chunk size: {avg_chunk:.0f} chars")

    # Build embeddings and store all final chunks in the local vector database.
    inspect_embeddings(args.embed_model)
    collection = build_vector_store(chunks, args.chroma_dir, embed_model_name=args.embed_model)

    # Basic retrieval test runs every time so you can see whether the vector DB looks healthy.
    run_retrieval_smoke_test(collection)

    if args.build_db and not any([args.query, args.stress_test, args.compare_no_rag, args.launch_ui]):
        return

    # Stress-test / comparison / UI generation require the fine-tuned model.
    if not args.model_path and any([args.stress_test, args.compare_no_rag, args.launch_ui]):
        raise ValueError(
            "These generation steps need --model-path (or HF_MODEL_REPO env var) to be set.\n"
            f"Example local adapter path: {DEFAULT_LOCAL_ADAPTER}"
        )

    model = tokenizer = None
    if args.model_path and (Path(args.model_path).exists() or "/" in args.model_path):
        try:
            model, tokenizer = load_generation_model(args.model_path)
        except RuntimeError as exc:
            if args.query and not any([args.stress_test, args.compare_no_rag, args.launch_ui]):
                print(f"\nWarning: {exc}")
                print("Continuing in retrieval-only mode for this query.")
            else:
                raise

    if args.query:
        # Show retrieval output first so you can inspect what evidence was found.
        retrieval_only = retrieve(collection, args.query, n_results=args.n_results, threshold=args.threshold)
        print("\nRETRIEVAL RESULTS")
        print("=" * 60)
        for item in retrieval_only:
            print(f"Score: {item['similarity']:.3f} | Source: {item['source']} p.{item['page']}")
            print(f"{item['text'][:250]}...\n")

        if model and tokenizer:
            # If a generation model is available, produce the final grounded answer too.
            result = rag_answer(args.query, collection, model, tokenizer, n_chunks=args.n_results)
            print("\nANSWER")
            print("=" * 60)
            print(result["answer"])
        else:
            print(
                "\nNo generation model loaded. To get a final answer, pass:\n"
                f"--model-path {DEFAULT_LOCAL_ADAPTER}"
            )

    if args.stress_test:
        run_stress_test(collection, model, tokenizer)

    if args.compare_no_rag:
        run_rag_vs_no_rag(collection, model, tokenizer)

    if args.launch_ui:
        launch_gradio_ui(collection, model, tokenizer)


if __name__ == "__main__":
    main()
