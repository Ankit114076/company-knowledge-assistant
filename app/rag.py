from typing import List, Tuple
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.docstore.document import Document

from langchain_core .globals import set_llm_cache
from langchain_redis import RedisSemanticCache

from .utils import get_vector_store

from langchain_cohere import CohereRerank
from langchain_classic.retrievers import ContextualCompressionRetriever




SYSTEM = """You are a grounded company knowledge assistant.

Always base answers strictly on the provided context.

If multiple documents contain conflicting information:
1. Prefer the official company policy over FAQs or informal guides.
2. Prefer the most recent effective policy when multiple policies exist.
3. If the conflict cannot be resolved, explicitly mention the discrepancy.

If the answer isn't present, reply with "I don't know."

Respond concisely and clearly.
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("user",
     "Question:\n{input}\n\n"
     "Context:\n{context}\n\n"
     "Rule: Prefer the most recent policy by effective date.")
])

REDIS_URL = os.getenv("REDIS_URL")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# set_llm_cache(
#     RedisSemanticCache(
#         redis_url=REDIS_URL,
#         embeddings =embeddings,
#         distance_threshold = 0.98
#     )
# )

async def _build_chain(category : str = None):
    store = await get_vector_store()  
    search_kwargs={"k": int(os.getenv("RETRIEVAL_K","5"))}
    if category:
        search_kwargs["filter"] = {"category":category}
    base_retriever = store.as_retriever(search_kwargs=search_kwargs)
    # compressor = CohereRerank(
    #     top_n = 3,
    #     model = "rerank-multilingual-v3.0"
    # )
    # retriever = ContextualCompressionRetriever(
    #     base_retriever=base_retriever,
    #     base_compressor = compressor
    # )
    retriever = base_retriever
    test_docs = await base_retriever.ainvoke(
        "What is the daily meal reimbursement limit for international travel?"
    )

    print("\n========== BASE RETRIEVER RESULTS ==========")

    for i, doc in enumerate(test_docs, 1):
        print(f"\nDocument {i}")
        print("Source:", doc.metadata.get("source"))
        print("Category:", doc.metadata.get("category"))
        print("Content:", doc.page_content)
    llm = ChatOpenAI(model="gpt-4o-mini")
    doc_chain = create_stuff_documents_chain(llm, PROMPT)
    rag_chain = create_retrieval_chain(retriever, doc_chain)
    print("CATEGORY RECEIVED:", repr(category))
    print("SEARCH KWARGS:", search_kwargs)
    return rag_chain



async def answer_with_docs_async(question: str, category: str):
    chain = await _build_chain(category)
    result = await chain.ainvoke({"input": question})

    print("\n========== RETRIEVED CONTEXT ==========")

    for i, doc in enumerate(result["context"], 1):
        print(f"\n--- Document {i} ---")
        print("SOURCE:", doc.metadata.get("source"))
        print("CONTENT:", doc.page_content)

    print("\n========== FINAL ANSWER ==========")
    print(result["answer"])

    answer = result["answer"]
    docs = result["context"]

    unique_sources = {
        d.metadata.get("source")
        for d in docs if d.metadata.get("source")
    }

    sources = sorted(unique_sources)
    contexts = [d.page_content for d in docs]

    return answer, sources, contexts
