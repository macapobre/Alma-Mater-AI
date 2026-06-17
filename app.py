import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Setup the embedding model and the folder to save your database
embeddings = OllamaEmbeddings(model="nomic-embed-text")
persist_dir = "./chroma_db"  # The folder where your database will be saved

# 2. Check if the database already exists to save time
if not os.path.exists(persist_dir):
    print("Database not found. Reading PDFs and building database... (This will take a while!)")

    # Load and split the documents
    loader = DirectoryLoader(path="./au_docs", glob="**/*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)

    # Build and save the database to the hard drive
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=persist_dir)
    print("Database built and saved successfully!")
else:
    print("Loading existing database from hard drive... (Instant!)")
    # Load the already saved database
    vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 10}) # Grabs the top 10 chunks instead of 4

# 3. Initialize the AI and Prompts
llm = ChatOllama(model="llama3")

template = """Answer the question based ONLY on the following context.
If you don't know the answer, just say that you don't know. Do not make anything up.

Context: {context}
Question: {question}

Answer:"""
prompt = PromptTemplate.from_template(template)

# 4. Build the Generation Chain (Separated from the Retriever)
# We are separating this so we can peek at the documents in the middle!
qa_chain = prompt | llm | StrOutputParser()

# 5. The Interactive Chatbot Loop
print("\n==================================================")
print("Arellano University AI Chatbot is ready!")
print("Type 'exit' to stop.")
print("==================================================")

while True:
    user_input = input("\nYou: ")

    if user_input.lower() == 'exit':
        print("Goodbye!")
        break

    print("\n[System: Searching the Arellano University database...]")

    # --- THE THOUGHT PROCESS ---
    # 1. First, we manually retrieve the documents
    found_docs = retriever.invoke(user_input)

    print("[System: Found the following relevant chunks of text:]")
    for i, doc in enumerate(found_docs):
        # Print the first 100 characters of each chunk it found so you can verify it
        clean_text = doc.page_content.replace('\n', ' ')[:100]
        print(f"  - Chunk {i + 1}: {clean_text}...")

    # 2. Combine those documents into one giant string of text
    context_text = "\n\n".join([doc.page_content for doc in found_docs])
    print("\n[System: Sending context to the AI to generate an answer...]\n")

    # 3. Stream the AI's final answer
    print("AI: ", end="", flush=True)

    # We pass the context we just gathered and the user's question directly to the chain
    for word_chunk in qa_chain.stream({"context": context_text, "question": user_input}):
        print(word_chunk, end="", flush=True)

    print("\n")  # Add a blank line when the AI is finished

# 5. The Interactive Chatbot Loop
print("\n==================================================")
print("Arellano University AI Chatbot is ready!")
print("Type 'exit' to stop.")
print("==================================================")

while True:
    # This creates the prompt waiting for your input
    user_input = input("\nYou: ")

    # Check if the user wants to quit
    if user_input.lower() == 'exit':
        print("Goodbye!")
        break

    # Send the user's question to the AI and stream the answer word-by-word
    print("AI: ", end="", flush=True)

    # Use .stream() instead of .invoke()
    for chunk in rag_chain.stream(user_input):
        print(chunk, end="", flush=True)

    print("\n")  # Add a blank line when the AI is finished