from dotenv import load_dotenv
load_dotenv()

# Step 1 - Load the PDF document
from langchain_community.document_loaders import PyPDFLoader
file_path = "dl-curriculum.pdf"
loader = PyPDFLoader(file_path)
docs = loader.load()

# Step 2 - Split the document into chunks
from langchain.text_splitter import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(docs)

# Step 3 - Create embeddings
from langchain_openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings()

# Step 4 - Store embeddings in FAISS
from langchain_community.vectorstores import FAISS
vector_store = FAISS.from_documents(chunks, embeddings)
vector_store.save_local("faiss_index")

# Step 5 - Query the vector database
query = "can you generate a five question for the interview on the topic deep learning?"
results = vector_store.similarity_search(query, k=3)

# Step 6 - retrieval and passing to the llm 
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.6)
from langchain.chains import RetrievalQA
qa_chain = RetrievalQA.from_chain_type(
    llm=llm, 
    chain_type="stuff", 
    retriever=vector_store.as_retriever(),
    return_source_documents=True
    )
response = qa_chain.run(query)
print(response)


