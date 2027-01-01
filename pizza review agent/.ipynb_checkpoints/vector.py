#!/usr/bin/env python
# coding: utf-8

# In[2]:


from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd


# In[4]:


df = pd.read_csv("realistic_restaurant_reviews.csv")
df.head()


# In[7]:


db_location = "./chroma_db"
add_documents = not os.path.exists(db_location)
embeddings = OllamaEmbeddings(model="mxbai-embed-large")


# In[10]:


if add_documents:
    documents = []
    ids = []
    for i, row in df.iterrows():
        document = Document(
            page_content = row['Title'] + " " + row["Review"],
            metadata = {"rating": row["Rating"], "date": row["Date"]},
            id = str(i)
        )
        ids.append(str(i))
        documents.append(document)


# In[11]:


#vectorDB
vector =Chroma(
    collection_name = "restaurant_review",
    persist_directory = db_location,
    embedding_function = embeddings
)


# In[15]:


if add_documents:
    vector.add_documents(documents=documents, ids=ids)

retriever = vector.as_retriever(
    search_kwargs={"k": 5}
)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




