import faiss
import numpy as np

# Create a small index
d = 64                           # dimension
nb = 100                         # database size
xb = np.random.random((nb, d)).astype('float32')
index = faiss.IndexFlatL2(d)    # build the index
index.add(xb)                   # add vectors to the index

print("FAISS is working correctly!")
