run pip install flet before executing

I have implemented positional index witohut removing stopwords or numeric data because looking at the dataset it was quite evident that I need to preserve original words along with positions to ensure the correct proximity.
Now for inverted index I made a seperate list of tokens excluding stopwords, numeric data, remove punctuations and then performed stemming
ir_engine.py contain comments section-wise
