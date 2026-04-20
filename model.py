import os
import nltk
import re
import math
from nltk.stem import WordNetLemmatizer

stopwords = []
with open('Stopword-List.txt', 'r') as f:
    for word in f:
        stopwords.append(word.strip().lower())

#breaks document into clean words, stopwords and punctuation
def tokenize(document):
    processed_tokens=[]
    tokens = nltk.word_tokenize(document)
    for token in tokens:
        token = token.lower()
        parts = re.split(r'[-.]', token)
        for part in parts:
            part = re.sub(r'^\W+|\W+$', '', part)
            if part == '':
                continue
            if part in stopwords:
                continue
            if part.isalpha():
                processed_tokens.append(part)
    return processed_tokens

#reduces words to their base form
def lemmatization(tokens):
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(word) for word in tokens]

#loads all speeches in numeric order
def load_documents():
    folder_path = "dataset/Trump Speechs"
    documents = []
    filenames = []
    files = os.listdir(folder_path)
    for file in sorted(files, key=lambda x: int(re.search(r'\d+', x).group())):
        path = os.path.join(folder_path, file)
        with open(path, 'r', encoding='utf-8') as f:
            documents.append(f.read())
            filenames.append(file)
    return documents, filenames

#cleans up the query the same way we cleaned the documents
def preprocessquery(term):
    tokens = nltk.word_tokenize(term)
    processed = []

    for token in tokens:
        token = token.lower()
        token = re.sub(r'^\W+|\W+$', '', token)

        if token == '':
            continue
        if not token.isalpha():
            continue
        if token in stopwords:
            continue

        processed.append(token)

    if not processed:
        return None

    return lemmatization(processed)

#how often does each word show up in each document
def gettf(documents):
    tf_list = []
    for document in documents:
        tokens = tokenize(document)
        lemmatized_tokens = lemmatization(tokens)
        
        term_count = {}
        for token in lemmatized_tokens:
            term_count[token] = term_count.get(token, 0) + 1
        doc_length = len(lemmatized_tokens) if lemmatized_tokens else 1
        tf_dict = {term: count / doc_length for term, count in term_count.items()}
        tf_list.append(tf_dict)
    
    return tf_list

# how many documents contain each word
def getdf(documents):
    df = {}
    for document in documents:
        tokens = tokenize(document)
        lemmatized_tokens = lemmatization(tokens)
        unique_terms = set(lemmatized_tokens)
        
        for term in unique_terms:
            df[term] = df.get(term, 0) + 1
    
    return df

#rare words get higher weight, smoothing improved my recall btw
def getidf(df, N):
    idf = {}
    for term, doc_freq in df.items():
        idf[term] = math.log((N + 1) / (doc_freq + 1)) + 1
    return idf

#puts it all together into tfidf vectors for every document
def build_tfidf_vectors(documents):
    N = len(documents)
    
    tf_list = gettf(documents)
    df = getdf(documents)
    idf = getidf(df, N)
    
    vocabulary = set(df.keys())
    
    tfidf_vectors = []
    for tf_dict in tf_list:
        tfidf_dict = {}
        for term, tf_value in tf_dict.items():
            tfidf_dict[term] = tf_value * idf.get(term, 0)
        tfidf_vectors.append(tfidf_dict)
    
    return tfidf_vectors, vocabulary, df, idf

#turns the query into the same vector space as the documents
def create_query_vector(query_text, idf, vocabulary):
    tokens = preprocessquery(query_text) if isinstance(query_text, str) else query_text
    if tokens is None:
        return {}
    
    term_count = {}
    for token in tokens:
        if token in vocabulary:
            term_count[token] = term_count.get(token, 0) + 1
    
    query_length = len(tokens) if tokens else 1
    query_vector = {}
    
    for term, count in term_count.items():
        tf = count / query_length
        query_vector[term] = tf * idf.get(term, 0)
    
    return query_vector

# a.b/(|a|*|b|)
def cosine_similarity(vec1, vec2):
    if not vec1 or not vec2:
        return 0.0

    dotproduct = 0.0
    if len(vec1) < len(vec2): #optimization to loop over smaller vectors
        small, large = vec1, vec2
    else:
        small, large = vec2, vec1

    for term in small:
        if term in large:
            dotproduct += small[term] * large[term]

    a_modulus = 0.0
    for val in vec1.values():
        a_modulus += val **2

    b_modulus = 0.0
    for val in vec2.values():
        b_modulus += val **2

    a_modulus = math.sqrt(a_modulus)
    b_modulus = math.sqrt(b_modulus)

    if a_modulus == 0 or b_modulus == 0:
        return 0.0

    return dotproduct/(a_modulus * b_modulus)

#finds and ranks documents relevant
def execute_vsm_query(query_text, tfidf_vectors, vocabulary, idf, filenames, alpha=0.005):
    querytokens = preprocessquery(query_text)
    if querytokens is None:
        return []
    
    if not query_text.strip():
        return []

    query_vector = create_query_vector(querytokens, idf, vocabulary)
    if not query_vector:
        return []

    # only bother scoring docs that share at least one term with the query
    candidate_docs = set()
    for doc_id, doc_vector in enumerate(tfidf_vectors):
        for term in query_vector:
            if term in doc_vector:
                candidate_docs.add(doc_id)
                break

    results = []
    for doc_id in candidate_docs:
        similarity = cosine_similarity(query_vector, tfidf_vectors[doc_id])

        if similarity >= alpha:
            results.append((filenames[doc_id], similarity, doc_id))

    results.sort(key=lambda x: x[1], reverse=True)

    return results