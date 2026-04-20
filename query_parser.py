import re
from model import execute_vsm_query

def execute_vsm_query_wrapper(query_text, tfidf_vectors, vocabulary, idf, filenames, alpha=0.005):
    return execute_vsm_query(query_text, tfidf_vectors, vocabulary, idf, filenames, alpha)