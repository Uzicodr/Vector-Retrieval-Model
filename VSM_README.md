# Vector Space Model (VSM) Information Retrieval System

## Project Overview

This project implements a **Vector Space Model (VSM)** for Information Retrieval using the Trump Speeches dataset. The system uses **TF-IDF weighting** and **cosine similarity** to rank documents based on their relevance to user queries.

### Key Features:
- **TF-IDF Weighting**: Term Frequency × Inverse Document Frequency
- **Cosine Similarity**: Measures document-query similarity in high-dimensional space
- **Alpha Threshold Filtering**: Filters results below relevance threshold (default: 0.005)
- **Multiple Interfaces**: GUI (Gradio), CLI, and test suite
- **Backward Compatible**: Supports legacy Boolean query model (AND, OR, NOT)

---

## Architecture

### Vector Space Model Components

#### 1. **Term Frequency (TF)**
```
TF(t, d) = count(t in d) / length(d)
```
- Measures how frequently a term appears in a document
- Normalized by document length to prevent bias toward longer documents

#### 2. **Document Frequency (DF)**
```
DF(t) = number of documents containing term t
```
- Indicates how common a term is across the entire collection

#### 3. **Inverse Document Frequency (IDF)**
```
IDF(t) = log(N / DF(t))
where N = total number of documents
```
- Gives higher weight to rare, more discriminative terms
- Common terms (low IDF) contribute less to similarity

#### 4. **TF-IDF Weight**
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```
- Combines term frequency and document frequency
- Rare terms with high frequency in a document get higher weights

#### 5. **Cosine Similarity**
```
similarity(q, d) = (q · d) / (||q|| × ||d||)
```
- Measures angle between query and document vectors
- Values range from 0 (no similarity) to 1 (identical vectors)

### Document Preprocessing Pipeline

1. **Tokenization**: Split text into words
2. **Case Folding**: Convert to lowercase
3. **Stop Word Removal**: Remove common words (from Stopword-List.txt)
4. **Stemming**: Reduce words to root form (Porter Stemmer)
5. **Punctuation Removal**: Clean special characters

---

## File Structure

```
├── ir_engine.py              # Core IR functions and VSM implementation
├── query_parser.py           # Query parsing (Boolean & VSM modes)
├── gui.py                    # Gradio web interface
├── cli.py                    # Command-line interface
├── test_vsm.py              # Comprehensive test suite
├── Stopword-List.txt        # Stop words for preprocessing
├── Querry List.txt          # Sample test queries
└── dataset/
    └── Trump Speeches/      # 56 Trump speeches
```

---

## Core Functions

### ir_engine.py

```python
# Vector building functions
build_tfidf_vectors(documents)
  → Returns: (tfidf_vectors, vocabulary, df, idf)

calculate_tf(documents)
  → Returns: List of tf dictionaries for each document

calculate_df(documents)
  → Returns: Dictionary of document frequencies

calculate_idf(df, N)
  → Returns: Dictionary of idf values

# Query processing
create_query_vector(query_text, idf, vocabulary)
  → Returns: Query vector in document space

execute_vsm_query(query_text, tfidf_vectors, vocabulary, idf, filenames, alpha)
  → Returns: List of (filename, score, doc_id) tuples sorted by relevance

# Similarity computation
cosine_similarity(vec1, vec2)
  → Returns: Cosine similarity score (0-1)
```

### query_parser.py

```python
# VSM query execution wrapper
execute_vsm_query_wrapper(query_text, tfidf_vectors, vocabulary, idf, filenames, alpha)
  → Returns: Ranked list of documents with similarity scores

# Boolean query execution (legacy)
execute_query(raw_query, inverted_index, positional_index, N)
  → Returns: Set of matching document IDs
```

---

## Usage

### 1. Web Interface (Gradio GUI)

```bash
python gui.py
```

- Open browser to http://localhost:7860
- Features:
  - Real-time query execution
  - Alpha threshold slider (0.0 - 1.0)
  - Model selection (VSM vs Boolean)
  - Ranked results with similarity scores

### 2. Command-Line Interface

```bash
python cli.py
```

Features:
- Interactive menu system
- VSM and Boolean search modes
- Configurable alpha threshold
- System statistics
- Sample document preview
- Predefined query tests

Options:
```
1. Search (VSM)           - Full-text search with TF-IDF
2. Search (Boolean)       - AND, OR, NOT query operations
3. Set Alpha Threshold    - Filter results (default: 0.005)
4. View Statistics        - Collection and matrix statistics
5. View Documents         - Browse sample documents
6. Test Queries           - Run predefined test queries
0. Exit
```

### 3. Test Suite

```bash
python test_vsm.py
```

Runs comprehensive tests:
- TF-IDF calculation verification
- Vector generation
- Query vector creation
- Cosine similarity metrics
- VSM query execution
- Sample query testing

---

## Query Examples

### VSM Queries (Bag of Words)
- `Trump` - Single term
- `Hillary Clinton` - Multi-term phrase
- `America economic policy` - Multiple words
- `healthcare reform` - Concept search

### Boolean Queries (Legacy)
- `Trump AND Clinton` - Both terms required
- `Hillary OR Hillary` - Either term
- `NOT Trump` - Exclude documents
- `Trump /3 Clinton` - Within 3 words proximity
- `(Trump OR Clinton) AND America` - Complex expressions

---

## Parameters and Configuration

### Alpha Threshold
- **Default**: 0.005
- **Range**: 0.0 - 1.0
- **Effect**: Filters documents with similarity < alpha
- **Lower alpha**: More results, potentially less relevant
- **Higher alpha**: Fewer results, more relevant

### TF Normalization
- Documents are normalized by length to prevent bias

### IDF Calculation
- Uses natural logarithm: `log(N/df)`
- Prevents zero weights for rare terms

---

## Performance Characteristics

### Time Complexity
- **Indexing**: O(D × T) where D = documents, T = average terms
- **Query Processing**: O(V) where V = vocabulary size
- **Similarity Computation**: O(V) per document

### Space Complexity
- **TF-IDF Vectors**: O(D × V) sparse representation
- **Inverted Index**: O(T × D) in worst case
- **Typical**: ~80-90% sparsity (sparse matrices)

### Dataset Statistics
- **Documents**: 56 Trump speeches
- **Vocabulary**: ~8,000+ unique terms (after preprocessing)
- **Average terms per document**: ~300-500

---

## Implementation Details

### Vector Representation
Documents and queries are represented as:
```python
{
    'term1': tfidf_weight1,
    'term2': tfidf_weight2,
    ...
}
```
Using dictionaries for efficient sparse vector storage.

### Similarity Scoring
Two vectors v₁ and v₂ are compared:
1. Calculate dot product: Σ(v₁[i] × v₂[i])
2. Calculate magnitudes: √(Σ(v₁[i]²)), √(Σ(v₂[i]²))
3. Cosine similarity = dot_product / (mag1 × mag2)

### Result Ranking
1. Calculate similarity scores for all documents
2. Filter by alpha threshold
3. Sort by score in descending order
4. Return ranked list with scores

---

## Key Differences from Boolean Model

| Feature | Boolean Model | VSM Model |
|---------|---------------|-----------|
| Matching | Exact/Binary | Partial/Continuous |
| Operators | AND, OR, NOT | Bag of words |
| Scoring | No scores | 0-1 similarity |
| Ranking | Unranked | Ranked by relevance |
| Precision | High (exact) | Depends on alpha |
| Recall | Limited | Better with low alpha |

---

## Theoretical Background

The Vector Space Model represents:
- **Documents** as vectors in n-dimensional space (one dimension per term)
- **Queries** as vectors in the same space
- **Similarity** as the cosine of the angle between vectors

**Advantages**:
- Allows partial matching and ranking
- Intuitive similarity metric
- Efficient computation
- Handles term relationships implicitly

**Assumptions**:
- Terms are independent features
- Document order doesn't matter
- TF-IDF adequately captures term importance

---

## Testing and Validation

### Test Queries from Dataset
```
running
Hillary Clinton
actions AND wanted
united OR plane
Pakistan OR Afghanistan OR aid
biggest AND (near OR box)
Hillary Clinton
after years /1
develop solutions /1
keep out /2
```

### Expected Behavior
- VSM provides ranked results with similarity scores
- Boolean model returns exact matches
- Lower alpha threshold → more results
- Higher alpha threshold → more relevant results

---

## Future Enhancements

1. **Query Expansion**: Automatic query expansion using synonyms
2. **Relevance Feedback**: Learn from user feedback
3. **Phrase Queries**: Support exact phrase matching in VSM
4. **Custom Weighting**: Allow user-defined TF-IDF weights
5. **Performance Optimization**: Index caching, lazy computation
6. **Machine Learning**: Learning-to-rank models
7. **Visualization**: Query vector and document space visualization

---

## Notes

### Implementation Constraints
- All Python (NLTK for stemming)
- Gradio for web interface
- In-memory processing (suitable for medium-sized collections)
- No external dependencies beyond standard scientific Python stack

### Dataset Consideration
- Trump speeches are political in nature
- Preprocessing removes political stop words
- Results reflect document content and query-document similarity

### Performance Tuning
- Increase alpha to reduce noise in results
- Decrease alpha for comprehensive recall
- Consider query length (longer queries may have higher similarity scores)

---

## Author
**Uzair Haroon** (23K-3033)

## References
- Salton, G., & McGill, M. J. (1983). Introduction to Modern Information Retrieval.
- Robertson, S. (2004). Understanding Inverse Document Frequency.
- Porter, M. S. (1980). An algorithm for suffix stripping.

---

**Last Updated**: 2026
**Model Version**: Vector Space Model v1.0
