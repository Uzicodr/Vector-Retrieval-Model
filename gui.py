import gradio as gr
import threading

from model import (
    load_documents,
    build_tfidf_vectors,
    execute_vsm_query,
)

state = {
    "inv": None,
    "pos": None,
    "files": [],
    "N": 0,
    "tfidf_vectors": None,
    "vocabulary": None,
    "idf": None,
}
loaded = threading.Event()

def load_index():
    docs, files = load_documents()
    state["files"] = files
    state["N"] = len(docs)
    
    # Build VSM components
    tfidf_vectors, vocabulary, df, idf = build_tfidf_vectors(docs)
    state["tfidf_vectors"] = tfidf_vectors
    state["vocabulary"] = vocabulary
    state["idf"] = idf
    
    loaded.set()

def run_query(query_text):
    if not query_text.strip():
        return ""
    
    try:
        # Use Vector Space Model
        results = execute_vsm_query(
            query_text,
            state["tfidf_vectors"],
            state["vocabulary"],
            state["idf"],
            state["files"],
            alpha=0.005
        )
        
        if not results:
            return "<p style='color:#FFD700'>No results found.</p>"
        
        rows = "".join(
            f"""<div style='
                padding:14px 18px;
                margin-bottom:8px;
                border-radius:10px;
                background:#2a2a2a;
                border:1px solid #FFD700;
                color:#FFD700;
                display:flex;
                align-items:center;
                gap:14px;
                justify-content:space-between;
            '>
                <div style='display:flex;align-items:center;gap:14px;flex:1;'>
                    <span style='
                        background:#FFD700;
                        color:#000;
                        border-radius:50%;
                        width:28px;height:28px;
                        display:flex;align-items:center;justify-content:center;
                        font-size:12px;flex-shrink:0;
                        font-weight:bold;
                    '>{i}</span>
                    <span>{filename}</span>
                </div>
                <span style='
                    color:#FFD700;
                    font-weight:600;
                    font-size:14px;
                    flex-shrink:0;
                '>Score: {score:.4f}</span>
            </div>"""
            for i, (filename, score, doc_id) in enumerate(results, 1)
        )
        
        header = f"<p style='color:#FFD700;margin-bottom:12px'>{len(results)} result(s)</p>"
        return header + rows
    except Exception as ex:
        return f"<p style='color:#FF6B6B'>Error: {ex}</p>"

CSS = """
body, .gradio-container {
    background: #0d0d0d !important;
    font-family: sans-serif;
}
#title {
    text-align: center;
    color: #FFD700;
    font-size: 2rem;
    font-weight: 700;
    margin-bottom: 4px;
}
#subtitle {
    text-align: center;
    color: #FFC107;
    font-size: 1rem;
    margin-bottom: 28px;
}
#search-box textarea {
    background: #1a1a1a !important;
    color: #FFD700 !important;
    border: 2px solid #FFD700 !important;
    border-radius: 10px !important;
    font-size: 15px !important;
}
#search-box textarea:focus {
    border-color: #FFC107 !important;
    box-shadow: 0 0 5px rgba(255, 215, 0, 0.3) !important;
}
#search-btn {
    background: #FFD700 !important;
    color: #000 !important;
    border-radius: 10px !important;
    font-size: 15px !important;
    border: none !important;
    font-weight: 600 !important;
}
#search-btn:hover {
    background: #FFC107 !important;
}
#results {
    background: transparent !important;
    border: none !important;
}
"""

threading.Thread(target=load_index, daemon=True).start()

with gr.Blocks(css=CSS, title="IR System - VSM") as demo:
    gr.HTML("<div id='title'>Information Retrieval System</div>")
    gr.HTML("<div id='subtitle'>Vector Space Model (VSM) with TF-IDF · Uzair Haroon (23K-3033)</div>")

    with gr.Row():
        search_input = gr.Textbox(
            placeholder="Enter your query (e.g., Trump speeches, healthcare policy, economic reform)",
            show_label=False,
            elem_id="search-box",
            scale=5,
        )
        search_btn = gr.Button("Search", elem_id="search-btn", scale=1)

    output = gr.HTML(elem_id="results")

    def on_search(query_text):
        if not loaded.is_set():
            return "<p style='color:#FFD700'>⏳ Index still loading, please wait a moment...</p>"
        
        return run_query(query_text)

    search_btn.click(
        fn=on_search,
        inputs=[search_input],
        outputs=output
    )
    search_input.submit(
        fn=on_search,
        inputs=[search_input],
        outputs=output
    )

demo.launch(share=False)

if __name__ == "__main__":
    demo.launch()