import re
from model import (
    load_documents,
    build_tfidf_vectors,
    execute_vsm_query,
)

def test_with_sample_queries():
    """Test with expected vs actual results comparison"""
    print("\n" + "="*70)
    print("TEST 6: Expected vs Actual Comparison")
    print("="*70)
    
    docs, filenames = load_documents()
    tfidf_vectors, vocabulary, df, idf = build_tfidf_vectors(docs)
    
    # Expected results (your provided sets)
    expected_results = {
        "massive inflow of refugees": {'32','50','49','47','46','29','48','54','41','40','30','39','12','52','37','44','31','38','20'},
        "pakistan afghanistan": {'3','22','16','17','4','1'},
        "Hillary Clinton": {'4','12','36','42','33','20','29','35','16','22','47','34','14','21','45','46','41','11','3','51','53','40','37','17','48','39','5','28','10','18','54','44','25','43','49','24','30','32','8','50','9','26','7','19','52','31','27','6','2','38','1','55'},
        "personnel policies": {'5','18','11','25','10','22','29','27','17'},
        "united plane": {'38','1','25','41','48','29','3','17','49','20','4','52','13','39','46','22','40','36','28','12','45','26','2','51','50','19','24','5','47','31','35','21','37','55','9','33','44','54','34','7','32','43','30','16','27','18','11','10','8'},
        "develop solutions": {'38','23','2','17','32','18','51','16','39','35','21','27','33','20','24','5','3','9','40','52','30'},
        "developments praised": {'36','44','8'},
        "muslims": {'4','3'},
        "American Energy Revolution": {'13','28','35','33','51','27','12','36','34','14','21','29','31','30','25','32','26','24','11','54','49','16','46','48','10','18','4','50','42','5','23','47','20','43','37','39','41','45','2','22','3','40','7','17','52','44','53','19','9','55','1','15','8'},
        "Future of new America": {'51','14','35','26','13','50','33','4','12','31','20','32','29','34','41','27','46','30','40','25','17','42','16','24','54','2','43','21','7','18','52','49','5','47','45','10','36','38','44','11','3','39','22','9','48','37','23','15','1','19','55','6','8'},
        "Hillary clinton is the worst looser": {'4','12','36','42','33','20','29','35','16','22','47','34','14','21','45','46','41','11','3','51','53','40','37','17','48','39','5','28','10','18','54','44','25','43','49','24','30','32','8','50','9','26','7','19','52','31','27','6','2','38','1','55'},
        "no patience for injustice": {'11','22','16','7','15'},
        "Global interests": {'10','16','27','42','21','11','25','22','47','41','48','54','18','40','24','39','8'},
        "pakistan afghanistan aid": {'3','22','42','29','41','16','40','39','17','4','1'},
        "biggest plane wanted hour": {'52','1','19'},
        "near architect box": {'54','23','18','24','39','43','51','4','9','17','11'},
        "peaceful change": {'14','10','4','30','3','11','20','16','50','52','48','17','7','2','22','29','13','53','41','46','32','21','39','25','33','54','42','5','36','31','43','51','49','23','47','35','37','12','45','8'}
    }
    
    for query, expected_set in expected_results.items():
        results = execute_vsm_query(query, tfidf_vectors, vocabulary, idf, filenames, alpha=0.005)
        
        # Convert actual results to set of doc IDs (string)
        actual_set = set(re.search(r'\d+', fname).group() for fname, _, _ in results)

        
        missing = expected_set - actual_set
        extra = actual_set - expected_set
        correct = expected_set & actual_set
        
        print("\n" + "-"*60)
        print(f"Query: '{query}'")
        print(f"Expected: {len(expected_set)}, Actual: {len(actual_set)}")
        
        print(f"✓ Correct ({len(correct)}): {sorted(correct)}")
        
        if missing:
            print(f"❌ Missing ({len(missing)}): {sorted(missing)}")
        else:
            print("❌ Missing: None")
        
        if extra:
            print(f"⚠️ Extra ({len(extra)}): {sorted(extra)}")
        else:
            print("⚠️ Extra: None")
    
    return True

test_with_sample_queries()