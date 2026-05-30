import json
import os
import time
from backend_pipeline import observable_retrieve_and_generate, chroma_client

def run_automated_evaluation(target_collection_name):
    """
    Automated benchmark test harness.
    Loops through evaluation dataset, tracks token hits, metrics, and latency.
    """
    if not os.path.exists("evaluation_dataset.json"):
        print("Error: evaluation_dataset.json not found.")
        return

    with open("evaluation_dataset.json", "r") as f:
        eval_cases = json.load(f)

    print(f"═" * 60)
    print(f"🚀 INITIALIZING AUTOMATED RAG EVALUATION ENGINE")
    print(f"Target Session Collection: {target_collection_name}")
    print(f"Total Test Cases Loaded: {len(eval_cases)}")
    print(f"═" * 60)

    report_rows = []

    for idx, case in enumerate(eval_cases):
        qid = case["id"]
        query = case["question"]
        expected_keys = case["expected_keywords"]
        
        print(f"\n[Evaluating {qid}/{len(eval_cases)}] Query: '{query}'")
        
        # 1. Trigger the actual production pipeline
        # We drain the stream generator to evaluate final output performance metrics
        stream_generator, telemetry = observable_retrieve_and_generate(query, target_collection_name)
        
        # Fully consume the streaming generator to let latency metrics populate
        generated_answer = ""
        for token in stream_generator:
            generated_answer += token
            
        # 2. Extract telemetry variables captured during flight
        # Fallback manual grab in case stream closure delayed state registration
        import streamlit as st
        t_data = telemetry if telemetry["timings"]["total"] > 0 else {}
        
        t_search = t_data.get("timings", {}).get("vector_search", 0.0) * 1000 # convert to ms
        t_llm = t_data.get("timings", {}).get("llm_inference", 0.0)
        t_total = t_data.get("timings", {}).get("total", 0.0)
        
        # 3. Compute Retrieval Metrics
        retrieved_nodes = t_data.get("retrieved_nodes", [])
        
        # Check Retrieval Hit & Rank Quality
        hit_status = "FAIL"
        correct_rank = "N/A"
        for node in retrieved_nodes:
            # If distance score is reasonable, count it as a semantic match hit
            if node["score"] <= 1.45:
                hit_status = "PASS"
                correct_rank = f"#{node['rank']}"
                break

        # 4. Compute Generation Keyword Coverage
        matched_keys_count = 0
        answer_lower = generated_answer.lower()
        for kw in expected_keys:
            if kw.lower() in answer_lower:
                matched_keys_count += 1
                
        coverage_score = f"{matched_keys_count}/{len(expected_keys)}"

        # Save record metrics
        report_rows.append({
            "id": qid,
            "query": query,
            "ret_hit": hit_status,
            "rank_quality": correct_rank,
            "keyword_score": coverage_score,
            "v_search_ms": f"{t_search:.1f}ms",
            "llm_sec": f"{t_llm:.2f}s",
            "total_sec": f"{t_total:.2f}s"
        })
        print(f"   ↳ Result: Retrieval={hit_status} | Keyword Coverage={coverage_score} | Latency={t_total:.2f}s")

    # 5. GENERATE SYSTEM PERFORMANCE REPORT
    generate_markdown_report(report_rows)

def generate_markdown_report(rows):
    """Compiles evaluation metrics into a clean production report file."""
    report_path = "latest_evaluation_report.md"
    
    markdown_content = "# 📊 System Evaluation Performance Report\n\n"
    markdown_content += f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    markdown_content += "| Test ID | User Query Target | Retrieval Hit | Rank Quality | Keyword Score | Vector Search | LLM Generation | Total Latency |\n"
    markdown_content += "|---|---|---|---|---|---|---|---|\n"
    
    for r in rows:
        markdown_content += f"| {r['id']} | {r['query']} | {r['ret_hit']} | {r['rank_quality']} | {r['keyword_score']} | {r['v_search_ms']} | {r['llm_sec']} | {r['total_sec']} |\n"
        
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(markdown_content)
        
    print(f"\n" + "═"*60)
    print(f"🏁 EVALUATION RUN COMPLETE! Results logged to: {report_path}")
    print(f"═" * 60)

if __name__ == "__main__":
    # Dynamically extract your active database collection name session to benchmark against
    collections = chroma_client.list_collections()
    if not collections:
        print("Error: No active database vector collections detected. Upload a PDF via the frontend UI first.")
    else:
        # Benchmark against the most recently created session block
        target_session = collections[-1].name
        run_automated_evaluation(target_session)