from src.agent.graph import graph

question = "How does RLHF compare to Constitutional AI for reducing toxicity in LLMs?"

result = graph.invoke({"original_query": question, "subquestions": [], "current_hop": 0,
                       "hop_answers": [], "final_answer": None, "citations": []})

print("\n" + "="*60)
print("FINAL ANSWER")
print("="*60)
print(result["final_answer"])
print("\nCITATIONS:")
for c in result["citations"]:
    print(f"  [{c['idx']}] {c['title']} — arxiv:{c['arxiv_id']}")
print(f"\nHops used: {len(result['hop_answers'])}")
