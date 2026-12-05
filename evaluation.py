def recall_at_k(retrieved_ids: list[int], relevant_ids: list[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be > 0")
    if not relevant_ids:
        raise ValueError("no relevant ids were found")

    relevant_ids = set(relevant_ids)
    retrieved_ids = set(retrieved_ids[:k])
    overlap = retrieved_ids & relevant_ids

    return len(overlap) / len(relevant_ids)

def reciprocal_rank(retrieved_ids: list[int], relevant_ids: list[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be > 0")
    if not relevant_ids:
        raise ValueError("no relevant ids were found")
    
    relevant_ids = set(relevant_ids)
    
    for ind, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant_ids:
            return 1 / ind

    return 0

def hit_at_k(retrieved_ids: list[int], relevant_ids: list[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be > 0")
    if not relevant_ids:
        raise ValueError("no relevant ids were found")
    
    if set(retrieved_ids[:k]) & set(relevant_ids):
        return 1
    
    return 0

def normalize_text(text: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFKC", text).lower()
    text = " ".join(text.split())

    return text

def evaluate(test_cases: list[dict], k: int = 3) -> dict:
    if not test_cases:
        raise ValueError("test_cases empty")

    n = len(test_cases)
    recalls = 0
    rrs = 0
    hits = 0
    
    for case in test_cases:
        recalls += (recall_at_k(case["retrieved_pages"], case["relevant_pages"], k))
        rrs += (reciprocal_rank(case["retrieved_pages"], case["relevant_pages"], k))
        hits += (hit_at_k(case["retrieved_pages"], case["relevant_pages"], k))
    
    return {f"mean_recall_at_{k}": recalls / n, f"mrr@{k}": rrs / n, f"hit_rate@{k}": hits / n}

def build_test_cases(ground_truth: list[dict], retrieval_results: list[dict]) -> list[dict]:
    ground_truth_dict = {case["question"]: case for case in ground_truth}
    test_cases = []
    
    for result in retrieval_results:
        truth = ground_truth_dict[result["question"]]
        
        if truth["answer_status"] != "full":
            continue
        
        relevant_pages = truth["relevant_pages"]
        retrieved_pages = [chunk["page"] for chunk in result["retrieved_chunks"]]
        
        test_cases.append({
            "question": result["question"],
            "retrieved_pages": retrieved_pages,
            "relevant_pages": relevant_pages
        })

    return test_cases

def contains_evidence(chunk_text: str, evidence: str) -> bool:
    chunk_text = normalize_text(chunk_text)
    evidence = normalize_text(evidence)

    if evidence not in chunk_text or (not evidence):
        return False

    return True

def evidence_recall_at_k(retrieved_chunks: list[dict], evidences: list[str], k: int) -> float:
    if k <= 0:
            raise ValueError("k must be > 0")
    if not evidences:
        raise ValueError("evidences must not be empty")
    
    recall_k = 0
    n = len(evidences)
    
    for evidence in evidences:
        if any(contains_evidence(chunk["text"], evidence) for chunk in retrieved_chunks[:k]):
            recall_k += 1

    return recall_k / n

def evidence_reciprocal_rank(retrieved_chunks: list[dict], evidences: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be > 0")
    if not evidences:
        raise ValueError("evidences must not be empty")

    for pos, chunk in enumerate(retrieved_chunks[:k], start=1):
        if any(contains_evidence(chunk["text"], evidence) for evidence in evidences):
            return 1 / pos

    return 0

def evidence_hit_at_k(retrieved_chunks: list[dict], evidences: list[str], k: int) -> float:
    return float(evidence_reciprocal_rank(retrieved_chunks, evidences, k) > 0)

def evaluate_evidence(test_cases: list[dict], k: int = 5) -> dict:
    if not test_cases:
        raise ValueError("test_cases empty")

    n = len(test_cases)
    recalls = 0
    rrs = 0
    hits = 0
    
    for case in test_cases:
        recalls += evidence_recall_at_k(case["retrieved_chunks"], case["evidences"], k)
        rr = evidence_reciprocal_rank(case["retrieved_chunks"], case["evidences"], k)
        rrs += rr
        hits += int(rr > 0)
    
    return {f"evidence_recall@{k}": recalls / n, f"evidence_mrr@{k}": rrs / n, f"evidence_hit_rate@{k}": hits / n}

if __name__ == "__main__":
    import json

    with open("evaluation_jsons/ground_truth.json", "r", encoding="utf-8") as f:
        ground_truth = json.load(f)
    with open("evaluation_jsons/evaluation_e5_hybrid_block_overlap50_bge.json", "r", encoding="utf-8") as f:
        bge_retrieval_results = json.load(f)
    with open("evaluation_jsons/evaluation_e5_hybrid_block_overlap50.json", "r", encoding="utf-8") as f:
        no_bge_retrieval_results = json.load(f)
        
    
    test_cases_bge = build_test_cases(ground_truth, bge_retrieval_results)
    test_cases_no_bge = build_test_cases(ground_truth, no_bge_retrieval_results)

    assert {c["question"] for c in test_cases_bge} == {
        c["question"] for c in test_cases_no_bge
    }

    print("Test cases:", len(test_cases_bge))
    
    for k in [1, 3, 5]:
        print(f"k = {k}")
        print("Hybrid:", evaluate(test_cases_no_bge, k))
        print("Hybrid + BGE:", evaluate(test_cases_bge, k))

    text = "  Visual\n  Information\tClassiﬁcation  "
    print(normalize_text(text))
    chunk_text = "Document layout analysis includes two main subtasks: visual analysis and semantic analysis."

    evidence = "Visual analysis and\nsemantic analysis"

    print(contains_evidence(chunk_text, evidence))