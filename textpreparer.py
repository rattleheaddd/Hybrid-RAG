import pymupdf
import unicodedata
import re
import pysbd
from lingua import LanguageDetectorBuilder

class TextPreparer:
    def __init__(self, tokenizer, chunk_size: int = 256, overlap_size: int = 50):
        if chunk_size <= 0: 
            raise ValueError("chunk size must be > 0")
        if overlap_size >= chunk_size or overlap_size < 0: 
            raise ValueError("overlap must be < chunk_size and >= 0")
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.language_detector = LanguageDetectorBuilder.from_all_languages().build()

    def detect_language(self, blocks: list[dict]) -> str:
        text = " ".join(block["text"] for block in blocks)
        language = self.language_detector.detect_language_of(text[:5000])

        if language is None:
            raise ValueError("Could not detect document language")

        return language.iso_code_639_1.name.lower()

    def is_heading(self, block: dict, len_block_tokens: int) -> bool:
        if len_block_tokens <= 30:
            if re.match(r"^\d+(?:\.\d+)*\s+", block["text"]):
                if block["text"].isupper():
                    return True

        return False

    def get_heading_level(self, block: dict, len_block_tokens: int) -> int | None:
        if not self.is_heading(block, len_block_tokens):
            return None
        match = re.match(r"^(\d+(?:\.\d+)*)\s+", block["text"]) # ищем номер раздела (например 5.1)
        return match.group(1).count(".") + 1

    def clean_text(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"-[ \t]*\n[ \t]*", "", text)     # убираем '-\n' и пробелы с обеих сторон
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)    # убираем пробелы вокруг '\n'
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)    # заменяем '\n' на пробелы
        text = re.sub(r"[^\S\n]+", " ", text)           # убираем лишние пробелы, оставляя только один

        return text.strip()
    
    def extract_blocks(self, pdf_path):
        with pymupdf.open(pdf_path) as doc:            
            results = []
            for page in doc:
                blocks = page.get_text("blocks")
                for block in blocks:
                    if block[6] != 0:
                        continue
                    text = self.clean_text(block[4])
                    if not text:
                        continue
                    results.append({
                        "page": page.number + 1,
                        "text": text,
                        "bbox": block[:4]
                    })

            return results

    def get_overlap_text(self, segmenter, chunk: dict) -> str:
        if self.overlap_size == 0:
            return ""
        section = chunk["section"]
        body = chunk["text"].removeprefix(f"{section}\n\n") if section else chunk["text"]
        sentences = segmenter.segment(body)
        overlap_sentences = []
        
        for sentence in sentences[::-1]:
            candidate_sentences = [sentence.strip()] + overlap_sentences
            candidate = " ".join(candidate_sentences)
            if len(self.tokenizer.encode(candidate, add_special_tokens=False)) <= self.overlap_size:
                overlap_sentences = candidate_sentences
            else:
                break
        if overlap_sentences:
            overlap_text = " ".join(overlap_sentences)
        else:
            token_ids = self.tokenizer.encode(body, add_special_tokens=False)
            tail = token_ids[-self.overlap_size:]
            while tail:
                overlap_text = self.tokenizer.decode(tail)
                if len(self.tokenizer.encode(overlap_text, add_special_tokens=False)) <= self.overlap_size:
                    return overlap_text
                tail = tail[1:]

            return ""
        
        return overlap_text

    def add_overlap(self, segmenter, chunks: list[dict]) -> list[dict]:
        results = []

        for i, chunk in enumerate(chunks):
            if i == 0:
                results.append(chunk.copy())
                continue
            previous = chunks[i - 1]
            if previous["page"] == chunk["page"] and (previous["section_path"] == chunk["section_path"]):
                overlap_text = self.get_overlap_text(segmenter, previous)
                section = chunk["section"]
                body = chunk["text"].removeprefix(f"{section}\n\n") if section else chunk["text"]
                parts = []
                if section:
                    parts.append(section)
                if overlap_text:
                    parts.append(overlap_text)
                parts.append(body)
                text = "\n\n".join(parts)
                actual_tokens = len(
                    self.tokenizer.encode(
                        text,
                        add_special_tokens=False
                    )
                )

                if actual_tokens > self.chunk_size:
                    # Keep the complete body if re-tokenization expands the overlap.
                    text = chunk["text"]
                results.append({
                    "page": chunk["page"],
                    "section": section,
                    "section_path": chunk["section_path"].copy(),
                    "text": text
                })
            else:
                results.append(chunk.copy())

        for chunk in results:
            if len(self.tokenizer.encode(chunk["text"], add_special_tokens=False)) > self.chunk_size:
                raise ValueError(f"Base chunk exceeds token limit on page {chunk['page']}")
        return results

    def split_long_block(self, segmenter, block: dict, section_path: list[str]) -> list[dict]:

        def add_to_results(results, current_block, section_path):
            section = section_path[-1] if section_path else None
            text = " ".join(current_block)
            if section:
                text = f"{section}\n\n{text}"

            results.append({
                "page": block["page"],
                "section": section,
                "section_path": section_path.copy(),
                "text": text
            })

        sentences = segmenter.segment(block["text"])
        results = []
        current_block = []
        count_tokens = 0
        section = section_path[-1] if section_path else None
        len_section_path = (len(self.tokenizer.encode(f"{section}\n\n", add_special_tokens=False)) if section else 0)
        text_budget = self.chunk_size - len_section_path - self.overlap_size
        if text_budget <= 0:
            raise ValueError("No token budget for text")
            
        for sentence in sentences:
            token_ids = self.tokenizer.encode(sentence, add_special_tokens=False)
            len_sentence = len(token_ids)
            if len_sentence > text_budget:
                if current_block:
                    add_to_results(results, current_block, section_path)
                    current_block = []
                    count_tokens = 0
                for i in range(0, len_sentence, text_budget):
                    part_ids = token_ids[i : i + text_budget]
                    part_text = self.tokenizer.decode(part_ids)
                    add_to_results(results, [part_text], section_path)
            else:
                if count_tokens + len_sentence > text_budget:
                    add_to_results(results, current_block, section_path)
                    current_block = [sentence]
                    count_tokens = len_sentence
                else:
                    current_block.append(sentence)
                    count_tokens += len_sentence
        if current_block:
            add_to_results(results, current_block, section_path)

        return results

    def chunk_blocks(self, segmenter, blocks: list[dict]) -> list[dict]:
        
        def add_to_results(results: list[dict], current_blocks: list[dict], section_path):
            text = "\n\n".join(current_block["text"] for current_block in current_blocks)
            section = section_path[-1] if section_path else None
            if section:
                text = f"{section}\n\n{text}"
            
            results.append({
                "page": current_blocks[0]["page"],
                "section": section,
                "section_path": section_path.copy(),
                "text": text
            })
        
        results = []
        current_blocks = []
        section_path = []
        len_tokens = 0
        
        for block in blocks:
            section = section_path[-1] if section_path else None
            len_section_path = (len(self.tokenizer.encode(f"{section}\n\n", add_special_tokens=False)) if section else 0)
            text_budget = self.chunk_size - len_section_path - self.overlap_size
            if text_budget <= 0:
                raise ValueError("No token budget for text")
            len_block_tokens = len(self.tokenizer.encode(block["text"], add_special_tokens=False))
            if self.is_heading(block, len_block_tokens):    # обработка случая когда блок это заголовок
                if current_blocks:
                    add_to_results(results, current_blocks, section_path)
                    current_blocks = []
                    len_tokens = 0
                level = self.get_heading_level(block, len_block_tokens)
                section_path = section_path[:level - 1] + [block["text"]]
                continue
            if len_block_tokens > text_budget:
                if current_blocks:
                    add_to_results(results, current_blocks, section_path)
                    current_blocks = []
                    len_tokens = 0
                block_results = self.split_long_block(segmenter, block, section_path)
                results.extend(block_results)
                continue
            if current_blocks and (block["page"] != current_blocks[0]["page"]):
                add_to_results(results, current_blocks, section_path)
                current_blocks = []
                len_tokens = len_block_tokens
            else:
                len_tokens += len_block_tokens
            if len_tokens <= text_budget:
                current_blocks.append(block)
            else:
                if current_blocks:
                    add_to_results(results, current_blocks, section_path)
                current_blocks = []
                len_tokens = len_block_tokens
                current_blocks.append(block)
        if current_blocks:
            add_to_results(results, current_blocks, section_path)

        return results

    def prepare(self, pdf_path: str) -> list[dict]:
        blocks = self.extract_blocks(pdf_path)
        language = self.detect_language(blocks)
        try:
            segmenter = pysbd.Segmenter(language, clean=False)
        except ValueError as e:
            raise ValueError(f"Unsupported language: {language}") from e
        chunks = self.chunk_blocks(segmenter, blocks)
        chunks = self.add_overlap(segmenter, chunks)

        return chunks   

if __name__ == "__main__":
    from transformers import AutoTokenizer
    import json
    from evaluation import build_test_cases, analyze_retrieval_errors

    tokenizer = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small", local_files_only=True)
    prep = TextPreparer(tokenizer=tokenizer, chunk_size=256, overlap_size=50)
    chunks = prep.prepare("docs/document.pdf")

    with open("evaluation_jsons/ground_truth.json", "r", encoding="utf-8") as f:
        ground_truth = json.load(f)
    with open("evaluation_jsons/evaluation_e5_hybrid_block_overlap50_bge.json", "r", encoding="utf-8") as f:
        bge_retrieval_results = json.load(f)
    with open("evaluation_jsons/evaluation_e5_hybrid_block_overlap50.json", "r", encoding="utf-8") as f:
        no_bge_retrieval_results = json.load(f)
        
    test_cases_bge = build_test_cases(ground_truth, bge_retrieval_results)
    test_cases_no_bge = build_test_cases(ground_truth, no_bge_retrieval_results)

    from collections import Counter

    errors = analyze_retrieval_errors(
        test_cases_bge,
        no_bge_retrieval_results,
        chunks,
        k=5
    )

    print("Total errors:", len(errors))
    print(Counter(error["error_type"] for error in errors))