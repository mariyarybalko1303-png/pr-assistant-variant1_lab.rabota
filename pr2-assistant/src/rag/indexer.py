import os
import re
import yaml
import json

KB_DIR = "kb"
CACHE_DIR = "kb_cache"

def parse_markdown_file(filepath: str):
    filename = os.path.basename(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    if not text.startswith("---"):
        return []

    parts = text.split("---", 2)
    if len(parts) < 3:
        return []

    try:
        meta = yaml.safe_load(parts[1]) or {}
    except Exception:
        meta = {}

    title = meta.get("title", "No Title")
    category = meta.get("category", "general")
    date = str(meta.get("date", "2026-01-01"))
    base_audience = meta.get("audience", "customer")
    body = parts[2].strip()

    chunks = []
    chunk_idx = 0

    # 1. Пошук та виділення блоків operator
    pattern = re.compile(r"\[operator\](.*?)\[/operator\]", re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(body)

    for op_text in matches:
        clean_op = op_text.strip()
        if clean_op:
            chunks.append({
                "chunk_id": f"{filename}#op_{chunk_idx}",
                "title": f"{title} (Operator Internal)",
                "category": category,
                "date": date,
                "audience": "operator",
                "content": clean_op,
                "source_file": filename
            })
            chunk_idx += 1

    # 2. Повне видалення блоків оператора з публічного тексту
    public_body = pattern.sub("", body).strip()

    # 3. Публічні чанки
    sections = re.split(r"(?=\n#+ )", public_body)
    for sec in sections:
        clean_sec = sec.strip()
        if clean_sec:
            chunks.append({
                "chunk_id": f"{filename}#{chunk_idx}",
                "title": title,
                "category": category,
                "date": date,
                "audience": base_audience,
                "content": clean_sec,
                "source_file": filename
            })
            chunk_idx += 1

    return chunks

def build_index():
    os.makedirs(CACHE_DIR, exist_ok=True)
    all_chunks = []

    for fname in os.listdir(KB_DIR):
        if fname.endswith(".md"):
            all_chunks.extend(parse_markdown_file(os.path.join(KB_DIR, fname)))

    cache_file = os.path.join(CACHE_DIR, "chunks.json")
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Індекс оновлено! Всього чанків: {len(all_chunks)}")
    for c in all_chunks:
        print(f" - [{c['chunk_id']}] ({c['audience']}): {c['title']}")

if __name__ == "__main__":
    build_index()
