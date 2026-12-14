import os
import sys
import re
import json
import time
import glob
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

load_dotenv()
NEON_URL = os.getenv("NEON_DATABASE_URL")


def extract_basic_entities(text: str) -> dict:
    """Extracts dates, dollar amounts, and emails into structured SQL JSONB metadata."""
    dates = re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text)
    amounts = re.findall(r"\$\s?\d+(?:,\d{3})*(?:\.\d{2})?", text)
    emails = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", text)
    return {
        "dates_found": list(set(dates))[:5],
        "monetary_amounts": list(set(amounts))[:5],
        "emails": list(set(emails))[:5],
        "char_count": len(text),
    }


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 25) -> list[str]:
    """Splits long OCR text into overlapping word chunks so context is preserved."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
    return chunks


def main():
    image_paths = sorted(os.path.abspath(p) for p in glob.glob("data/raw_docs/*.png"))
    if not image_paths:
        print("No images found in data/raw_docs/.")
        return

    print(f"Starting batch ingestion for {len(image_paths)} documents...", flush=True)
    start_time = time.time()

    # Step 1: Run lightweight mobile OCR directly (exact working setup from test_one.py)
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        lang="en",
        enable_mkldnn=False,
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="en_PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    records = []
    for idx, img_path in enumerate(image_paths, start=1):
        filename = os.path.basename(img_path)
        try:
            ocr_output = ocr.predict(img_path)
            lines = []
            for res in ocr_output:
                rec_texts = (
                    res.get("rec_texts", [])
                    if isinstance(res, dict)
                    else getattr(res, "rec_texts", [])
                )
                lines.extend(rec_texts)

            full_text = "\n".join(lines).strip()
            if full_text:
                records.append((filename, full_text, len(full_text)))
                print(f"[{idx}/{len(image_paths)}] OCR OK: {filename} ({len(full_text)} chars)", flush=True)
            else:
                print(f"[{idx}/{len(image_paths)}] SKIPPED (no text): {filename}", flush=True)
        except Exception as e:
            print(f"[{idx}/{len(image_paths)}] OCR ERROR on {filename}: {e}", flush=True)

    # Free OCR memory before starting Spark & PyTorch
    del ocr

    if not records:
        print("No text extracted from any document.")
        return

    # Step 2: Structure and validate the extracted corpus with a PySpark DataFrame
    spark = (
        SparkSession.builder.appName("DistributedMultimodalOCR")
        .master("local[1]")
        .config("spark.driver.memory", "1g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    schema = StructType([
        StructField("filename", StringType(), False),
        StructField("full_text", StringType(), False),
        StructField("char_count", IntegerType(), False),
    ])
    df = spark.createDataFrame(records, schema=schema).filter("char_count > 10")
    valid_rows = [(row.filename, row.full_text) for row in df.collect()]
    spark.stop()

    # Step 3: Generate embeddings and batch-insert into Neon PostgreSQL
    from sentence_transformers import SentenceTransformer

    embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    conn = psycopg2.connect(NEON_URL)
    cur = conn.cursor()

    cur.execute("TRUNCATE TABLE documents RESTART IDENTITY CASCADE;")
    conn.commit()

    success_count = 0
    total_chunks = 0

    for filename, full_text in valid_rows:
        try:
            entities = extract_basic_entities(full_text)
            cur.execute(
                """
                INSERT INTO documents (filename, doc_type, extracted_entities)
                VALUES (%s, %s, %s)
                RETURNING doc_id;
                """,
                (filename, "scanned_document", json.dumps(entities)),
            )
            doc_id = cur.fetchone()[0]

            chunks = chunk_text(full_text, chunk_size=120, overlap=25)
            embeddings = embed_model.encode(chunks, normalize_embeddings=True).tolist()

            rows = [
                (doc_id, 1, chunk_str, str(emb))
                for chunk_str, emb in zip(chunks, embeddings)
            ]
            execute_values(
                cur,
                """
                INSERT INTO document_chunks (doc_id, page_num, chunk_text, embedding)
                VALUES %s;
                """,
                rows,
            )
            conn.commit()
            success_count += 1
            total_chunks += len(chunks)
            print(f"[SAVED] {filename} ({len(chunks)} chunks)", flush=True)
        except Exception as e:
            conn.rollback()
            print(f"[DB ERROR] {filename}: {e}", flush=True)

    cur.close()
    conn.close()

    elapsed = time.time() - start_time
    docs_per_min = (success_count / elapsed) * 60 if elapsed > 0 else 0
    print(
        f"\nDONE! Processed {success_count}/{len(image_paths)} docs "
        f"({total_chunks} chunks) in {elapsed:.1f}s ({docs_per_min:.1f} docs/min)"
    )


if __name__ == "__main__":
    main()