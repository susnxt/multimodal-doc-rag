import os
import glob
import json
import psycopg2
from dotenv import load_dotenv

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
load_dotenv()

img = sorted(glob.glob("data/raw_docs/*.png"))[0]
print("1. Testing image:", img, flush=True)

from paddleocr import PaddleOCR

# Use mobile detection model so it uses minimal RAM and runs fast on CPU
ocr = PaddleOCR(
    lang="en",
    enable_mkldnn=False,
    text_detection_model_name="PP-OCRv5_mobile_det",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)
print("2. OCR model loaded, reading image...", flush=True)

res = ocr.predict(img)
text = " ".join(res[0]["rec_texts"])
print("3. Extracted text preview:", text[:100], flush=True)

# Free OCR memory before loading the embedding model
del ocr

from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
emb = embed_model.encode([text], normalize_embeddings=True)[0].tolist()
print("4. Generated embedding of length:", len(emb), flush=True)

conn = psycopg2.connect(os.getenv("NEON_DATABASE_URL"))
cur = conn.cursor()
cur.execute(
    "INSERT INTO documents (filename, doc_type, extracted_entities) VALUES (%s, %s, %s) RETURNING doc_id;",
    (os.path.basename(img), "test", json.dumps({"char_count": len(text)})),
)
doc_id = cur.fetchone()[0]

cur.execute(
    "INSERT INTO document_chunks (doc_id, page_num, chunk_text, embedding) VALUES (%s, %s, %s, %s);",
    (doc_id, 1, text, str(emb)),
)
conn.commit()
cur.close()
conn.close()
print("5. SUCCESS! Saved to Neon with doc_id:", doc_id, flush=True)