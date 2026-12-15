import os

import fitz
from PyQt5.QtGui import QImage

from config import DOCS_DIR


def list_pdfs(query=""):
    os.makedirs(DOCS_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf"))
    if query:
        files = [f for f in files if query.lower() in f.lower()]
    return files


def open_pdf(filename):
    return fitz.open(os.path.join(DOCS_DIR, filename))


def render_page(doc, page_index, zoom=1.0):
    """PDF 페이지를 QImage로 렌더링"""
    page = doc[page_index]
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    fmt = QImage.Format_RGBA8888 if pix.n == 4 else QImage.Format_RGB888
    image = QImage(pix.samples, pix.width, pix.height, pix.stride, fmt)
    return image.copy()  # pix의 내부 버퍼가 해제된 뒤에도 안전하도록 복사
