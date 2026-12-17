# -*- coding: utf-8 -*-
"""
文档加载模块
支持：普通PDF（pypdf）、扫描件PDF（PaddleOCR）、表格提取（pdfplumber）、
      Word（python-docx）、TXT（多编码兼容）
"""
import os
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """文档数据结构"""
    text: str
    metadata: Dict = field(default_factory=dict)
    is_scanned: bool = False
    tables: List[List[List[str]]] = field(default_factory=list)


class DocumentLoader:
    """统一文档加载器，自动识别文档类型并选择最佳解析策略"""

    def __init__(self, ocr_lang: str = "ch", ocr_conf_threshold: float = 0.7):
        self.ocr_lang = ocr_lang
        self.ocr_conf_threshold = ocr_conf_threshold
        self._ocr = None
        self._ocr_available = None

    def _get_ocr(self):
        """懒加载 PaddleOCR，避免未安装时导入失败"""
        if self._ocr is not None:
            return self._ocr
        if self._ocr_available is False:
            return None
        try:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(use_angle_cls=True, lang=self.ocr_lang, show_log=False)
            self._ocr_available = True
            logger.info("PaddleOCR 初始化成功")
        except ImportError:
            logger.warning("PaddleOCR 未安装，扫描件将无法识别。pip install paddleocr paddlepaddle")
            self._ocr_available = False
        return self._ocr

    def load(self, file_path: str) -> Document:
        """加载单个文档，自动根据扩展名选择解析器"""
        ext = os.path.splitext(file_path)[1].lower()
        filename = os.path.basename(file_path)

        if ext == ".pdf":
            doc = self._load_pdf(file_path)
        elif ext in (".docx", ".doc"):
            doc = self._load_word(file_path)
        elif ext == ".txt":
            doc = self._load_txt(file_path)
        elif ext in (".md", ".markdown"):
            doc = self._load_txt(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

        doc.metadata["source"] = filename
        doc.metadata["file_path"] = file_path
        return doc

    def load_directory(self, dir_path: str) -> List[Document]:
        """批量加载目录下所有支持的文档"""
        docs = []
        supported = (".pdf", ".docx", ".doc", ".txt", ".md")
        for root, _, files in os.walk(dir_path):
            for f in files:
                if f.lower().endswith(supported):
                    fp = os.path.join(root, f)
                    try:
                        docs.append(self.load(fp))
                        logger.info(f"已加载: {f}")
                    except Exception as e:
                        logger.error(f"加载失败 {f}: {e}")
        return docs

    # ----------------------------------------------------------------
    # PDF 解析：先尝试文本提取，若文本量过少则判定为扫描件，走 OCR
    # ----------------------------------------------------------------
    def _load_pdf(self, file_path: str) -> Document:
        text_parts = []
        tables = []
        page_count = 0

        # 1. pypdf 提取文本
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            page_count = len(reader.pages)
            for page in reader.pages:
                t = page.extract_text() or ""
                text_parts.append(t)
        except ImportError:
            logger.warning("pypdf 未安装，尝试 pdfplumber")

        raw_text = "\n".join(text_parts).strip()
        # 判定扫描件：平均每页文本少于 50 个字符
        is_scanned = (page_count > 0 and len(raw_text) / page_count < 50)

        # 2. 扫描件走 OCR
        if is_scanned:
            ocr_text = self._ocr_pdf(file_path, page_count)
            if ocr_text:
                raw_text = ocr_text
            else:
                logger.warning(f"OCR 不可用，扫描件 {os.path.basename(file_path)} 文本为空")

        # 3. pdfplumber 提取表格（无论是否扫描件都尝试）
        try:
            tables = self._extract_tables_pdfplumber(file_path)
        except Exception as e:
            logger.debug(f"表格提取跳过: {e}")

        # 4. 表格文本拼接到正文（用 Markdown 表格格式保留结构）
        if tables:
            table_texts = []
            for tbl in tables:
                if not tbl:
                    continue
                # 简单 Markdown 表格格式化
                header = tbl[0]
                table_texts.append("| " + " | ".join(str(c) for c in header) + " |")
                table_texts.append("| " + " | ".join("---" for _ in header) + " |")
                for row in tbl[1:]:
                    table_texts.append("| " + " | ".join(str(c) for c in row) + " |")
            raw_text += "\n\n[提取表格]\n" + "\n".join(table_texts)

        return Document(text=raw_text, is_scanned=is_scanned, tables=tables)

    def _ocr_pdf(self, file_path: str, page_count: int) -> str:
        """用 PaddleOCR 识别扫描件 PDF"""
        ocr = self._get_ocr()
        if ocr is None:
            return ""

        try:
            import fitz  # PyMuPDF 用于把 PDF 页转图片
        except ImportError:
            logger.warning("PyMuPDF 未安装，无法对扫描件做 OCR。pip install pymupdf")
            return ""

        results = []
        doc = fitz.open(file_path)
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            ocr_result = ocr.ocr(img_bytes, cls=True)
            if ocr_result and ocr_result[0]:
                # 按 y 坐标排序，保持阅读顺序
                lines = sorted(ocr_result[0], key=lambda x: x[0][0][1])
                page_text = "\n".join(line[1][0] for line in lines if line[1][1] > self.ocr_conf_threshold)
                results.append(f"[第{i+1}页]\n{page_text}")
        doc.close()
        return "\n\n".join(results)

    def _extract_tables_pdfplumber(self, file_path: str) -> List[List[List[str]]]:
        """用 pdfplumber 提取 PDF 中的表格"""
        import pdfplumber
        tables = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_tables = page.extract_tables()
                for t in page_tables:
                    if t and len(t) > 1:  # 至少有表头+一行数据
                        tables.append(t)
        return tables

    # ----------------------------------------------------------------
    # Word 解析
    # ----------------------------------------------------------------
    def _load_word(self, file_path: str) -> Document:
        from docx import Document as DocxDocument
        doc = DocxDocument(file_path)
        parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        # 提取表格
        tables = []
        for table in doc.tables:
            tbl = []
            for row in table.rows:
                tbl.append([cell.text.strip() for cell in row.cells])
            if tbl:
                tables.append(tbl)
        # 表格转文本
        if tables:
            for tbl in tables:
                parts.append("\n".join("\t".join(row) for row in tbl))
        return Document(text="\n".join(parts), tables=tables)

    # ----------------------------------------------------------------
    # TXT 解析：多编码自动检测
    # ----------------------------------------------------------------
    def _load_txt(self, file_path: str) -> Document:
        encodings = ["utf-8", "gbk", "gb2312", "utf-16", "latin-1"]
        for enc in encodings:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    text = f.read()
                return Document(text=text)
            except (UnicodeDecodeError, UnicodeError):
                continue
        # 最后兜底
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return Document(text=text)
