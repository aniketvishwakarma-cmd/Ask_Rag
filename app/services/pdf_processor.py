import fitz  # PyMuPDF
import re
import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class ChunkMetadata:
    chapter: Optional[str] = None
    section: Optional[str] = None
    clause_ref: Optional[str] = None
    page_number: Optional[int] = None


class PDFProcessor:
    def __init__(self, max_chunk_size: int = 1000, overlap: int = 200):
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap
        
    def extract_text_from_pdf(self, pdf_path: str) -> Tuple[str, Dict]:
        """Extract clean text from PDF with metadata"""
        doc = fitz.open(pdf_path)
        full_text = ""
        metadata = {"page_count": doc.page_count}
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            text = page.get_text()
            
            # Clean the text
            cleaned_text = self._clean_page_text(text)
            full_text += f"\n--- PAGE {page_num + 1} ---\n{cleaned_text}\n"
            
        doc.close()
        return full_text, metadata
    
    def _clean_page_text(self, text: str) -> str:
        """Clean headers, footers, page numbers from text"""
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
                
            # Skip common headers/footers
            if self._is_header_footer(line):
                continue
                
            # Skip page numbers
            if re.match(r'^\d+$', line) or re.match(r'Page \d+ of \d+', line, re.IGNORECASE):
                continue
                
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _is_header_footer(self, line: str) -> bool:
        """Check if line is likely a header or footer"""
        header_footer_patterns = [
            r'^\s*Reserve Bank of India\s*$',
            r'^\s*RBI\s*$',
            r'^\s*CICRA\s*$',
            r'^\s*Confidential\s*$',
            r'^\s*Draft\s*$',
            r'^\s*Page\s+\d+\s*$',
            r'^\s*\d+\s*$',
            r'^\s*www\.rbi\.org\.in\s*$',
        ]
        
        for pattern in header_footer_patterns:
            if re.match(pattern, line, re.IGNORECASE):
                return True
        return False
    
    def extract_structure(self, text: str) -> List[Dict]:
        """Extract document structure (chapters, sections, clauses)"""
        structure = []
        lines = text.split('\n')
        
        current_chapter = None
        current_section = None
        current_clause = None
        current_page = 1
        
        for line in lines:
            line = line.strip()
            
            # Detect page breaks
            if line.startswith('--- PAGE'):
                match = re.search(r'PAGE (\d+)', line)
                if match:
                    current_page = int(match.group(1))
                continue
            
            # Detect chapters
            chapter_match = re.match(r'^(Chapter|CHAPTER)\s+([A-Z0-9]+)[\.\:\-]\s*(.+)', line)
            if chapter_match:
                current_chapter = chapter_match.group(2)
                chapter_title = chapter_match.group(3)
                structure.append({
                    'type': 'chapter',
                    'number': current_chapter,
                    'title': chapter_title,
                    'page': current_page
                })
                continue
            
            # Detect sections
            section_match = re.match(r'^(\d+)\.?\s+(.+)', line)
            if section_match and len(line) < 200:  # Likely a section header
                current_section = section_match.group(1)
                section_title = section_match.group(2)
                structure.append({
                    'type': 'section',
                    'number': current_section,
                    'title': section_title,
                    'chapter': current_chapter,
                    'page': current_page
                })
                continue
            
            # Detect clauses
            clause_patterns = [
                r'^(\d+)\.(\d+)\s+(.+)',  # 1.1 Clause
                r'^([a-z])\)\s+(.+)',     # a) Clause
                r'^\(([a-z])\)\s+(.+)',   # (a) Clause
                r'^\((\d+)\)\s+(.+)',     # (1) Clause
            ]
            
            for pattern in clause_patterns:
                clause_match = re.match(pattern, line)
                if clause_match and len(line) < 300:
                    if len(clause_match.groups()) == 3:
                        current_clause = f"{clause_match.group(1)}.{clause_match.group(2)}"
                        clause_text = clause_match.group(3)
                    else:
                        current_clause = clause_match.group(1)
                        clause_text = clause_match.group(2)
                    
                    structure.append({
                        'type': 'clause',
                        'reference': current_clause,
                        'text': clause_text,
                        'section': current_section,
                        'chapter': current_chapter,
                        'page': current_page
                    })
                    break
        
        return structure
    
    def chunk_text(self, text: str, structure: List[Dict]) -> List[Tuple[str, ChunkMetadata]]:
        """Create clause-aware chunks from text"""
        chunks = []

        # Split the extracted text into page sections first so page markers are not dropped
        page_sections = re.split(r'\n(?=--- PAGE \d+ ---)', text)

        current_chunk = ""
        current_metadata = ChunkMetadata()

        for page_section in page_sections:
            page_section = page_section.strip()
            if not page_section:
                continue

            page_match = re.match(r'--- PAGE (\d+) ---\n?(.*)', page_section, re.DOTALL)
            if page_match:
                current_metadata.page_number = int(page_match.group(1))
                page_body = page_match.group(2).strip()
            else:
                page_body = page_section

            if not page_body:
                continue

            paragraphs = [p.strip() for p in page_body.split('\n\n') if p.strip()]
            if not paragraphs:
                paragraphs = [line.strip() for line in page_body.split('\n') if line.strip()]

            for para in paragraphs:
                # Check if paragraph matches any structure element
                para_metadata = self._get_paragraph_metadata(para, structure)
                if para_metadata:
                    if para_metadata.page_number is None:
                        para_metadata.page_number = current_metadata.page_number
                    current_metadata = para_metadata

                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += "\n\n"
                current_chunk += para

                # Check if chunk is too large
                if len(current_chunk) > self.max_chunk_size:
                    # Save current chunk
                    chunks.append((current_chunk, ChunkMetadata(**current_metadata.__dict__)))

                    # Start new chunk with overlap
                    sentences = current_chunk.split('. ')
                    overlap_sentences = []
                    overlap_length = 0

                    for sentence in reversed(sentences):
                        if overlap_length + len(sentence) < self.overlap:
                            overlap_sentences.insert(0, sentence)
                            overlap_length += len(sentence) + 2
                        else:
                            break

                    current_chunk = '. '.join(overlap_sentences)
                    if current_chunk and not current_chunk.endswith('.'):
                        current_chunk += '.'
        
        # Add final chunk
        if current_chunk:
            chunks.append((current_chunk, current_metadata))
        
        return chunks
    
    def _get_paragraph_metadata(self, paragraph: str, structure: List[Dict]) -> Optional[ChunkMetadata]:
        """Get metadata for a paragraph based on structure"""
        for item in structure:
            if item['type'] == 'chapter' and item['title'] in paragraph:
                return ChunkMetadata(
                    chapter=f"{item['number']} {item['title']}",
                    page_number=item.get('page')
                )
            elif item['type'] == 'section' and item['title'] in paragraph:
                return ChunkMetadata(
                    section=f"{item['number']} {item['title']}",
                    chapter=item.get('chapter'),
                    page_number=item.get('page')
                )
            elif item['type'] == 'clause' and item['text'] in paragraph:
                return ChunkMetadata(
                    clause_ref=item['reference'],
                    section=item.get('section'),
                    chapter=item.get('chapter'),
                    page_number=item.get('page')
                )
        
        return None
    
    def process_pdf(self, pdf_path: str) -> Tuple[List[Tuple[str, ChunkMetadata]], Dict]:
        """Main method to process PDF and return chunks with metadata"""
        try:
            # Extract text
            full_text, metadata = self.extract_text_from_pdf(pdf_path)
            
            # Extract structure
            structure = self.extract_structure(full_text)
            
            # Create chunks
            chunks = self.chunk_text(full_text, structure)
            
            logger.info(f"Processed {pdf_path}: {len(chunks)} chunks, {metadata['page_count']} pages")
            return chunks, metadata
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {str(e)}")
            raise

    def convert_text_to_markdown(self, text: str, title: Optional[str] = None) -> str:
        """Convert extracted PDF text into a readable markdown document."""
        lines = [line.strip() for line in text.split('\n')]
        markdown_lines = []

        if title:
            markdown_lines.append(f"# {title}")
            markdown_lines.append("")

        for line in lines:
            if not line:
                if markdown_lines and markdown_lines[-1] != "":
                    markdown_lines.append("")
                continue

            if line.startswith('--- PAGE'):
                page_match = re.search(r'PAGE (\d+)', line)
                if page_match:
                    markdown_lines.append(f"## Page {page_match.group(1)}")
                    markdown_lines.append("")
                continue

            chapter_match = re.match(r'^(Chapter|CHAPTER)\s+([A-Z0-9]+)[\.\:\-]\s*(.+)', line)
            if chapter_match:
                markdown_lines.append(f"## Chapter {chapter_match.group(2)}: {chapter_match.group(3)}")
                markdown_lines.append("")
                continue

            section_match = re.match(r'^(\d+)\.?\s+(.+)', line)
            if section_match and len(line) < 200:
                markdown_lines.append(f"### {section_match.group(1)} {section_match.group(2)}")
                markdown_lines.append("")
                continue

            markdown_lines.append(line)

        return '\n'.join(markdown_lines).strip() + '\n'

    def save_markdown(self, markdown_text: str, output_path: str) -> None:
        """Write generated markdown to disk."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as markdown_file:
            markdown_file.write(markdown_text)
