import asyncio
import aiohttp
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import re
from urllib.parse import urljoin, urlparse
from sqlalchemy.orm import Session
from ..core.config import settings
from ..core.database import SessionLocal
from ..models.document import Document

logger = logging.getLogger(__name__)


@dataclass
class CircularInfo:
    title: str
    url: str
    date: datetime
    description: str
    file_url: Optional[str] = None


class RBICrawlerService:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.base_url = settings.rbi_base_url
        self.session = None
        self.last_crawl_time = None
        self._initialized = True
        logger.info("RBICrawlerService initialized")
    
    async def get_session(self):
        """Get or create aiohttp session"""
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=30)
            self.session = aiohttp.ClientSession(
                timeout=timeout,
                headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                }
            )
        return self.session
    
    async def fetch_page(self, url: str) -> Optional[str]:
        """Fetch page content"""
        try:
            session = await self.get_session()
            async with session.get(url) as response:
                if response.status == 200:
                    return await response.text()
                else:
                    logger.warning(f"Failed to fetch {url}: HTTP {response.status}")
                    return None
        except Exception as e:
            logger.error(f"Error fetching {url}: {str(e)}")
            return None
    
    def parse_circulars_page(self, html: str) -> List[CircularInfo]:
        """Parse circulars from RBI website"""
        circulars = []
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            
            # Look for circular links - these patterns may need adjustment based on actual RBI website structure
            circular_links = soup.find_all('a', href=re.compile(r'circular|notification|directive', re.IGNORECASE))
            
            for link in circular_links:
                try:
                    title = link.get_text(strip=True)
                    href = link.get('href')
                    
                    if not title or not href:
                        continue
                    
                    # Convert relative URL to absolute
                    if href.startswith('/'):
                        href = urljoin(self.base_url, href)
                    
                    # Try to extract date from title or nearby text
                    date_match = re.search(r'(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{2,4}[-/]\d{1,2}[-/]\d{1,2})', title)
                    if date_match:
                        date_str = date_match.group(1)
                        try:
                            # Try different date formats
                            for fmt in ['%d-%m-%Y', '%d/%m/%Y', '%Y-%m-%d', '%Y/%m/%d']:
                                try:
                                    date = datetime.strptime(date_str, fmt)
                                    break
                                except ValueError:
                                    continue
                            else:
                                date = datetime.now()
                        except:
                            date = datetime.now()
                    else:
                        date = datetime.now()
                    
                    # Look for PDF link
                    file_url = None
                    if href.lower().endswith('.pdf'):
                        file_url = href
                    else:
                        # Look for PDF link in the same row/container
                        parent = link.find_parent(['tr', 'div', 'li'])
                        if parent:
                            pdf_links = parent.find_all('a', href=re.compile(r'\.pdf$', re.IGNORECASE))
                            if pdf_links:
                                pdf_href = pdf_links[0].get('href')
                                if pdf_href:
                                    file_url = urljoin(self.base_url, pdf_href) if pdf_href.startswith('/') else pdf_href
                    
                    circular = CircularInfo(
                        title=title,
                        url=href,
                        date=date,
                        description=title,  # Use title as description for now
                        file_url=file_url
                    )
                    
                    circulars.append(circular)
                    
                except Exception as e:
                    logger.error(f"Error parsing circular link: {str(e)}")
                    continue
            
            logger.info(f"Found {len(circulars)} circulars")
            return circulars
            
        except Exception as e:
            logger.error(f"Error parsing circulars page: {str(e)}")
            return []
    
    async def download_pdf(self, url: str) -> Optional[bytes]:
        """Download PDF file"""
        try:
            session = await self.get_session()
            async with session.get(url) as response:
                if response.status == 200:
                    return await response.read()
                else:
                    logger.warning(f"Failed to download PDF {url}: HTTP {response.status}")
                    return None
        except Exception as e:
            logger.error(f"Error downloading PDF {url}: {str(e)}")
            return None
    
    def is_circular_already_processed(self, url: str) -> bool:
        """Check if circular is already in the database"""
        try:
            db = SessionLocal()
            existing = db.query(Document).filter(
                Document.original_filename.like(f"%{url}%")  # Simple check - could be improved
            ).first()
            db.close()
            return existing is not None
        except Exception as e:
            logger.error(f"Error checking if circular processed: {str(e)}")
            return False
    
    async def crawl_circulars(self) -> List[CircularInfo]:
        """Main method to crawl RBI circulars"""
        if not settings.crawler_enabled:
            logger.info("Crawler is disabled")
            return []
        
        logger.info("Starting RBI circulars crawl...")
        
        # RBI circulars page - this URL may need to be adjusted
        circulars_url = f"{self.base_url}/Scripts/BS_ViewBS.aspx?Id=1124"
        
        try:
            # Fetch the circulars page
            html = await self.fetch_page(circulars_url)
            if not html:
                logger.error("Failed to fetch circulars page")
                return []
            
            # Parse circulars
            circulars = self.parse_circulars_page(html)
            
            # Filter for recent circulars (last 7 days)
            recent_date = datetime.now() - timedelta(days=7)
            recent_circulars = [
                c for c in circulars 
                if c.date > recent_date and not self.is_circular_already_processed(c.url)
            ]
            
            logger.info(f"Found {len(recent_circulars)} new recent circulars")
            return recent_circulars
            
        except Exception as e:
            logger.error(f"Error during crawl: {str(e)}")
            return []
    
    async def process_new_circulars(self) -> List[Dict]:
        """Process new circulars and prepare for human review"""
        circulars = await self.crawl_circulars()
        processed = []
        
        for circular in circulars:
            try:
                # Download PDF if available
                pdf_content = None
                if circular.file_url:
                    pdf_content = await self.download_pdf(circular.file_url)
                
                processed.append({
                    'title': circular.title,
                    'url': circular.url,
                    'date': circular.date.isoformat(),
                    'description': circular.description,
                    'file_url': circular.file_url,
                    'pdf_content': pdf_content,  # This would be stored temporarily
                    'status': 'pending_review'
                })
                
            except Exception as e:
                logger.error(f"Error processing circular {circular.title}: {str(e)}")
                continue
        
        return processed
    
    async def start_scheduler(self):
        """Start the crawler scheduler"""
        if not settings.crawler_enabled:
            logger.info("Crawler scheduler is disabled")
            return
        
        logger.info(f"Starting crawler scheduler with {settings.crawler_interval_hours} hour interval")
        
        while True:
            try:
                await self.process_new_circulars()
                await asyncio.sleep(settings.crawler_interval_hours * 3600)
            except Exception as e:
                logger.error(f"Error in crawler scheduler: {str(e)}")
                await asyncio.sleep(300)  # Wait 5 minutes before retrying
    
    async def close(self):
        """Close the session"""
        if self.session and not self.session.closed:
            await self.session.close()


# Singleton instance
crawler_service = RBICrawlerService()


# Celery task for background processing
def crawl_circulars_task():
    """Celery task to crawl circulars"""
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(crawler_service.process_new_circulars())
        loop.close()
        return result
    except Exception as e:
        logger.error(f"Error in crawl_circulars_task: {str(e)}")
        return []
