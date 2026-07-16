import os
import sys
import http
import time
import json
import gzip
import shutil
import tarfile
import logging
from datetime import datetime

import requests
import xmltodict
import psutil
import dotenv
dotenv.load_dotenv()


# Constants
ARXIV_API_URL = 'https://export.arxiv.org/src'
OAI_PMH_API_URL = 'https://oaipmh.arxiv.org/oai'
OAI_PMH_RATE_LIMIT = 1/3
SEMANTIC_SCHOLAR_API_URL = 'https://api.semanticscholar.org/graph/v1/paper'
SEMANTIC_SCHOLAR_API_KEY = os.environ.get('SEMANTIC_SCHOLAR_API_KEY')
SEMANTIC_SCHOLAR_RATE_LIMIT = 1
DEFAULT_DATA_ROOT_DIR = 'data'
METADATA_FILE_NAME = 'metadata.json'
REFERENCES_FILE_NAME = 'references.json'
TEX_ROOT_DIR = 'tex'
DEFAULT_GZIP_DECOMPRESSED_NAME = 'main.tex'


logger = logging.getLogger(__name__)


# Resource tracking class
class ResourceTracker:
    def __init__(self, root_dir=DEFAULT_DATA_ROOT_DIR):
        self.process = psutil.Process()
        self.start_time = time.time()
        self.max_ram_mb = 0
        self.ram_samples = []
        self.root_dir = root_dir
        self.start_disk_usage = self.get_disk_usage(root_dir)

    def get_disk_usage(self, path):
        """Get disk usage of a directory in bytes"""
        if not os.path.exists(path):
            return 0
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                try:
                    total_size += os.path.getsize(filepath)
                except (OSError, FileNotFoundError):
                    pass
        return total_size

    def update(self):
        """Update RAM usage statistics"""
        ram_mb = self.process.memory_info().rss / (1024 * 1024)
        self.ram_samples.append(ram_mb)
        self.max_ram_mb = max(self.max_ram_mb, ram_mb)

    def get_stats(self):
        """Get current resource statistics"""
        current_disk = self.get_disk_usage(self.root_dir)
        elapsed_time = time.time() - self.start_time

        return {
            'elapsed_time_seconds': elapsed_time,
            'elapsed_time_formatted': self.format_time(elapsed_time),
            'max_ram_mb': self.max_ram_mb,
            'avg_ram_mb': sum(self.ram_samples) / len(self.ram_samples) if self.ram_samples else 0,
            'current_ram_mb': self.process.memory_info().rss / (1024 * 1024),
            'disk_usage_mb': current_disk / (1024 * 1024),
            'disk_usage_gb': current_disk / (1024 * 1024 * 1024),
            'disk_added_mb': (current_disk - self.start_disk_usage) / (1024 * 1024),
            'disk_added_gb': (current_disk - self.start_disk_usage) / (1024 * 1024 * 1024),
        }

    def format_time(self, seconds):
        """Format seconds into human readable time"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def log_stats(self, prefix=""):
        """Log current statistics"""
        stats = self.get_stats()
        logger.info(f"{prefix}Resource Stats:")
        logger.info(f"  Elapsed Time: {stats['elapsed_time_formatted']}")
        logger.info(f"  RAM - Current: {stats['current_ram_mb']:.2f} MB, "
                    f"Max: {stats['max_ram_mb']:.2f} MB, Avg: {stats['avg_ram_mb']:.2f} MB")
        logger.info(f"  Disk - Total: {stats['disk_usage_gb']:.2f} GB, "
                    f"Added: {stats['disk_added_gb']:.2f} GB")

    def save_stats(self, filepath='resource_stats.json'):
        """Save statistics to a JSON file"""
        stats = self.get_stats()
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
            logger.info(f"Resource statistics saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save resource statistics: {e}")


# Rate limiter class
class RateLimiter:
    def __init__(self):
        self.last_call = {
            'oai_pmh': 0,
            'semantic_scholar': 0
        }
        self.delays = {
            'oai_pmh': 1.0 / OAI_PMH_RATE_LIMIT,
            'semantic_scholar': 1.0 / SEMANTIC_SCHOLAR_RATE_LIMIT
        }

    def wait(self, api_name):
        """Wait if necessary to respect rate limits"""
        now = time.time()
        time_since_last = now - self.last_call[api_name]
        required_delay = self.delays[api_name]

        if time_since_last < required_delay:
            wait_time = required_delay - time_since_last
            logger.debug(f"Rate limiting {api_name}: waiting {wait_time:.2f}s")
            time.sleep(wait_time)

        self.last_call[api_name] = time.time()


def id_range(start_id: str, end_id: str, total=5000):
    """
    Generate arXiv IDs from start_id to end_id, up to total count,
    assuming they are in the same or adjacent months.
    """
    def parse(arxiv_id):
        prefix = arxiv_id.split('.')[0]
        yy = int(prefix[:2])
        mm = int(prefix[2:])
        num = int(arxiv_id.split('.')[-1])
        return yy, mm, num

    s_year, s_month, s_num = parse(start_id)
    e_year, e_month, e_num = parse(end_id)

    cur_year = s_year
    cur_month = s_month
    cur_num = s_num

    # If start and end are in different (adjacent) months, compute the last id
    # in the start month needed so the total across both months equals `total`
    last_in_start = None
    if (s_year, s_month) != (e_year, e_month):
        ids_needed_in_start = total - e_num
        if ids_needed_in_start > 0:
            last_in_start = s_num + ids_needed_in_start - 1
            if last_in_start > 99999:
                last_in_start = 99999
    else:
        # Same month, total is simply the difference
        total = e_num - s_num + 1

    count = 0
    while True:
        prefix = f"{str(cur_year).zfill(2)}{str(cur_month).zfill(2)}"
        yield f"{prefix}.{str(cur_num).zfill(5)}"
        count += 1
        if count >= total:
            break

        # If we've reached the computed last id for the start month, switch to end month
        if last_in_start is not None and cur_year == s_year and cur_month == s_month and cur_num >= last_in_start:
            cur_year, cur_month, cur_num = e_year, e_month, 1
            continue

        # Increment number, roll month/year if needed
        cur_num += 1
        if cur_num > 99999:
            cur_num = 1
            cur_month += 1
            if cur_month > 12:
                cur_month = 1
                cur_year += 1


def convert_to_iso(date_str: str):
    """Convert date string from 'Day, DD Mon YYYY HH:MM:SS TZ' to 'YYYY-MM-DD'"""
    dt = datetime.strptime(date_str, "%a, %d %b %Y %H:%M:%S %Z")
    iso_date = dt.strftime('%Y-%m-%d')
    return iso_date


def get_revised_dates(paper_id: str, rate_limiter: RateLimiter, max_retries=3):
    """Get all revised dates of a paper from OAI-PMH API"""
    headers = {
        'Accept': 'text/xml',
        'User-Agent': 'my-research-harvester/1.0 (leducthanh.ig@gmail.com)',
        'From': 'leducthanh.ig@gmail.com',
    }
    params = {
        'verb': 'GetRecord',
        'identifier': f"oai:arXiv.org:{paper_id}",
        'metadataPrefix': 'arXivRaw',
    }

    for attempt in range(max_retries):
        try:
            rate_limiter.wait('oai_pmh')
            response = requests.get(OAI_PMH_API_URL, params=params, headers=headers, timeout=30)

            if response.status_code == http.HTTPStatus.OK:
                data = xmltodict.parse(response.content)
                version = data['OAI-PMH']['GetRecord']['record']['metadata']['arXivRaw']['version']
                revised_dates = []
                if isinstance(version, list):
                    revised_dates = [convert_to_iso(v['date']) for v in version]
                elif isinstance(version, dict):
                    revised_dates = [convert_to_iso(version['date'])]
                logger.info(f"Successfully retrieved {len(revised_dates)} version(s) for paper {paper_id}")
                return revised_dates
            elif response.status_code == http.HTTPStatus.NOT_FOUND:
                wait_time = 60 * (attempt + 1)
                logger.warning(f"Rate limit hit for paper {paper_id}. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                time.sleep(wait_time)
            elif response.status_code >= http.HTTPStatus.INTERNAL_SERVER_ERROR:
                wait_time = 10 * (attempt + 1)
                logger.warning(f"Server error {response.status_code} for paper {paper_id}. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                time.sleep(wait_time)
            else:
                logger.error(f"Failed to get versions of paper {paper_id}. Status code: {response.status_code}")
                return None

        except requests.exceptions.Timeout:
            logger.warning(f"Timeout getting versions for paper {paper_id}. Attempt {attempt + 1}/{max_retries}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
        except requests.exceptions.RequestException as e:
            logger.error(f"Request exception for paper {paper_id}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
        except Exception as e:
            logger.error(f"Unexpected error getting versions for paper {paper_id}: {e}")
            return None

    logger.error(f"Failed to get versions for paper {paper_id} after {max_retries} attempts")
    return None


def transform_arxiv_id(arxiv_id: str):
    """Transform arXiv ID by replacing '.' with '-'"""
    return arxiv_id.replace('.', '-')


def extract_author_names(authors: list[dict]):
    """Extract author names from a list of author dictionaries"""
    if not authors:
        return []
    try:
        return [auth.get('name', 'Unknown') for auth in authors if auth]
    except Exception as e:
        logger.warning(f"Error extracting author names: {e}")
        return []


def extract_references(references: list[dict[str, str | dict]]):
    """Extract references with ArXiv IDs from Semantic Scholar data"""
    if not references:
        return {}

    ref_extracted = {}

    try:
        for ref in references:
            try:
                external_ids = ref.get('externalIds')
                if external_ids is None:
                    continue

                arxiv_id = external_ids.get('ArXiv')
                # Skip papers which does not have arxiv id
                if arxiv_id is None:
                    continue

                arxiv_id_transformed = transform_arxiv_id(arxiv_id)
                ref_extracted[arxiv_id_transformed] = {
                    'paper_title': ref.get('title', 'Unknown'),
                    'authors': extract_author_names(ref.get('authors', [])),
                    'submission_date': ref.get('publicationDate', ''),
                    'semantic_scholar_id': ref.get('paperId', ''),
                }
            except Exception as e:
                logger.warning(f"Error extracting reference: {e}")
                continue
    except Exception as e:
        logger.error(f"Error processing references: {e}")

    return ref_extracted


def get_paper_details(paper_id: str, rate_limiter: RateLimiter, max_retries=3):
    """Get metadata and references of a paper from Semantic Scholar"""
    url = f'{SEMANTIC_SCHOLAR_API_URL}/arXiv:{paper_id}'
    if SEMANTIC_SCHOLAR_API_KEY is None:
        logger.warning("Semantic Scholar API key is not set. Requests may be rate limited.")
        headers = {}
    else:
        headers = {
            'x-api-key': SEMANTIC_SCHOLAR_API_KEY,
        }
    params = {
        'fields': 'title,authors,venue,references,references.title,references.authors,references.publicationDate,references.externalIds',
    }

    for attempt in range(max_retries):
        try:
            rate_limiter.wait('semantic_scholar')
            response = requests.get(url, headers=headers, params=params, timeout=30)

            if response.status_code == http.HTTPStatus.OK:
                data = json.loads(response.content)
                logger.info(f"Successfully retrieved details for paper {paper_id}")
                return {
                    'metadata': {
                        'paper_title': data.get('title', 'Unknown'),
                        'authors': extract_author_names(data.get('authors', [])),
                        'publication_venue': data.get('venue', ''),
                    },
                    'references': extract_references(data.get('references', [])),
                }
            elif response.status_code == http.HTTPStatus.NOT_FOUND:
                logger.warning(f"Paper {paper_id} not found in Semantic Scholar")
                return None
            elif response.status_code == http.HTTPStatus.TOO_MANY_REQUESTS:
                wait_time = 60 * (attempt + 1)
                logger.warning(f"Rate limit hit for paper {paper_id}. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                time.sleep(wait_time)
            elif response.status_code >= http.HTTPStatus.INTERNAL_SERVER_ERROR:
                wait_time = 10 * (attempt + 1)
                logger.warning(f"Server error {response.status_code} for paper {paper_id}. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}")
                time.sleep(wait_time)
            else:
                logger.error(f"Failed to get details of paper {paper_id}. Status code: {response.status_code}")
                return None

        except requests.exceptions.Timeout:
            logger.warning(f"Timeout getting details for paper {paper_id}. Attempt {attempt + 1}/{max_retries}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
        except requests.exceptions.RequestException as e:
            logger.error(f"Request exception for paper {paper_id}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error for paper {paper_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error getting details for paper {paper_id}: {e}")
            return None

    logger.error(f"Failed to get details for paper {paper_id} after {max_retries} attempts")
    return None


def save_json_data(save_path: str, data: dict | list):
    """Save data as JSON to the specified path"""
    try:
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug(f"Saved JSON data to {save_path}")
    except IOError as e:
        logger.error(f"Failed to save JSON data to {save_path}: {e}")
    except Exception as e:
        logger.error(f"Unexpected error saving JSON data to {save_path}: {e}")


def save_metadata(root_dir: str, metadata: dict | list):
    """Save metadata to a JSON file in the specified root directory"""
    save_path = os.path.join(root_dir, METADATA_FILE_NAME)
    save_json_data(save_path, metadata)


def save_references(root_dir: str, references: dict):
    """Save references to a JSON file in the specified root directory"""
    save_path = os.path.join(root_dir, REFERENCES_FILE_NAME)
    save_json_data(save_path, references)


def download_tex_source(url: str, save_path: str, chunk_size=256*1024, max_retries=3):
    """Download the TeX source from the given URL to the specified path"""
    for attempt in range(max_retries):
        try:
            with requests.get(url, stream=True, timeout=60) as req:
                req.raise_for_status()

                # Check Content-Type header
                content_type = req.headers.get('Content-Type', '').lower()
                if 'pdf' in content_type:
                    logger.debug(f"Only PDF available for {url}, skipping")
                    return 0

                content_length = req.headers.get('Content-Length', '0')
                # Likely a source archive, proceed to download
                with open(save_path, 'wb') as f:
                    for chunk in req.iter_content(chunk_size):
                        if chunk:
                            f.write(chunk)

                return int(content_length) if content_length != '0' else 1

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == http.HTTPStatus.NOT_FOUND:
                logger.warning(f"Source not found for {url}")
                return 0
            logger.warning(f"HTTP error downloading {url}: {e}. Attempt {attempt + 1}/{max_retries}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
        except requests.exceptions.Timeout:
            logger.warning(f"Timeout downloading {url}. Attempt {attempt + 1}/{max_retries}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
        except requests.exceptions.RequestException as e:
            logger.error(f"Request exception downloading {url}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
        except IOError as e:
            logger.error(f"IO error saving {save_path}: {e}")
            return 0
        except Exception as e:
            logger.error(f"Unexpected error downloading {url}: {e}")
            return 0

    logger.error(f"Failed to download {url} after {max_retries} attempts")
    return 0


def extract_tex_source(file_path: str, out_dir: str, allowed_exts=['tex', 'bib']):
    """Extract the TeX source from the compressed file to the output directory"""
    def is_allowed(member):
        if member.isdir():
            return True
        name = member.name.lower()
        return any(name.endswith(ext) for ext in allowed_exts)

    try:
        # Try to open as tar.gz first
        if tarfile.is_tarfile(file_path):
            with tarfile.open(file_path, 'r:gz') as tar:
                members = [m for m in tar.getmembers() if is_allowed(m)]
                tar.extractall(path=out_dir, members=members)
            logger.debug(f"Successfully extracted tar.gz file {file_path}")
        else:
            # It's a plain .gz file (single compressed file)
            logger.debug(f"Detected plain .gz file, extracting as single file")
            output_file = os.path.join(out_dir, DEFAULT_GZIP_DECOMPRESSED_NAME)
            with gzip.open(file_path, 'rb') as f_in:
                with open(output_file, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            logger.debug(f"Successfully extracted .gz file to {output_file}")

        os.remove(file_path)
        logger.debug(f"Successfully extracted and cleaned up {file_path}")
    except tarfile.TarError as e:
        logger.error(f"Error extracting tar file {file_path}: {e}")
        # Try to clean up the corrupted file
        if os.path.exists(file_path):
            os.remove(file_path)
    except gzip.BadGzipFile as e:
        logger.error(f"Bad gzip file {file_path}: {e}")
        if os.path.exists(file_path):
            os.remove(file_path)
    except IOError as e:
        logger.error(f"IO error processing {file_path}: {e}")
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        logger.error(f"Unexpected error extracting {file_path}: {e}")
        if os.path.exists(file_path):
            os.remove(file_path)


def download_all_version_sources(paper_id: str, num_ver: int, root_dir: str):
    """Download TeX sources for all versions of a paper"""
    downloaded_count = 0
    for i in range(num_ver):
        # Create version dir
        version_id = f"{paper_id}v{i + 1}"
        dir_name = transform_arxiv_id(version_id)
        dir_path = os.path.join(root_dir, dir_name)

        # Check if version already exists and has content
        if os.path.exists(dir_path) and os.listdir(dir_path):
            logger.debug(f"Version {version_id} already exists, skipping download")
            continue

        os.makedirs(dir_path, exist_ok=True)

        # Download the compressed source file
        url = f"{ARXIV_API_URL}/{version_id}"
        file_name = f"{version_id}.tar.gz"
        save_path = os.path.join(root_dir, file_name)
        size = download_tex_source(url, save_path)

        # Skip if cannot download
        if size == 0:
            logger.debug(f"No source available for version {version_id}")
            continue

        # Extract the compressed source file
        extract_tex_source(save_path, dir_path)
        downloaded_count += 1

    logger.info(f"Downloaded {downloaded_count}/{num_ver} version(s) for paper {paper_id}")
    return downloaded_count


def scrape_papers(start_id, end_id, total, root_dir=DEFAULT_DATA_ROOT_DIR):
    """Main processing function"""
    logger.info("Starting paper scraping pipeline")
    logger.info(f"ID range: {start_id} to {end_id}")

    # Initialize resource tracker and rate limiter
    tracker = ResourceTracker(root_dir=root_dir)
    tracker.update()
    rate_limiter = RateLimiter()

    processed_count = 0
    skipped_count = 0
    error_count = 0

    paper_ids = list(id_range(start_id, end_id, total))
    total_papers = len(paper_ids)
    logger.info(f"Total papers to process: {total_papers}")

    for idx, paper_id in enumerate(paper_ids, 1):
        try:
            # Update resource tracking periodically
            tracker.update()

            logger.info(f"[{idx}/{total_papers}] Processing paper {paper_id}")

            # Create paper root dir
            dir_name = transform_arxiv_id(paper_id)
            dir_path = os.path.join(root_dir, dir_name)
            os.makedirs(dir_path, exist_ok=True)

            # Check if paper already processed
            if len(os.listdir(dir_path)):
                logger.info(f"Paper {paper_id} already processed, skipping")
                skipped_count += 1
                continue

            # Get all version info
            revised_dates = get_revised_dates(paper_id, rate_limiter)
            if revised_dates is None:
                logger.error(f"Failed to get version info for {paper_id}, skipping")
                error_count += 1
                continue

            # Create tex source root dir
            tex_root_dir = os.path.join(dir_path, TEX_ROOT_DIR)
            os.makedirs(tex_root_dir, exist_ok=True)

            # Download tex source for all versions
            try:
                download_all_version_sources(paper_id, len(revised_dates), tex_root_dir)
            except Exception as e:
                logger.error(f"Error downloading sources for {paper_id}: {e}")
                # Continue with metadata even if download fails

            # Get paper metadata
            data = get_paper_details(paper_id, rate_limiter)
            if data is None:
                logger.error(f"Failed to get details for {paper_id}, skipping")
                error_count += 1
                continue

            # Add metadata fields & save to file
            try:
                metadata = data['metadata']
                if revised_dates:
                    metadata['submission_date'] = revised_dates[0]
                    metadata['revised_dates'] = revised_dates
                else:
                    metadata['submission_date'] = ""
                    metadata['revised_dates'] = []
                save_metadata(dir_path, metadata)

                # Save references to file
                references = data['references']
                save_references(dir_path, references)

                processed_count += 1
                logger.info(f"Successfully processed paper {paper_id}")

            except Exception as e:
                logger.error(f"Error saving metadata/references for {paper_id}: {e}")
                error_count += 1

            # Log resource stats every 10 papers
            if processed_count > 0 and processed_count % 10 == 0:
                tracker.log_stats(f"[After {processed_count} papers] ")

        except Exception as e:
            logger.error(f"Unexpected error processing paper {paper_id}: {e}", exc_info=True)
            error_count += 1
            continue

    # Final statistics
    logger.info(f"Processing complete. Processed: {processed_count}, Skipped: {skipped_count}, Errors: {error_count}")

    # Final resource tracking
    tracker.update()
    tracker.log_stats("Final ")
    tracker.save_stats()

    return {
        'processed': processed_count,
        'skipped': skipped_count,
        'errors': error_count,
        'resources': tracker.get_stats()
    }
