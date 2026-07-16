import logging
import re
import os
from collections import defaultdict
from typing import Iterator


logger = logging.getLogger(__name__)


class HierarchicalElement:
    level_dict = {
        'document': 0,
        'title': 1,
        'acks': 1,
        'appendix': 1,
        'part': 1,
        'chapter': 2,
        'section': 3,
        'subsection': 4,
        'subsubsection': 5,
        'paragraph': 6,
        'subparagraph': 7,
    }
    other_level = 8


    def __init__(self, name: str, value='', level=-1):
        """Initialize a HierarchicalElement.
        Args:
            name (str): The name of the element.
            value (str, optional): The content or value of the element. Defaults to empty string.
            level (int, optional): The hierarchical level of the element. Defaults to -1.
        """
        self.id = ''
        self.name = name
        self.value = value

        # Use provided level for non-sectioning elements
        if level >= 0:
            self.level = level
        else:
            self.level = HierarchicalElement.level_dict.get(name, HierarchicalElement.other_level)


    def __lt__(self, other: 'HierarchicalElement') -> bool:
        return self.level < other.level


    def __eq__(self, other: 'HierarchicalElement') -> bool:
        return self.level == other.level


    def __gt__(self, other: 'HierarchicalElement') -> bool:
        return self.level > other.level


    def __le__(self, other: 'HierarchicalElement') -> bool:
        return self.level <= other.level


    def __ge__(self, other: 'HierarchicalElement') -> bool:
        return self.level >= other.level


    def __ne__(self, other: 'HierarchicalElement') -> bool:
        return self.level != other.level


    def set_id(self, element_id: str):
        """Set the unique identifier for the hierarchical element.
        Args:
            element_id (str): The unique identifier to set.
        """
        self.id = element_id


class HierarchicalParser:
    _quiet = False

    # Define LaTeX environments of interest
    MATH_ENVIRONMENTS = ['equation', 'align', 'gather', 'multline', 'math', 'displaymath',
                         'eqnarray', 'array', 'alignat', 'subequations', 'flalign']
    FIGURE_ENVIRONMENTS = ['figure', 'table', 'longtable', 'sidewaystable', 'wraptable']
    ALGO_ENVIRONMENTS = ['algorithm', 'algorithm2e', 'algpseudocode', 'algorithmic', 'pseudocode',
                         'lstlisting', 'minted', 'verbatim', 'listing', 'Verbatim']
    LIST_ENVIRONMENTS = ['itemize', 'enumerate', 'description']
    # Non-nesting environments are leaf nodes (block formulas, figures, algorithms)
    NON_NESTING_ENVIRONMENTS = MATH_ENVIRONMENTS + FIGURE_ENVIRONMENTS + ALGO_ENVIRONMENTS
    # Skip environments (do not parse content inside)
    SKIP_ENVIRONMENTS = ['comment', 'icmlauthorlist']

    # Define regex patterns for LaTeX commands
    INPUT_PATTERN = re.compile(r'\\(?:input|include)\{(.+?)\}')
    IMPORT_PATTERN = re.compile(r'\\import\{(.+?)\}\{(.+?)\}')
    # Sectioning: detect command only (title extracted separately to handle multiline/nested braces)
    SECTIONING_PATTERN = re.compile(r'\\(part|chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?(?=\s*[\[{]|$)')
    # Abstract command: \abstract or \abstract* with optional [title] and {content}
    ABSTRACT_CMD_PATTERN = re.compile(r'\\abstract\*?(?=\s*[\[{]|$|\s)')
    # Acknowledgements command: \acks, \acknowledgements, \acknowledgments with optional braces
    ACK_PATTERN = re.compile(r'\\(?:acks|acknowledgements|acknowledgments|acknowledgement|acknowledgment)(?:\s*\{|\s*$|\s)')
    # Appendix command: \appendix with optional [title] or {title}
    APPENDIX_PATTERN = re.compile(r'\\appendix(?=\s*[\[{]|$|\s)')
    BEGIN_PATTERN = re.compile(r'\\begin\{(.+?)\*?\}')
    END_PATTERN = re.compile(r'\\end\{(.+?)\*?\}')
    # Item pattern: detect \item only (label extracted separately to handle nested braces)
    ITEM_PATTERN = re.compile(r'\\item(?=\s*\[|\s|$)')
    # Title command: \title[short]{full}
    TITLE_PATTERN = re.compile(r'\\(?:title|icmltitle|aistatstitle|arxivtitle)(?=\s*[\[{])')

    # Patterns for display math (multiline capable)
    DISPLAY_MATH_START_DOLLAR = re.compile(r'\$\$(.*)$')  # Start of $$...$$ (can have text before)
    DISPLAY_MATH_END_DOLLAR = re.compile(r'(.*)\$\$')      # End of $$...$$ (anywhere in line)
    DISPLAY_MATH_START_BRACKET = re.compile(r'(?:^|[^\\])\\\[(.*)$') # Start of \[...\] (can have text before)
    DISPLAY_MATH_END_BRACKET = re.compile(r'(.*)\\\]')     # End of \[...\] (anywhere in line)
    DISPLAY_MATH_SINGLE_DOLLAR = re.compile(r'\$\$(.+?)\$\$')  # Single line $$...$$ (can have text before/after)
    DISPLAY_MATH_SINGLE_BRACKET = re.compile(r'(?:^|[^\\])\\\[(.+?)\\\]') # Single line \[...\] (can have text before/after)

    # Patterns to skip (references, bibliography)
    REFERENCES_PATTERNS = [
        re.compile(r'\\bibliographystyle\{'),
        re.compile(r'\\bibliography\{'),
        re.compile(r'\\printbibliography'),
        re.compile(r'\\begin\{thebibliography\}'),
    ]
    REFERENCES_SECTION_PATTERN = re.compile(r'\\section\*?\{(?:References|Bibliography)\}', re.IGNORECASE)

    # Commands to skip (formatting/structural commands that aren't content)
    SKIP_COMMANDS_PATTERN = re.compile(r'^\\(?:maketitle|label\{.*?\}|newline|linebreak|pagebreak|newpage|'
                                       r'clearpage|cleardoublepage|noindent|bigskip|medskip|smallskip|'
                                       r'vspace\{.*?\}|hspace\{.*?\}|vfill|hfill|twocolumn(?:\s*\[(?!\\begin).*?)?|'
                                       r'twocolumngrid|renewcommand.*?|begingroup.*?|endgroup.*?|centering.*?)\s*$')

    # Metadata commands to skip (REVTeX, APS, etc. put these after \begin{document})
    METADATA_PATTERN = re.compile(r'^\\(?:author|affiliation|email|altaffiliation|homepage|thanks|date|keywords|'
                                  r'pacs|collaboration|preprint|surname|firstname|icml(?!title)[a-z]+|aistats(?!title)[a-z]+)')

    # Incomplete formatting lines to skip (e.g., lines with just {\bf or {\it)
    INCOMPLETE_FORMAT_PATTERN = re.compile(r'^\{\\(?:bf|it|em|rm|sf|tt|sl|sc|textbf|textit|textrm|textsf|texttt|'
                                           r'textsl|textsc|bfseries|itshape|mdseries|upshape|slshape|scshape)\s*$')

    # Citation patterns: \cite{}, \citep{}, \citet{}, \citeauthor{}, etc.
    # Captures all citation keys (comma-separated) inside the braces
    CITE_PATTERN = re.compile(r'\\(?:cite[pt]?|citeauthor|citeyear|citealt|citealp|citenum|nocite|citep\*|'
                              r'citet\*)(?:\[[^\]]*\])*\{([^}]+)\}')

    # Bibliography file pattern: \bibliography{file1,file2,...}
    BIBLIOGRAPHY_PATTERN = re.compile(r'\\bibliography\{([^}]+)\}')

    # Bibitem pattern: \bibitem[optional]{key} or \bibitem{key} (with optional whitespace)
    BIBITEM_PATTERN = re.compile(r'\\bibitem\s*(?:\[([^\]]*)\])?\s*\{([^}]+)\}')

    # BibTeX entry types
    BIB_ENTRY_TYPES = {
        'article', 'book', 'booklet', 'conference', 'inbook', 'incollection',
        'inproceedings', 'manual', 'mastersthesis', 'misc', 'phdthesis',
        'proceedings', 'techreport', 'unpublished', 'online'
    }

    # Pattern for common sentence abbreviations that should NOT trigger split
    ABBREVIATIONS = {
        # Titles
        'dr', 'mr', 'mrs', 'ms', 'prof', 'sr', 'jr', 'ph', 'd',
        # Common abbreviations
        'vs', 'inc', 'ltd', 'co', 'corp', 'dept', 'univ', 'gov', 'gen', 'col', 'lt', 'sgt',
        # Latin abbreviations
        'e.g', 'i.e', 'etc', 'et', 'al', 'cf', 'op', 'cit', 'ibid', 'viz',
        # Academic/scientific
        'vol', 'pp', 'no', 'eq', 'eqs', 'fig', 'figs', 'ref', 'refs', 'sec', 'ch', 'app',
        'approx', 'max', 'min', 'avg',
        # Countries/organizations with internal periods (these appear as "u.s", "u.k", etc.)
        'u.s', 'u.s.a', 'u.k', 'u.n', 'e.u', 'u.s.s.r',
        # Other
        'st', 'str', 'ave', 'blvd', 'rd', 'mt', 'ft',
    }

    # Sentence splitting regex - modified to be more conservative
    SPLIT_PATTERN = re.compile(r'(?<=[\.!?])\s+(?=[A-Z0-9"\'\(\[\`])')

    # Pattern to match LaTeX comments (% not preceded by \)
    COMMENT_PATTERN = re.compile(r'(?<!\\)%.*$')


    def __init__(self):
        """Initialize a self."""
        self._element_id_prefix = ''
        self._elements: dict[str, str] = {}
        self._hierarchy: dict[str, str] = {}
        self._parents: list[HierarchicalElement] = []
        self._count = defaultdict(int)
        self._cited_keys: set[str] = set()  # Track cited reference keys
        self._references: list[dict[str, str | dict[str, str]]] = []  # Store parsed reference entries
        self._skip_until_section = False  # Flag to skip references section
        self._preamble_acks: list[str] = []  # Store acks found in preamble (content, type)
        self._preamble_title: str = ''  # Store title found in preamble


    def set_element_id_prefix(self, prefix: str):
        """Set the element ID prefix for the parser.
        Args:
            prefix (str): The element ID prefix to set.
        """
        self._element_id_prefix = prefix


    def clear(self):
        """Clear the parser's internal state."""
        self._elements.clear()
        self._hierarchy.clear()
        self._parents.clear()
        self._cited_keys.clear()
        self._references.clear()
        self._count.clear()
        self._skip_until_section = False
        self._preamble_acks.clear()
        self._preamble_title = ''


    def current_parent(self) -> HierarchicalElement | None:
        """Get the current parent element.
        Returns:
            HierarchicalElement | None: The current parent element or None if there is no parent.
        """
        if self._parents:
            return self._parents[-1]
        return None


    def current_level(self) -> int:
        """Get the current hierarchical level.
        Returns:
            int: The current hierarchical level.
        """
        if self._parents:
            return self.current_parent().level
        return -1


    def _pop_parent(self):
        """Pop the last parent element from the stack."""
        if self._parents:
            self._parents.pop()


    def _assign_id(self, element: HierarchicalElement):
        """Assign a unique identifier to a hierarchical element.
        Args:
            element (HierarchicalElement): The hierarchical element to assign an ID to.
        """
        self._count[element.name] += 1
        element.set_id(f"{self._element_id_prefix}_{element.name}_{self._count[element.name]}")


    def _add_element(self, element: HierarchicalElement, is_leaf: bool = False):
        """Add a hierarchical element to the parser.
        Args:
            element (HierarchicalElement): The hierarchical element to add.
        """
        self._assign_id(element)
        self._elements[element.id] = element.value

        parent = self.current_parent()
        if not parent:
            self._hierarchy[element.id] = None
        else:
            # Pop parents until we find a valid parent
            while parent and element <= parent:
                self._pop_parent()
                parent = self.current_parent()
            if parent:
                self._hierarchy[element.id] = parent.id
            else:
                self._hierarchy[element.id] = None

        if not is_leaf:
            self._parents.append(element)


    def _extract_citations(self, text: str):
        """Extract all citation keys from text and add to _cited_keys.
        Args:
            text (str): The text to search for citations.
        """
        for match in self.CITE_PATTERN.finditer(text):
            keys = match.group(1)
            # Split on comma and strip whitespace
            for key in keys.split(','):
                key = key.strip()
                if key:
                    self._cited_keys.add(key)


    def _extract_braced_title(self, content: str, start_pos: int) -> str:
        """Extract content from nested braces starting at start_pos.
        Handles nested braces like {\\em New horizons in pro-{$p$} groups}.
        """
        if start_pos >= len(content) or content[start_pos] != '{':
            return None

        depth = 0
        result = []
        for i in range(start_pos, len(content)):
            c = content[i]
            if c == '{':
                depth += 1
                if depth == 1:
                    continue  # Skip opening brace
            elif c == '}':
                depth -= 1
                if depth == 0:
                    return ''.join(result).strip()
            if depth > 0:
                result.append(c)
        return ''.join(result).strip() if result else None


    def _parse_revtex_bibitem(self, content: str) -> dict[str, str] | None:
        """Parse REVTeX/APS style \\bibitem content with \\bibfield and \\bibinfo.
        Args:
            content (str): The raw content of the bibitem.
        Returns:
            dict: Extracted fields or None if parsing failed.
        """
        details = {}

        # Extract \bibfield {fieldname} {content} patterns
        # The fieldname tells us what kind of data is in the content
        bibfield_pattern = re.compile(r'\\bibfield\s*\{(\w+)\}\s*\{')

        pos = 0
        while pos < len(content):
            match = bibfield_pattern.search(content, pos)
            if not match:
                break

            field_name = match.group(1).lower()
            brace_start = match.end() - 1  # Position of opening {

            # Extract content with brace matching
            depth = 1
            i = brace_start + 1
            while i < len(content) and depth > 0:
                if content[i] == '{':
                    depth += 1
                elif content[i] == '}':
                    depth -= 1
                i += 1

            if depth == 0:
                field_content = content[brace_start + 1:i - 1]
                if field_name == 'author' and field_content:
                    details['author'] = field_content
                elif field_name == 'title' and field_content:
                    details['title'] = field_content

                pos = i
            else:
                pos = match.end()

        # If no \bibfield found, try direct \bibinfo{author}{...} pattern
        # Format: \bibinfo{author}{Name1}, \bibinfo{author}{Name2} & \bibinfo{author}{Name3}
        if 'author' not in details:
            author_parts = []
            author_pattern = re.compile(r'\\bibinfo\s*\{author\}\s*\{')
            pos = 0
            while pos < len(content):
                match = author_pattern.search(content, pos)
                if not match:
                    break
                brace_start = match.end() - 1
                depth = 1
                i = brace_start + 1
                while i < len(content) and depth > 0:
                    if content[i] == '{':
                        depth += 1
                    elif content[i] == '}':
                        depth -= 1
                    i += 1
                if depth == 0:
                    author_content = content[brace_start + 1:i - 1]
                    if author_content:
                        author_parts.append(author_content.strip(',').strip())
                    pos = i
                else:
                    pos = match.end()
            if author_parts:
                details['author'] = ', '.join(author_parts)

        # Extract title from \bibinfo {title} {...}
        if 'title' not in details:
            title_pattern = re.compile(r'\\bibinfo\s*\{title\}\s*\{')
            match = title_pattern.search(content)
            if match:
                brace_start = match.end() - 1
                depth = 1
                i = brace_start + 1
                while i < len(content) and depth > 0:
                    if content[i] == '{':
                        depth += 1
                    elif content[i] == '}':
                        depth -= 1
                    i += 1
                if depth == 0:
                    title_content = content[brace_start + 1:i - 1]
                    if title_content:
                        details['title'] = title_content

        # Also try to extract year from \bibinfo {year} {...}
        year_match = re.search(r'\\bibinfo\s*\{year\}\s*\{(\d{4})\}', content)
        if year_match:
            details['year'] = year_match.group(1)

        # Clean up formatting in extracted fields
        for field in ['title', 'author']:
            if field in details:
                details[field] = HierarchicalParser._clean_formatting(details[field])

        return details if details else None


    def _parse_bibitem_content(self, content: str, optional_label: str = None) -> dict[str, str]:
        """Parse the content of a \\bibitem to extract structured fields.
        This is heuristic-based since \\bibitem content is free-form.
        Args:
            content (str): The raw content of the bibitem.
            optional_label (str): The optional label from [...].
        Returns:
            dict: Extracted fields.
        """
        details = {'raw': content}

        if optional_label:
            details['label'] = optional_label

        # Pre-process: remove \label{...} commands from content
        cleaned_content = re.sub(r'\\label\{[^}]*\}\s*', '', content).strip()

        # Check for REVTeX/APS format with \bibfield commands
        # Format: \bibfield {author} {...} \bibfield {title} {...} \bibfield {journal} {...}
        if '\\bibfield' in cleaned_content or '\\bibinfo' in cleaned_content:
            revtex_result = self._parse_revtex_bibitem(cleaned_content)
            if revtex_result:
                details.update(HierarchicalParser._clean_title_and_author(revtex_result))
                return details

        # Look for newblock separators (common in some styles)
        parts = re.split(r'\\newblock\s*', cleaned_content)

        if len(parts) >= 3:
            # Format with 3+ newblock parts:
            # parts[0] = text before first \\newblock (often empty, metadata like MR/DOI, or author)
            # parts[1] = author (if parts[0] is empty/metadata) or title
            # parts[2] = title (if parts[1] is author) or journal
            # parts[3+] = journal/publication info

            # Find author - check if parts[0] is metadata (MR number, DOI) or actual author
            author_part = None
            title_part_idx = 1

            if parts[0].strip():
                part0 = parts[0].strip()
                # Check if parts[0] looks like metadata rather than author
                # Metadata patterns: (MR...), [10.xxx/...], just numbers, etc.
                is_metadata = bool(re.match(
                    r'^\s*(?:'
                    r'\(MR\d+\)|'                    # (MR2797545)
                    r'\[10\.\d+/[^\]]+\]|'           # [10.1134/S0012266110050058]
                    r'\(MR\d+\)\s*\[10\.\d+/[^\]]+\]'  # Both combined
                    r')\s*$',
                    part0
                ))
                if not is_metadata:
                    # parts[0] looks like actual content (author)
                    author_part = part0
                # If metadata, author should be in parts[1]

            if not author_part and len(parts) >= 3:
                author_part = parts[1].strip()
                title_part_idx = 2

            if author_part:
                details['author'] = author_part.rstrip(',')

            # Extract title from the title part
            if title_part_idx < len(parts):
                title_part = parts[title_part_idx].strip()

                # Check for \\emph{...} or \\textit{...} containing title
                emph_match = re.search(r'\\(?:emph|textit)\{', title_part)
                if emph_match:
                    brace_start = title_part.find('{', emph_match.start())
                    if brace_start != -1:
                        title = self._extract_braced_title(title_part, brace_start)
                        if title:
                            details['title'] = title
                else:
                    # No \\emph - use the whole part as title
                    details['title'] = title_part.rstrip(',.')

        elif len(parts) >= 2:
            # First part is usually author
            author_part = parts[0].strip()
            if author_part:
                details['author'] = author_part

            # Second part often contains title (and possibly journal)
            title_part = parts[1].strip()

            # Check for journal markers that indicate title ends before them
            # Format: "Title. \emph{Journal}" or "Title. {\em Journal}"
            journal_patterns = [
                r'\.\s*\\emph\{',      # Title. \emph{Journal}
                r'\.\s*\\textit\{',    # Title. \textit{Journal}
                r'\.\s*\{\\em\s+',     # Title. {\em Journal}
                r'\.\s*\{\\it\s+',     # Title. {\it Journal}
            ]

            title_end_pos = None
            for jp in journal_patterns:
                jm = re.search(jp, title_part)
                if jm:
                    title_end_pos = jm.start()
                    break

            if title_end_pos is not None:
                # Title is before the journal marker
                title = title_part[:title_end_pos].strip()
                details['title'] = title
            else:
                # No journal marker - check for {\it ...}, {\em ...}, or {\sl ...} as title
                em_match = re.search(r'\{\\(?:it|em|sl|textit|textsl)\s+', title_part)
                if em_match:
                    # Use brace matching to extract full content
                    brace_start = em_match.start()
                    title = self._extract_braced_title(title_part, brace_start)
                    if title:
                        # Remove the \it, \em, \sl prefix
                        title = re.sub(r'^\\(?:it|em|sl|textit|textsl)\s+', '', title)
                        details['title'] = title
                else:
                    # No formatting - use the whole title_part
                    # But try to extract just the title (before journal info)
                    # Title usually ends with period before volume/year info
                    period_match = re.search(r'\.\s+[A-Z]', title_part)
                    if period_match:
                        title = title_part[:period_match.start()].strip()
                        details['title'] = title
                    else:
                        details['title'] = title_part
        else:
            # No \newblock - try to parse based on common patterns

            # Pattern 0: LaTeX quotes ``...'' - most unambiguous title format
            # Must check FIRST before \emph{} and {\em} patterns, as those could be journal names
            # Format: Author, ``Title,'' {\em Journal} or Author, ``Title,'' \emph{Conference}
            quote_match = re.search(r"``([^']+)''", cleaned_content)
            if quote_match:
                details['title'] = quote_match.group(1).rstrip(',').strip()
                # Extract author as text before the opening ``
                author_text = cleaned_content[:quote_match.start()].strip().rstrip(',').strip()
                if author_text and len(author_text) < 300:
                    details['author'] = author_text

            # Pattern 0b: \textsc{Author}, Title, {\em Journal} format
            # \textsc{} typically contains author names in small caps
            textsc_match = re.search(r'\\textsc\s*\{', cleaned_content)
            if 'title' not in details and textsc_match:
                # Extract author from \textsc{...}
                author_brace_start = cleaned_content.find('{', textsc_match.start())
                if author_brace_start != -1:
                    author = self._extract_braced_title(cleaned_content, author_brace_start)
                    if author:
                        details['author'] = author

                        # Find where \textsc{...} ends
                        textsc_end = author_brace_start + len(author) + 2  # +2 for { and }

                        # Look for {\em Journal} after author
                        remaining = cleaned_content[textsc_end:]
                        em_match = re.search(r'\{\\(?:em|it|sl)\s+', remaining)

                        if em_match:
                            # Text between author and {\em} is the title
                            title_text = remaining[:em_match.start()].strip().strip(',').strip()
                            if title_text:
                                details['title'] = title_text
                        else:
                            # No {\em} - try comma separation for title
                            # Format: \textsc{Author}, Title, Journal vol (year)
                            parts = remaining.strip().lstrip(',').split(',', 1)
                            if len(parts) >= 1 and parts[0].strip():
                                details['title'] = parts[0].strip()

            # Pattern 1: Look for title in \textit{...}, \emph{...}, \textsl{...} (with proper brace matching)
            # BUT check if preceded by a period - if so, \emph{} is likely journal, not title
            if 'title' not in details:
                for pattern, group_offset in [
                    (r'\\textit\{', 8),  # Length of \textit{
                    (r'\\emph\{', 6),    # Length of \emph{
                    (r'\\textsl\{', 8),  # Length of \textsl{
                ]:
                    match = re.search(pattern, cleaned_content)
                    if match:
                        text_before = cleaned_content[:match.start()].rstrip()

                        # Check if preceded by period - means "Title. \emph{Journal}" format
                        if text_before.endswith('.'):
                            # The text before \emph is "Author. Title." - extract title as last sentence
                            # Find the last real sentence boundary before the final period
                            text_before_stripped = text_before.rstrip('.')
                            sentence_ends = []
                            for m in re.finditer(r'\.[\s~]+', text_before_stripped):
                                pos = m.start()
                                end_pos = m.end()

                                # Check if this is an initial (single uppercase letter before period)
                                is_initial = False
                                if pos > 0 and text_before_stripped[pos-1].isupper():
                                    if pos >= 2 and text_before_stripped[pos-2] in ' \t~.':
                                        is_initial = True
                                    elif pos == 1:
                                        is_initial = True

                                # Even if it looks like an initial, check what comes after
                                # If followed by a long capitalized word (not a single letter), it's a sentence break
                                if is_initial and end_pos < len(text_before_stripped):
                                    next_word_match = re.match(r'([A-Z][a-z]{2,})', text_before_stripped[end_pos:])
                                    if next_word_match:
                                        # Followed by a capitalized word like "Evolution" - this is a sentence break
                                        is_initial = False

                                if not is_initial:
                                    sentence_ends.append(pos)

                            if sentence_ends:
                                # Last sentence end separates author from title
                                last_end = sentence_ends[-1]
                                details['author'] = text_before_stripped[:last_end].strip().rstrip(',')
                                details['title'] = text_before_stripped[last_end+1:].strip().lstrip('.').strip()
                            else:
                                # No clear sentence boundary - the whole text before is author + title
                                # Try to find comma separation for "Author, Title." format
                                comma_pos = text_before_stripped.rfind(',')
                                if comma_pos > 10:  # Some minimum author length
                                    details['author'] = text_before_stripped[:comma_pos].strip()
                                    details['title'] = text_before_stripped[comma_pos+1:].strip()
                                else:
                                    # Can't separate - just set title to text before
                                    details['title'] = text_before_stripped.strip()
                            break

                        # Normal case: \emph{} contains the title
                        brace_start = match.start() + group_offset - 1
                        title = self._extract_braced_title(cleaned_content, brace_start)
                        if title:
                            details['title'] = title
                            # Also extract author as text before title marker
                            author_text = cleaned_content[:match.start()].strip().rstrip(',').rstrip('.')
                            if author_text and len(author_text) < 300:
                                # Remove trailing year if present
                                author_text = re.sub(r'\s*\(\d{4}\)\s*$', '', author_text).strip()
                                details['author'] = author_text
                            break

            # Pattern 2: Look for {\it ...}, {\em ...}, {\sl ...} with proper brace matching
            # BUT only if it appears early (before multiple sentence ends) - otherwise it's likely a journal
            # Also check context to distinguish "Title, {\it Journal}" from "Author, {\em Title}, Journal"
            if 'title' not in details:
                for pattern in [r'\{\\it\s+', r'\{\\em\s+', r'\{\\sl\s+']:
                    match = re.search(pattern, cleaned_content)
                    if match:
                        # Find the matching content starting from the opening brace
                        brace_start = match.start()
                        candidate_title = self._extract_braced_title(cleaned_content, brace_start)
                        if not candidate_title:
                            continue

                        # Calculate where the {\em ...} block ends
                        # candidate_title already includes the \em part, so no need to add len(match.group())
                        title_end_pos = brace_start + len(candidate_title) + 2

                        # Check text before {\em}
                        text_before = cleaned_content[:match.start()].rstrip()

                        # Check text after {\em ...}
                        text_after = cleaned_content[title_end_pos:].lstrip(' ,').strip() if title_end_pos < len(cleaned_content) else ''

                        # Heuristic: Determine if {\em} contains title or journal
                        # Format 1: "Author, {\em Title}, Journal info" → {\em} is title
                        # Format 2: "Author. Title. {\em Journal} vol (year)" → {\em} is journal
                        if text_before.endswith(',') or text_before.endswith('.'):
                            # Check if text_after has publication metadata patterns
                            # These indicate {\em} is the title, and text_after is journal/pub info
                            has_journal_after = bool(re.search(
                                r'[,.]?\s*\d+\s*[\(,]\s*\d{4}|'  # volume (year) or volume, year
                                r'Vol\.|pages?|pp\.|'            # Volume/pages markers
                                r'\d+\s*[-–]\s*\d+|'             # Page range like 123-456
                                r'[A-Z][a-z]+\s+Press|'          # Publisher names
                                r'Springer|Elsevier|Wiley|Cambridge|Oxford|'
                                r'arXiv|preprint',
                                text_after, re.IGNORECASE
                            ))
                            if has_journal_after:
                                # {\em} is the title, text after is journal info
                                pass  # Continue processing
                            else:
                                # Check if text_after is just a year or very minimal
                                # e.g., "(2020)" or "2020." or empty
                                is_just_year = bool(re.match(r'^\s*[\(\[]?\d{4}[\)\]]?\.?\s*$', text_after))
                                if is_just_year or not text_after:
                                    # {\em} is likely journal name, skip
                                    continue
                                # Otherwise, assume {\em} could be title

                        # Check if there are sentence ends before this pattern
                        # If so, the {\em ...} is likely a journal, not the title
                        # Count real sentence ends (periods followed by space, excluding initials)
                        sentence_count = 0
                        for m in re.finditer(r'\.[\s~]+[A-Z]', text_before):
                            pos = m.start()
                            if pos > 0:
                                char_before = text_before[pos-1]
                                # Skip if this looks like an initial (single uppercase letter)
                                if char_before.isupper():
                                    # Check what's before that letter
                                    if pos >= 2:
                                        two_before = text_before[pos-2]
                                        if two_before in ' \t~.':
                                            continue  # Skip - it's an initial
                                    elif pos == 1:
                                        continue  # Single letter at start - initial
                            sentence_count += 1

                        # If there are 2+ sentence ends before {\em}, this is likely journal format
                        if sentence_count >= 2:
                            continue  # Skip this pattern - {\em} is journal, not title

                        # Check for "In {\em Book}" pattern (book chapter format)
                        # Format: "Authors, Chapter Title. In {\em Book Title}, ..."
                        in_book_match = re.search(r'[.,]\s*In\s*$', text_before, re.IGNORECASE)
                        if in_book_match:
                            # The {\em} content is the book title, not the chapter title
                            # Extract chapter title from before "In" and author from before that
                            before_in = text_before[:in_book_match.start()].strip()
                            # Find the last sentence boundary (period followed by space/uppercase)
                            # to separate author from chapter title
                            last_period = -1
                            for pm in re.finditer(r'\.\s+', before_in):
                                ppos = pm.start()
                                # Check it's not an initial
                                if ppos > 0 and before_in[ppos-1].isupper():
                                    if ppos >= 2 and before_in[ppos-2] in ' \t~.':
                                        continue  # Initial, skip
                                    elif ppos == 1:
                                        continue
                                last_period = ppos

                            if last_period > 0:
                                # Author is before the period, chapter title is after
                                details['author'] = before_in[:last_period].strip().rstrip(',')
                                details['title'] = before_in[last_period+1:].strip().lstrip('.').strip()
                            else:
                                # No clear sentence boundary - try comma separation
                                # Format might be "Author1, Author2, Chapter Title. In {\em Book}"
                                # Find last comma before a capitalized word that starts a title
                                comma_pos = before_in.rfind(',')
                                if comma_pos > 0:
                                    details['author'] = before_in[:comma_pos].strip()
                                    details['title'] = before_in[comma_pos+1:].strip().rstrip('.')
                            break

                        # Extract title
                        title = re.sub(r'^\\(?:it|em|sl)\s+', '', candidate_title)
                        details['title'] = title
                        # Extract author as text before title marker
                        author_text = cleaned_content[:match.start()].strip().rstrip(',').rstrip('.')
                        if author_text and len(author_text) < 300:
                            details['author'] = author_text
                        break

            # Pattern 4: Extract author based on (year) pattern
            # Format: "Author1, Author2 (year). \textit{Title}..."
            year_match = re.search(r'\((\d{4})\)', cleaned_content)
            if 'author' not in details and year_match:
                # Author is text before the year
                author_text = cleaned_content[:year_match.start()].strip().rstrip(',')
                if author_text and len(author_text) < 300:
                    details['author'] = author_text

            # Pattern 5: Common format "Author. Title. Journal/Book, Volume (Year) Pages."
            # Both author and title are sentences ending with period
            # This is for bibitems without explicit title formatting (\textit, \em, etc.)
            if 'title' not in details:
                # Find positions of all `. ` or `.~` separators that are NOT initials
                # An initial is a single uppercase letter followed by period (like "M. " or "A." or "A.~")
                # Also need to handle "A. Lastname" pattern - initial followed by name
                sentence_ends = []
                for m in re.finditer(r'\.[\s~]+', cleaned_content):
                    pos = m.start()
                    end_pos = m.end()

                    # Check if this is an initial (single letter before the period)
                    if pos > 0:
                        char_before = cleaned_content[pos-1]

                        # If single uppercase letter before period
                        if char_before.isupper():
                            # Check what's before that letter
                            if pos >= 2:
                                two_before = cleaned_content[pos-2]
                                if two_before in ' \t~.':  # Space, tab, tilde, or another period
                                    # This is likely an initial - skip
                                    continue
                            elif pos == 1:
                                # Single letter at start - initial
                                continue

                        # Additional check: if next word after `. ` is a single uppercase letter
                        # or looks like a name (capitalized word), and the text before
                        # looks like initials (short), this is probably still author names
                        if end_pos < len(cleaned_content):
                            next_char = cleaned_content[end_pos] if end_pos < len(cleaned_content) else ''
                            # Look ahead for pattern like ". A." or ". Lastname"
                            lookahead = cleaned_content[end_pos:end_pos+20]
                            # If next is single letter followed by period or tilde, skip
                            if re.match(r'^[A-Z][.~]', lookahead):
                                continue
                            # If text before period is very short (< 15 chars) and is mostly initials
                            # it's probably still part of the author
                            text_so_far = cleaned_content[:pos]
                            if len(text_so_far) < 15:
                                continue  # Too short to be "author. title" - still in author

                    sentence_ends.append(pos)

                # Need at least 2 sentence boundaries (author., title., ...)
                if len(sentence_ends) >= 2:
                    first_end = sentence_ends[0]
                    second_end = sentence_ends[1]

                    # Extract candidates
                    author_cand = cleaned_content[:first_end].strip()
                    title_cand = cleaned_content[first_end + 1:second_end].strip().lstrip('~').strip()
                    after_title = cleaned_content[second_end + 1:].strip() if second_end + 1 < len(cleaned_content) else ''

                    # Validate this is likely author. title. journal pattern
                    # Journal often starts with {\em, \textit, or known journal words
                    journal_indicators = ['{\\em', '{\\it', '\\textit', '\\emph',
                                          'Journal', 'Bull', 'Trans', 'Proc', 'Ann', 'Math',
                                          'Comm', 'Rev', 'Acta', 'Arch', 'Invent', 'Volume', 'Vol',
                                          'Israel', 'Adv', 'Duke', 'Amer', 'In:', 'In ']

                    is_journal = any(after_title.lstrip().startswith(j) for j in journal_indicators)

                    # Also accept if there are 3+ sentence ends (author. title. something else.)
                    if is_journal or len(sentence_ends) >= 3:
                        # Validate author: should look like a name (has letters, reasonable length)
                        if author_cand and len(author_cand) > 2 and len(author_cand) < 200:
                            # Check it looks like author names (has uppercase letters)
                            if any(c.isupper() for c in author_cand):
                                if 'author' not in details:
                                    details['author'] = author_cand
                                if title_cand and len(title_cand) > 5:
                                    details['title'] = title_cand

            # Pattern 6: Format "Author1 and Author2, Title, {\it Journal}..."
            # Where title ends with comma before {\it or {\em journal name
            if 'title' not in details:
                # Look for pattern: text, {\it Journal} or text, {\em Journal}
                journal_match = re.search(r',\s*\{\\(?:it|em)\s+', cleaned_content)
                if journal_match:
                    # Everything before this comma is "author, title" or "author and author, title"
                    before_journal = cleaned_content[:journal_match.start()].strip()

                    # Find the last comma that separates author from title
                    # Look for pattern: "Name and Name, Title" or "Name, Name, Title"
                    # The title is typically the last comma-separated segment before journal
                    comma_positions = [i for i, c in enumerate(before_journal) if c == ',']

                    if comma_positions:
                        # Try the last comma first
                        last_comma = comma_positions[-1]
                        title_cand = before_journal[last_comma + 1:].strip()
                        author_cand = before_journal[:last_comma].strip()

                        # Title should be reasonably long and start with capital
                        if title_cand and len(title_cand) > 10 and title_cand[0].isupper():
                            # Verify author looks like names (not too long, has uppercase)
                            if author_cand and len(author_cand) < 200 and any(c.isupper() for c in author_cand):
                                details['title'] = title_cand
                                details['author'] = author_cand

            # Pattern 7: Format "Author1, Author2, Title. Journal..."
            # Where author names and title are comma-separated, title ends with period before journal
            if 'title' not in details:
                # Look for pattern: text ending with `. Journal` or `. Volume`
                journal_match = re.search(r'\.\s+(?:Journal|Bull|Trans|Proc|Volume|Vol\.|Comm|Math\.)', cleaned_content)
                if journal_match:
                    # Everything before this is "author, author, title"
                    before_journal = cleaned_content[:journal_match.start()].strip()
                    # Find the last comma that might separate title from authors
                    # Title usually starts with capital letter after comma
                    comma_positions = [i for i, c in enumerate(before_journal) if c == ',']

                    for pos in reversed(comma_positions):
                        after_comma = before_journal[pos + 1:].strip()
                        # Check if this looks like a title (starts with capital, reasonably long)
                        if after_comma and after_comma[0].isupper() and len(after_comma) > 10:
                            # Check it's not just another author name (would be short, have initials)
                            # Titles typically don't have pattern like "A. B." at start
                            if not re.match(r'^[A-Z]\.\s*[A-Z]\.', after_comma):
                                details['title'] = after_comma
                                details['author'] = before_journal[:pos]
                                break

        # Try to extract year (4-digit number, typically in parentheses or at end)
        year_match = re.search(r'\((\d{4})\)|,?\s*(\d{4})\.?\s*$|\b(19|20)\d{2}\b', cleaned_content)
        if year_match:
            year = year_match.group(1) or year_match.group(2) or year_match.group(0)
            details['year'] = year

        # Clean up formatting in extracted fields
        for field in ['title', 'author']:
            if field in details:
                details[field] = HierarchicalParser._clean_formatting(details[field])

        # Final cleanup of title and author fields
        details.update(HierarchicalParser._clean_title_and_author(details))
        return details


    def _parse_thebibliography(self, buffer: Iterator[str]):
        """Parse the thebibliography environment and extract all bibitem entries.
        Args:
            buffer (Iterator[str]): The text buffer positioned after \\begin{thebibliography}.
        """
        collected_lines = []
        current_key = None
        current_label = None
        pending_bibitem_lines = []  # For accumulating multi-line \\bibitem commands

        for line in buffer:
            line = self._remove_comment(line).strip('\n').strip()

            if '\\end{thebibliography}' in line:
                # Process last collected bibitem if any
                if current_key and collected_lines:
                    self._add_bibitem_entry(current_key, current_label, collected_lines)
                break

            # Check if we're accumulating a multi-line \\bibitem command
            if pending_bibitem_lines:
                pending_bibitem_lines.append(line)
                combined = ' '.join(pending_bibitem_lines)
                # Check if we now have a complete \\bibitem[...]{...}
                match = self.BIBITEM_PATTERN.search(combined)
                if match:
                    # Process previous bibitem if any
                    if current_key and collected_lines:
                        self._add_bibitem_entry(current_key, current_label, collected_lines)

                    # Start new bibitem
                    current_label = match.group(1)
                    current_key = match.group(2)
                    collected_lines = []
                    pending_bibitem_lines = []

                    # Add content after \\bibitem{key}
                    remaining = combined[match.end():].strip()
                    if remaining:
                        collected_lines.append(remaining)
                elif ']' in combined and '{' in combined.split(']', 1)[-1]:
                    # We have ] and { after it but pattern didn't match - might be malformed, give up
                    pending_bibitem_lines = []
                # else: keep accumulating
                continue

            # Check for start of \\bibitem
            if '\\bibitem' in line:
                match = self.BIBITEM_PATTERN.search(line)
                if match:
                    # Complete \\bibitem on single line
                    # Process previous bibitem if any
                    if current_key and collected_lines:
                        self._add_bibitem_entry(current_key, current_label, collected_lines)

                    # Start new bibitem
                    current_label = match.group(1)
                    current_key = match.group(2)
                    collected_lines = []

                    # Add content after \\bibitem{key} on same line
                    remaining = line[match.end():].strip()
                    if remaining:
                        collected_lines.append(remaining)
                elif '\\bibitem[' in line and ']' not in line:
                    # Multi-line optional label - start accumulating
                    pending_bibitem_lines = [line]
                else:
                    # \\bibitem without optional label but incomplete?
                    # Try to handle \\bibitem{...} spanning lines
                    if '{' not in line or '}' not in line.split('{', 1)[-1]:
                        pending_bibitem_lines = [line]
            elif current_key:
                # Continue collecting content for current bibitem
                if line:
                    collected_lines.append(line)


    def _add_bibitem_entry(self, key: str, label: str | None, content_lines: list[str]):
        """Add a parsed bibitem entry to _references.
        Args:
            key (str): The bibitem key.
            label (str | None): The optional label.
            content_lines (list[str]): Lines of content.
        """
        content = ' '.join(content_lines).strip()
        details = self._parse_bibitem_content(content, label)

        self._references.append({
            'id': key,
            'type': 'misc',
            'details': details
        })


    def export_references(self, filter_by_citations: bool = True) -> list[dict[str, str | dict[str, str]]]:
        """Export the parsed references, optionally filtered by citations.
        Args:
            filter_by_citations (bool): If True, only return references that were cited.
        Returns:
            list: List of reference entries.
        """
        if filter_by_citations and self._cited_keys:
            return [ref for ref in self._references if ref['id'] in self._cited_keys]
        return self._references.copy()


    def _is_references_line(self, line: str) -> bool:
        """Check if line is a references/bibliography command.
        Args:
            line (str): The line to check.
        Returns:
            bool: True if line is a references command.
        """
        for pattern in self.REFERENCES_PATTERNS:
            if pattern.search(line):
                return True
        return False


    def _is_references_section(self, line: str) -> bool:
        """Check if line starts a references section.
        Args:
            line (str): The line to check.
        Returns:
            bool: True if line starts a references section.
        """
        return bool(self.REFERENCES_SECTION_PATTERN.search(line))


    def _extract_bracketed_content(self, text: str, buffer: Iterator[str]) -> tuple[str, str]:
        """Extract content from [...] brackets, handling nested braces inside.
        Handles cases like \\item[{\\bf H1}] where braces contain ].
        Args:
            text (str): The text starting with '['.
            buffer (Iterator[str]): The text buffer to read from.
        Returns:
            tuple: (extracted_content, remaining_line_after_closing_bracket)
        """
        text = text.lstrip()
        if not text.startswith('['):
            return '', text

        content = []
        depth_brace = 0  # Track {} nesting
        i = 1  # Skip opening [

        while i < len(text):
            c = text[i]
            if c == '{':
                depth_brace += 1
                content.append(c)
            elif c == '}':
                depth_brace -= 1
                content.append(c)
            elif c == ']' and depth_brace == 0:
                # Found closing bracket (not inside braces)
                return ''.join(content).strip(), text[i+1:]
            else:
                content.append(c)
            i += 1

        # Bracket not closed on this line, read more lines
        content.append(' ')
        lines_consumed = 0
        max_lines = 50  # Safety limit for malformed files with unclosed brackets
        for next_line in buffer:
            lines_consumed += 1
            if lines_consumed > max_lines:
                # Give up - likely malformed file with unclosed bracket
                break
            next_line = self._remove_comment(next_line).strip('\n')
            for j, c in enumerate(next_line):
                if c == '{':
                    depth_brace += 1
                    content.append(c)
                elif c == '}':
                    depth_brace -= 1
                    content.append(c)
                elif c == ']' and depth_brace == 0:
                    return ''.join(content).strip(), next_line[j+1:]
                else:
                    content.append(c)
            content.append(' ')

        # Reached end without closing - return what we have
        return ''.join(content).strip(), ''


    def _extract_braced_content(self, line: str, buffer: Iterator[str], start_pos: int = 0) -> tuple[str, str]:
        """Extract content from ALL consecutive brace groups, handling nested braces and multi-line content.
        For commands like \\abstract{ctx}{aims}{methods}{results}{conclusions}, extracts ALL brace contents.
        Args:
            line (str): The current line starting from the command.
            buffer (Iterator[str]): The text buffer to read from.
            start_pos (int): Position in line to start looking for braces.
        Returns:
            tuple: (extracted_content, remaining_line_after_braces)
        """
        text = line[start_pos:]
        all_contents = []
        max_brace_groups = 10  # Safety limit to prevent infinite loops

        while len(all_contents) < max_brace_groups:
            # Skip whitespace before brace
            text = text.lstrip()

            # Find opening brace
            brace_start = text.find('{')
            if brace_start == -1:
                # No brace in current text, try to read next line
                found_brace = False
                for next_line in buffer:
                    next_line = self._remove_comment(next_line).strip('\n').strip()
                    if not next_line:
                        continue
                    if next_line.startswith('{'):
                        text = next_line
                        found_brace = True
                        break
                    elif next_line.startswith('\\') or next_line.startswith('%'):
                        # Found a command or comment, stop looking for braces
                        break
                    else:
                        # Non-brace, non-command content, stop
                        break
                if not found_brace:
                    break
                continue

            # Extract content between matched braces
            depth = 0
            content_start = brace_start + 1
            content = []
            i = brace_start

            while i < len(text):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        content.append(text[content_start:i])
                        text = text[i+1:]
                        break
                i += 1
            else:
                # Brace not closed on this line, read more lines
                content.append(text[content_start:])
                lines_consumed = 0
                max_lines = 200  # Safety limit for malformed files with unclosed braces
                for next_line in buffer:
                    lines_consumed += 1
                    if lines_consumed > max_lines:
                        # Give up - likely malformed file with unclosed brace
                        text = ''
                        break
                    next_line = self._remove_comment(next_line).strip('\n')
                    close_pos = -1
                    for j, c in enumerate(next_line):
                        if c == '{':
                            depth += 1
                        elif c == '}':
                            depth -= 1
                            if depth == 0:
                                close_pos = j
                                break

                    if close_pos != -1:
                        content.append(next_line[:close_pos])
                        text = next_line[close_pos+1:]
                        break
                    else:
                        content.append(next_line)
                else:
                    text = ''

            extracted = ' '.join(c.strip() for c in content if c.strip())
            if extracted:
                all_contents.append(extracted)

        # Join ALL non-empty brace contents (for A&A style \abstract{context}{aims}{methods}{results}{conclusions})
        final_content = ' '.join(all_contents)
        return final_content, text


    def _extract_single_braced_content(self, line: str, buffer: Iterator[str]) -> tuple[str, str]:
        """Extract content from a SINGLE brace group, handling nested braces and multi-line content.
        Unlike extract_braced_content, this only extracts ONE brace group.
        Args:
            line (str): The current line starting with '{'.
            buffer (Iterator[str]): The text buffer to read from.
        Returns:
            tuple: (extracted_content, remaining_line_after_closing_brace)
        """
        text = line.lstrip()
        if not text.startswith('{'):
            return '', text

        depth = 0
        content_start = 1  # Skip opening brace
        content = []
        i = 0

        while i < len(text):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    content.append(text[content_start:i])
                    remaining = text[i+1:]
                    return ' '.join(c.strip() for c in content if c.strip()), remaining
            i += 1

        # Brace not closed on this line, read more lines
        content.append(text[content_start:])
        lines_consumed = 0
        max_lines = 200  # Safety limit for malformed files with unclosed braces
        for next_line in buffer:
            lines_consumed += 1
            if lines_consumed > max_lines:
                # Give up - likely malformed file with unclosed brace
                break
            next_line = self._remove_comment(next_line).strip('\n')
            for j, c in enumerate(next_line):
                if c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        content.append(next_line[:j])
                        remaining = next_line[j+1:]
                        return ' '.join(c.strip() for c in content if c.strip()), remaining
            content.append(next_line)

        # Reached end without closing - return what we have
        return ' '.join(c.strip() for c in content if c.strip()), ''


    def _extract_braced_content_from_lines(self, lines: list[str], start_idx: int) -> tuple[str, int]:
        """Extract braced content from a list of lines starting at a given index.
        Used for extracting preamble acks content.
        Args:
            lines (list[str]): List of lines to process.
            start_idx (int): Index to start from.
        Returns:
            tuple: (extracted_content, next_index_after_content)
        """
        content_chars = []
        depth = 0
        started = False

        for i in range(start_idx, len(lines)):
            line = self._remove_comment(lines[i])  # Remove comments

            for c in line:
                if c == '{':
                    if started:
                        content_chars.append(c)  # Include nested braces
                    depth += 1
                    started = True
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        # Found closing brace - return content
                        content = ''.join(content_chars).strip()
                        return content, i + 1
                    else:
                        content_chars.append(c)  # Include nested closing braces
                elif started and depth > 0:
                    content_chars.append(c)

            # Add space between lines
            if started and depth > 0:
                content_chars.append(' ')

        # Reached end without closing brace
        content = ''.join(content_chars).strip()
        return content, len(lines)


    def _extract_remaining_braced_content(self, text: str, buffer: Iterator[str]) -> str:
        """Extract content when we're already inside braces (opening { was consumed).
        Finds the matching closing brace, handling nested braces.
        Args:
            text (str): The text after the opening brace.
            buffer (Iterator[str]): The text buffer to read more lines from.
        Returns:
            str: The extracted content inside the braces.
        """
        content_parts = []
        depth = 1  # We're already inside one brace level

        # Process remaining text on current line
        i = 0
        while i < len(text):
            c = text[i]
            if c == '{':
                depth += 1
                content_parts.append(c)
            elif c == '}':
                depth -= 1
                if depth == 0:
                    # Found matching closing brace
                    return ''.join(content_parts).strip()
                content_parts.append(c)
            else:
                content_parts.append(c)
            i += 1

        # If we didn't find closing brace, continue reading from buffer
        if depth > 0:
            content_parts.append(' ')  # Add space between lines
            lines_consumed = 0
            max_lines = 200  # Safety limit for malformed files with unclosed braces
            for next_line in buffer:
                lines_consumed += 1
                if lines_consumed > max_lines:
                    # Give up - likely malformed file with unclosed brace
                    break
                next_line = self._remove_comment(next_line).strip('\n')
                for c in next_line:
                    if c == '{':
                        depth += 1
                        content_parts.append(c)
                    elif c == '}':
                        depth -= 1
                        if depth == 0:
                            return ''.join(content_parts).strip()
                        content_parts.append(c)
                    else:
                        content_parts.append(c)
                content_parts.append(' ')  # Add space between lines

        return ''.join(content_parts).strip()


    def _extract_display_math(self, line: str, buffer: Iterator[str], file_path: str | None = None) -> tuple[bool, str]:
        """Extract display math block from line and buffer.
        Handles both single-line and multi-line display math.
        Args:
            line (str): The current line to check.
            buffer (Iterator[str]): The text buffer to read from.
            file_path (str | None): Optional file path for context in warnings.
        Returns:
            tuple: (is_display_math, content)
        """
        # Check for single-line $$...$$
        match = self.DISPLAY_MATH_SINGLE_DOLLAR.search(line)
        if match:
            return True, match.group(1)

        # Check for single-line \[...\]
        match = self.DISPLAY_MATH_SINGLE_BRACKET.search(line)
        if match:
            return True, match.group(1)

        # Check for multi-line $$...$$
        match = self.DISPLAY_MATH_START_DOLLAR.search(line)
        if match:
            content_lines = [match.group(1)] if match.group(1) else []
            lines_consumed = 0
            for next_line in buffer:
                lines_consumed += 1
                next_line = self._remove_comment(next_line).strip('\n').strip()

                # Extract citations from the line
                self._extract_citations(next_line)

                end_match = self.DISPLAY_MATH_END_DOLLAR.search(next_line)
                if end_match:
                    if end_match.group(1):
                        content_lines.append(end_match.group(1))
                    break
                content_lines.append(next_line)
                # Safety limit
                if lines_consumed > 1000:
                    if not self._quiet:
                        logger.warning(f"Display math $$ consumed {lines_consumed} lines without closing "
                                       f"in file {file_path}" if file_path else '')
                    break
            return True, '\n'.join(content_lines)

        # Check for multi-line \[...\]
        match = self.DISPLAY_MATH_START_BRACKET.search(line)
        if match:
            content_lines = [match.group(1)] if match.group(1) else []
            lines_consumed = 0
            for next_line in buffer:
                lines_consumed += 1
                next_line = self._remove_comment(next_line).strip('\n').strip()

                # Extract citations from the line
                self._extract_citations(next_line)

                end_match = self.DISPLAY_MATH_END_BRACKET.search(next_line)
                if end_match:
                    if end_match.group(1):
                        content_lines.append(end_match.group(1))
                    break
                content_lines.append(next_line)
                # Safety limit
                if lines_consumed > 1000:
                    if not self._quiet:
                        logger.warning(f"Display math \\[ consumed {lines_consumed} lines without closing "
                                       f"in file {file_path}" if file_path else '')
                    break
            return True, '\n'.join(content_lines)

        return False, ''


    def _extract_full_content(self, env_name: str, buffer: Iterator[str]):
        """Extract full content of a LaTeX environment from a buffer.
        Args:
            env_name (str): The name of the LaTeX environment.
            buffer (Iterator[str]): The text buffer to read from.
        Returns:
            str: The full content of the environment.
        """
        content_lines = []
        end_pattern = re.compile(rf'\\end\{{{env_name}\*?\}}')
        for line in buffer:
            # Remove comments
            line = self._remove_comment(line).strip('\n').strip()

            # Skip empty lines
            if not line:
                continue

            # Extract citations from the line
            self._extract_citations(line)

            # Check for end tag
            if end_pattern.search(line):
                break
            content_lines.append(line)

        return '\n'.join(content_lines)


    def _process_environment(self, line: str, buffer: Iterator[str], cur_sentence_el: HierarchicalElement | None):
        """Process a LaTeX environment or sentence.
        Args:
            line (str): The current line to process.
            buffer (Iterator[str]): The text buffer to read from.
            cur_sentence_el: The current sentence element being built.
        Returns:
            (tuple[bool, str | None]): (True if environment processed, remaining content to process as sentence)
        """
        match_begin = self.BEGIN_PATTERN.search(line)
        if match_begin:
            if cur_sentence_el:
                self._handle_sentence_splitting(cur_sentence_el)

            env_name = match_begin.group(1)

            # Non-nesting environments are leaf nodes (block formulas, figures, algorithms)
            # additionally, skip environments are ignored entirely
            if env_name in self.NON_NESTING_ENVIRONMENTS + self.SKIP_ENVIRONMENTS:
                # Check if \end{env} is on the same line (single-line environment)
                end_pattern = re.compile(rf'\\end\{{{env_name}\*?\}}')
                end_match = end_pattern.search(line)
                if end_match:
                    # Extract content between \begin{...} and \end{...} on same line
                    content = line[match_begin.end():end_match.start()].strip()
                else:
                    # Multi-line environment - extract from buffer
                    content = self._extract_full_content(env_name, buffer)

                if env_name in self.SKIP_ENVIRONMENTS:
                    # Ignore content of skip environments
                    return (True, None)

                level = self.current_level() + 1
                element = HierarchicalElement(name=env_name, value=content, level=level)
                self._add_element(element, is_leaf=True)
                return (True, None)  # No remaining content for non-nesting envs
            # All other environments (theorem-like, abstract, lists, etc.) are structural
            else:
                level = self.current_level() + 1
                # Check for optional braced argument after \begin{env} (e.g., theorem title)
                remaining = line[match_begin.end():]
                env_title = ''
                if remaining.lstrip().startswith('{'):
                    # Check what's inside the brace to decide if it's a title or formatting
                    check_text = remaining.lstrip()[1:].lstrip()  # Skip opening brace and whitespace

                    # OLD-STYLE formatting commands: {\it text}, {\bf text}, {\rm text}
                    # These are followed by space/text, NOT a brace - skip as they format content, not title
                    old_style_cmds = ('\\it', '\\bf', '\\em', '\\rm', '\\sf', '\\tt', '\\sl', '\\sc')
                    is_old_style_formatting = False
                    for cmd in old_style_cmds:
                        if check_text.startswith(cmd):
                            # Check if followed by space/text (old-style) vs brace (would be nested)
                            after_cmd = check_text[len(cmd):]
                            if not after_cmd.lstrip().startswith('{'):
                                is_old_style_formatting = True
                                break

                    # \label{...} and \normalfont should also be skipped (not a title)
                    skip_cmds = ('\\label', '\\normalfont')
                    is_skip_cmd = any(check_text.startswith(cmd) for cmd in skip_cmds)

                    # Extract as title if NOT old-style formatting and NOT a skip command
                    # This allows: {\textbf{Title}}, {\cite[ref]{key}}, {Plain Title}
                    if not is_old_style_formatting and not is_skip_cmd:
                        env_title, remaining = self._extract_single_braced_content(remaining.lstrip(), buffer)
                element = HierarchicalElement(name=env_name, value=env_title, level=level)
                self._add_element(element)
                # Return remaining content after \\begin{env} or {title} to be processed as sentence
                remaining_content = remaining.strip() if remaining else None
                return (True, remaining_content if remaining_content else None)

        match_end = self.END_PATTERN.search(line)
        if match_end:
            if cur_sentence_el:
                self._handle_sentence_splitting(cur_sentence_el)

            env_name = match_end.group(1)
            if env_name in self.LIST_ENVIRONMENTS and self.current_parent() and self.current_parent().name == 'item':
                self._pop_parent()
            if self.current_parent() and env_name == self.current_parent().name:
                self._pop_parent()
            return (True, None)

        return (False, None)


    def _process_sentence(self, line: str, cur_sentence_el: HierarchicalElement | None):
        """Process a regular sentence line.
        Args:
            line (str): The current line to process.
            cur_sentence_el (HierarchicalElement | None): The current sentence element.
        Returns:
            HierarchicalElement: The updated current sentence element.
        """
        # Extract citations from the line
        self._extract_citations(line)

        if cur_sentence_el:
            # Append to current sentence element
            cur_sentence_el.value += ' ' + line
        else:
            # Create a new sentence element
            line = HierarchicalParser._clean_formatting(line)
            level = self.current_level() + 1
            cur_sentence_el = HierarchicalElement(name='sentence', value=line, level=level)
            self._add_element(cur_sentence_el, is_leaf=True)
        return cur_sentence_el


    def _handle_sentence_splitting(self, cur_sentence_el: HierarchicalElement):
        """Split the current sentence element into multiple sentence elements.
        Args:
            cur_sentence_el (HierarchicalElement): The current sentence element to split.
        """
        # Preprocess: replace LaTeX line breaks \\\\ with newline for cleaner splitting
        text = cur_sentence_el.value.replace('\\\\', '\n')

        # Split current sentence into multiple sentences
        sentences = self._split_sentences(text)
        if sentences:
            cur_sentence_el.value = sentences[0]
            # Update the stored element value in _elements dict
            self._elements[cur_sentence_el.id] = sentences[0]
            for sentence in sentences[1:]:
                sentence_el = HierarchicalElement(name='sentence', value=sentence,
                                                  level=cur_sentence_el.level)
                self._add_element(sentence_el, is_leaf=True)


    def _process_preamble_acks(self):
        """Process acknowledgements found in preamble and add them to the document."""
        for content in self._preamble_acks:
            element = HierarchicalElement(name='acks')
            self._add_element(element)
            if content:
                sentences = self._split_sentences(content)
                for sentence in sentences:
                    sentence_el = HierarchicalElement(name='sentence', value=sentence,
                                                      level=self.current_level() + 1)
                    self._add_element(sentence_el, is_leaf=True)
            # Pop acks parent to return to document level
            self._pop_parent()


    def _handle_inclusion_command_match(self, root_dir: str, match: re.Match, file_dir: str = None):
        """Handle regex match for LaTeX file inclusion commands.
        Args:
            root_dir (str): The root directory of the LaTeX file.
            match (re.Match): The regex match object.
        Returns:
            (str or None): The resolved file path, or None if the file should be ignored.
        """
        if file_dir:
            match_dir = match.group(1)
            match_file = match.group(2)
            sub_file_path = os.path.join(file_dir, match_dir, match_file)
        else:
            match_file = match.group(1)
            sub_file_path = os.path.join(root_dir, match_file)

        # Skip if file name starts with '\' or '#' (macro)
        if os.path.basename(sub_file_path).startswith(('\\', '#')):
            if not self._quiet:
                logger.warning('Skip file path using macro', sub_file_path)
            return None

        # Handle missing extension
        sub_file_path = HierarchicalParser._handle_missing_extension(sub_file_path)
        if not sub_file_path:
            return None

        # Handle case-insensitive file paths
        sub_file_path = HierarchicalParser._handle_case_insensitive_path(sub_file_path)

        return os.path.normpath(sub_file_path)


    def parse(self, file_path: str, root_dir: str):
        """Parse a LaTeX file and extract hierarchical elements.
        Args:
            file_path (str): The path to the LaTeX file to parse.
            root_dir (str): The root directory for resolving included files.
        Returns:
            (dict or None): A dictionary containing 'elements' and 'hierarchy'
            representing the parsed structure, or None if parsing failed.
        """
        cur_sentence_el = None
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()

            # First pass: scan preamble for title and acks before \begin{document}
            doc_start_idx = 0
            for i, raw in enumerate(lines):
                line = self._remove_comment(raw).strip()
                if r'\begin{document}' in line:
                    doc_start_idx = i
                    break

                # Check for title in preamble
                match_title = self.TITLE_PATTERN.search(line)
                if match_title:
                    remaining = line[match_title.end():]
                    # Skip optional [short title] if present
                    if remaining.lstrip().startswith('['):
                        bracket_end = remaining.find(']')
                        if bracket_end != -1:
                            remaining = remaining[bracket_end + 1:]
                    # Extract {title}
                    if remaining.lstrip().startswith('{'):
                        title_content, _ = self._extract_braced_content_from_lines(lines, i)
                        self._preamble_title = title_content

                # Check for acks in preamble
                match_ack = self.ACK_PATTERN.search(line)
                if match_ack:
                    matched_text = match_ack.group(0)
                    remaining = line[match_ack.end():].strip()
                    # Check if { was in match, in remaining, or on next line
                    has_brace = ('{' in matched_text or '{' in remaining or
                                 (i + 1 < len(lines) and '{' in lines[i + 1]))
                    if has_brace:
                        # Has braced content
                        content, _ = self._extract_braced_content_from_lines(lines, i)
                        self._preamble_acks.append(content)
                    else:
                        self._preamble_acks.append('')

            # Second pass: parse document content
            buffer = iter(lines[doc_start_idx:])
            for raw in buffer:
                # Remove comments
                line = self._remove_comment(raw).strip('\n').strip()

                # Skip empty lines
                if not line:
                    continue

                # Track document environment
                if line.startswith(r'\begin{document}'):
                    self._add_element(HierarchicalElement(name='document', value=''))
                    # Add preamble title after document element is created
                    if self._preamble_title:
                        title_el = HierarchicalElement(name='title', value=self._preamble_title)
                        self._add_element(title_el, is_leaf=True)
                    # Add preamble acks after document element is created
                    if self._preamble_acks:
                        self._process_preamble_acks()
                    continue
                # Stop processing at the end of document environment
                elif line.startswith(r'\end{document}'):
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                    break

                # Skip lines outside document environment
                if not self.current_parent():
                    continue

                # Check for references section (to skip)
                if self._is_references_section(line):
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None
                    self._skip_until_section = True
                    continue

                # Check for thebibliography environment - parse references
                if r'\begin{thebibliography}' in line:
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None
                    # Parse bibitem entries from this environment
                    self._parse_thebibliography(buffer)
                    continue

                # Handle \bibliography{} command - import .bib files
                bib_match = self.BIBLIOGRAPHY_PATTERN.search(line)
                if bib_match:
                    bib_files = bib_match.group(1).split(',')
                    for bib_file in bib_files:
                        bib_file = bib_file.strip()
                        bib_path = os.path.join(root_dir, bib_file)
                        refs = HierarchicalParser.parse_bib_file(bib_path)
                        if refs:
                            self._references = refs
                    continue

                # Skip references/bibliography commands
                if self._is_references_line(line):
                    continue

                # Skip formatting/structural commands (maketitle, label, etc.)
                if self.SKIP_COMMANDS_PATTERN.match(line):
                    continue

                # Skip metadata commands (author, affiliation, etc. in REVTeX style)
                if self.METADATA_PATTERN.match(line):
                    continue

                # Skip incomplete formatting lines (e.g., just "{\bf" on a line)
                if self.INCOMPLETE_FORMAT_PATTERN.match(line):
                    continue

                # If we're in references section, check if we hit a new section or end of thebibliography
                if self._skip_until_section:
                    if r'\end{thebibliography}' in line or r'\end{document}' in line:
                        self._skip_until_section = False
                        continue
                    match_section = self.SECTIONING_PATTERN.search(line)
                    if match_section:
                        # Found a new section, stop skipping
                        self._skip_until_section = False
                    else:
                        # Still in references, skip this line
                        continue

                # Process external file inclusion commands
                sub_file_path = ''
                match_input = self.INPUT_PATTERN.search(line)
                if match_input:
                    sub_file_path = self._handle_inclusion_command_match(root_dir, match_input)
                match_import = self.IMPORT_PATTERN.search(line)
                if match_import:
                    sub_file_path = self._handle_inclusion_command_match(root_dir, match_import, os.path.dirname(file_path))
                if any([match_input, match_import]):
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None
                    # Skip if no valid sub file path
                    if not sub_file_path:
                        continue
                    # Recursively parse the sub file
                    self.parse(sub_file_path, root_dir)
                    continue

                # Process display math ($$...$$ or \[...\]) as block formulas
                double_dolar_count = line.count('$$')
                text_before = '$$'.join(line.split('$$')[:-1])
                single_dolar_count = text_before.count('$') + (cur_sentence_el.value.count('$') if cur_sentence_el else 0)
                if double_dolar_count % 2 == 0 \
                    or (double_dolar_count % 2 == 1 and single_dolar_count % 2 == 0):
                    is_display_math, math_content = self._extract_display_math(line, buffer, file_path)
                    if is_display_math:
                        if cur_sentence_el:
                            self._handle_sentence_splitting(cur_sentence_el)
                            cur_sentence_el = None
                        level = self.current_level() + 1
                        element = HierarchicalElement(name='displaymath', value=math_content, level=level)
                        self._add_element(element, is_leaf=True)
                        continue
                if double_dolar_count % 2 == 1 and single_dolar_count % 2 == 1:
                    # Insert a space to avoid mis-parsing inline math as display math
                    line = line.replace('$$', '$ $')

                # Process title command (handles \title in document body, e.g., REVTeX style)
                match_title = self.TITLE_PATTERN.search(line)
                if match_title:
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None

                    remaining = line[match_title.end():]

                    # Skip optional [short title] if present
                    if remaining.lstrip().startswith('['):
                        _, remaining = self._extract_bracketed_content(remaining.lstrip(), buffer)

                    # Extract the main {title} with proper multiline/nested brace handling
                    title = ''
                    if remaining.lstrip().startswith('{'):
                        title, _ = self._extract_single_braced_content(remaining.lstrip(), buffer)
                        title = HierarchicalParser._clean_formatting(title)

                    element = HierarchicalElement(name='title', value=title)
                    self._add_element(element, is_leaf=True)
                    continue

                # Process sectioning command (with proper handling of optional args and multiline titles)
                match_section = self.SECTIONING_PATTERN.search(line)
                if match_section:
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None

                    section_name = match_section.group(1)
                    remaining = line[match_section.end():]

                    # Skip optional [short title] if present
                    if remaining.lstrip().startswith('['):
                        _, remaining = self._extract_bracketed_content(remaining.lstrip(), buffer)

                    # Extract the main {title} with proper multiline/nested brace handling
                    title = ''
                    if remaining.lstrip().startswith('{'):
                        title, _ = self._extract_single_braced_content(remaining.lstrip(), buffer)

                    element = HierarchicalElement(name=section_name, value=title)
                    self._add_element(element)
                    continue

                # Process abstract command (not environment)
                match_abstract = self.ABSTRACT_CMD_PATTERN.search(line)
                if match_abstract:
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None

                    element = HierarchicalElement(name='abstract')
                    self._add_element(element)

                    remaining = line[match_abstract.end():]

                    # Skip optional [Abstract] if present
                    if remaining.lstrip().startswith('['):
                        _, remaining = self._extract_bracketed_content(remaining.lstrip(), buffer)

                    # Extract braced content (handles multiple brace groups for A&A style)
                    if remaining.lstrip().startswith('{') or '{' in remaining:
                        content, _ = self._extract_braced_content(remaining, buffer, 0)
                        if content:
                            cur_sentence_el = self._process_sentence(content, cur_sentence_el)
                    continue

                # Process acknowledgements command
                match_ack = self.ACK_PATTERN.search(line)
                if match_ack:
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None

                    element = HierarchicalElement(name='acks')
                    self._add_element(element)

                    # Check if { was in the matched text or in remaining
                    matched_text = match_ack.group(0)
                    remaining = line[match_ack.end():].strip()
                    if '{' in matched_text:
                        # The { was already consumed by the pattern, so remaining is already inside braces
                        # We need to extract until the matching closing brace
                        content = self._extract_remaining_braced_content(remaining, buffer)
                        if content:
                            cur_sentence_el = self._process_sentence(content, cur_sentence_el)
                    elif '{' in remaining:
                        content, _ = self._extract_braced_content(remaining, buffer, 0)
                        if content:
                            cur_sentence_el = self._process_sentence(content, cur_sentence_el)
                    continue

                # Process appendix command (with optional [title] or {title})
                match_appendix = self.APPENDIX_PATTERN.search(line)
                if match_appendix:
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None

                    remaining = line[match_appendix.end():]
                    appendix_title = ''

                    # Check for optional [title]
                    if remaining.lstrip().startswith('['):
                        appendix_title, remaining = self._extract_bracketed_content(remaining.lstrip(), buffer)
                    # Check for {title}
                    elif remaining.lstrip().startswith('{'):
                        appendix_title, remaining = self._extract_single_braced_content(remaining.lstrip(), buffer)

                    element = HierarchicalElement(name='appendix', value=appendix_title)
                    self._add_element(element)
                    continue

                # Process item command (with proper handling of nested braces in labels)
                match_item = self.ITEM_PATTERN.search(line)
                if match_item:
                    if cur_sentence_el:
                        self._handle_sentence_splitting(cur_sentence_el)
                        cur_sentence_el = None

                    remaining = line[match_item.end():]
                    item_label = ''

                    # Extract label from [...] if present, handling nested braces
                    if remaining.lstrip().startswith('['):
                        item_label, remaining = self._extract_bracketed_content(remaining.lstrip(), buffer)

                    if self.current_parent() and self.current_parent().name == 'item':
                        level = self.current_level()
                    else:
                        level = self.current_level() + 1
                    element = HierarchicalElement(name='item', value=item_label, level=level)
                    self._add_element(element)

                    # Process remaining content after the item label
                    item_content = remaining.strip()
                    if item_content:
                        env_handled, env_remaining = self._process_environment(item_content, buffer, cur_sentence_el)
                        if env_handled:
                            cur_sentence_el = None
                            if env_remaining:
                                cur_sentence_el = self._process_sentence(env_remaining, cur_sentence_el)
                            continue
                        cur_sentence_el = self._process_sentence(item_content, cur_sentence_el)
                    continue

                # Process environment
                env_handled, env_remaining = self._process_environment(line, buffer, cur_sentence_el)
                if env_handled:
                    cur_sentence_el = None
                    # Process any remaining content on same line as sentence
                    if env_remaining:
                        cur_sentence_el = self._process_sentence(env_remaining, cur_sentence_el)
                    continue

                # Process regular sentence
                if self.current_parent() and self.current_parent().name == 'acks':
                    line = line.rstrip('}')
                    if not line:
                        continue
                cur_sentence_el = self._process_sentence(line, cur_sentence_el)

        except Exception as e:
            if not self._quiet:
                logger.error(f'Failed to read file {file_path}', exc_info=e)
            return None

        return {
            'elements': self._elements,
            'hierarchy': self._hierarchy
        }


    def _is_false_positive_split(self, sentence: str) -> bool:
        """Determine if a sentence is likely a false positive split.
        Args:
            sentence (str): The sentence to check.
        Returns:
            bool: True if likely a false positive, False otherwise.
        """
        sentence = sentence.strip()

        # Too short - likely not a complete sentence
        if len(sentence) < 5:
            return True

        # Starts with lowercase - only consider it false positive if also SHORT
        # Long sentences starting with lowercase (e.g., "where $D=...$") are valid continuations
        if sentence and sentence[0].islower() and len(sentence) < 30:
            return True

        # Just a number or symbol
        if not any(c.isalpha() for c in sentence):
            return True

        return False


    def _merge_false_positive_splits(self, sentences: list[str]) -> list[str]:
        """Merge false positive sentence splits with adjacent sentences.
        Args:
            sentences (list[str]): List of split sentences.
        Returns:
            list[str]: List of merged sentences.
        """
        if not sentences:
            return sentences

        merged = []
        i = 0
        while i < len(sentences):
            current = sentences[i].strip()

            if not current:
                i += 1
                continue

            # Check if current is a false positive
            while i < len(sentences) - 1 and self._is_false_positive_split(current):
                # Merge with next sentence
                next_sent = sentences[i + 1].strip()
                current = current + ' ' + next_sent
                i += 1

            if current:
                merged.append(current)
            i += 1

        return merged


    def _split_sentences(self, text: str):
        """Split text into sentences based on punctuation with heuristics.
        Args:
            text (str): The text to split.
        Returns:
            list: A list of sentences.
        """
        if not text:
            return []

        all_sentences = []

        # First split on newlines (which come from \\\\ preprocessing)
        parts = text.split('\n')

        for part in parts:
            part = part.strip()
            if not part:
                continue

            sentences = []
            current_start = 0
            i = 0
            in_math = False  # Track if we're inside inline math $...$

            while i < len(part):
                # Track inline math mode (single $, not $$)
                if part[i] == '$':
                    # Check if it's $$ (display math) - skip both chars
                    if i + 1 < len(part) and part[i + 1] == '$':
                        i += 2
                        continue
                    # Single $ toggles inline math mode
                    in_math = not in_math
                    i += 1
                    continue

                # Skip sentence splitting inside math mode
                if in_math:
                    i += 1
                    continue

                # Look for sentence-ending punctuation
                if part[i] in '.!?':
                    # Check if this is followed by whitespace and capital letter (potential boundary)
                    if i + 1 < len(part) and part[i + 1:].lstrip():
                        remaining = part[i + 1:].lstrip()
                        # Skip closing punctuation/braces that may follow the period
                        skip_chars = '}])"\''
                        j = 0
                        while j < len(remaining) and remaining[j] in skip_chars:
                            j += 1
                        # Skip whitespace after closing punctuation
                        while j < len(remaining) and remaining[j].isspace():
                            j += 1
                        # Skip LaTeX formatting commands and opening braces
                        while j < len(remaining):
                            if remaining[j] == '\\':
                                # Skip backslash and following command name
                                j += 1
                                while j < len(remaining) and remaining[j].isalnum():
                                    j += 1
                            elif remaining[j] in ' \t{':
                                j += 1
                            else:
                                break
                        # Now check if we have a capital letter (new sentence start)
                        if j < len(remaining) and remaining[j].isupper():
                            # Check if it's a true sentence boundary
                            if self._is_valid_split_point(part, i):
                                # Calculate where the next sentence starts
                                next_start = i + 1
                                while next_start < len(part) and (part[next_start].isspace() or part[next_start] in skip_chars):
                                    next_start += 1

                                sentence = part[current_start:next_start].strip()
                                if sentence:
                                    sentences.append(sentence)
                                current_start = next_start
                                i = next_start
                                continue
                i += 1

            # Add the last sentence from this part
            if current_start < len(part):
                sentence = part[current_start:].strip()
                if sentence:
                    sentences.append(sentence)

            # Merge false positives within this part
            sentences = self._merge_false_positive_splits(sentences)
            all_sentences.extend(sentences)

        # Clean up: remove trailing \\\\ from sentences
        all_sentences = [s.rstrip('\\').strip() for s in all_sentences]
        # Filter out empty sentences after cleanup
        all_sentences = [s for s in all_sentences if s]
        # Clean LaTeX formatting from sentences
        all_sentences = [HierarchicalParser._clean_formatting(s) for s in all_sentences]

        return all_sentences


    def _is_valid_split_point(self, text: str, pos: int) -> bool:
        """Check if position is a valid sentence split point.
        Args:
            text (str): The full text.
            pos (int): Position of the punctuation mark.
        Returns:
            bool: True if this is a valid split point.
        """
        if pos <= 0:
            return False

        # Get the word before the punctuation
        before_pos = pos - 1
        while before_pos >= 0 and text[before_pos].isspace():
            before_pos -= 1

        if before_pos < 0:
            return False

        # Extract the word before punctuation
        word_end = before_pos
        word_start = word_end
        while word_start > 0 and (text[word_start - 1].isalpha() or text[word_start - 1] == '.'):
            word_start -= 1

        potential_abbrev = text[word_start:word_end + 1].lower().rstrip('.')

        # Single letter followed by period is likely an initial (e.g., "J.", "M.")
        if len(potential_abbrev) == 1 and potential_abbrev.isalpha():
            return False

        # Extract the word before punctuation
        # Check if it's a known abbreviation
        if potential_abbrev in self.ABBREVIATIONS:
            return False

        # Check if it's a decimal number (digit.digit)
        if before_pos >= 0 and text[before_pos].isdigit():
            if pos + 1 < len(text) and text[pos + 1].isdigit():
                return False

        return True


    def _remove_comment(self, line: str) -> str:
        """Remove LaTeX comment from a line, preserving escaped \\% symbols.
        Args:
            line (str): The line to process.
        Returns:
            str: The line with comments removed.
        """
        pos = 0
        while True:
            pos = line.find('%', pos)
            if pos == -1:
                # No more '%' found, return the whole line
                return line
            # Check if preceded by backslash
            if pos == 0 or line[pos - 1] != '\\':
                return line[:pos]
            # If escaped, continue searching from the next position
            pos += 1


    @staticmethod
    def parse_bib_file(file_path: str):
        """Parse a .bib file and extract reference entries.
        Args:
            file_path (str): The path to the .bib file.
        Returns:
            list: A list of reference entries as dictionaries.
        """
        # Normalize file path
        file_path = os.path.normpath(file_path)

        # Try adding .bib extension
        if not file_path.endswith('.bib'):
            file_path += '.bib'

        if not os.path.exists(file_path):
            if not HierarchicalParser._quiet:
                logger.warning(f'Bibliography file not found: {file_path}')
            return

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            if len(content) > 30_000_000:
                if not HierarchicalParser._quiet:
                    logger.warning(f'Bibliography file {file_path} is too large (>30MB). '
                                    'The parser may run out of memory or take a long time to process.')
        except Exception as e:
            if not HierarchicalParser._quiet:
                logger.warning(f'Failed to read bibliography file {file_path}: {e}')
            return

        # Parse BibTeX entries
        # Pattern: @type{key, field1 = {value1}, field2 = "value2", ...}
        entry_pattern = re.compile(
            r'@(' + '|'.join(HierarchicalParser.BIB_ENTRY_TYPES) + r')\s*\{\s*([^,]+)\s*,',
            re.IGNORECASE
        )

        refs: list[dict[str, str | dict[str, str]]] = []
        pos = 0
        while pos < len(content):
            match = entry_pattern.search(content, pos)
            if not match:
                break

            entry_type = match.group(1).lower()
            entry_key = match.group(2).strip()

            # Find the matching closing brace for this entry
            brace_start = match.end() - 1  # Position of opening brace after @type
            # Actually, we need to find the { after @type
            brace_pos = content.find('{', match.start())
            if brace_pos == -1:
                pos = match.end()
                continue

            # Extract content between braces
            depth = 1
            i = brace_pos + 1
            while i < len(content) and depth > 0:
                if content[i] == '{':
                    depth += 1
                elif content[i] == '}':
                    depth -= 1
                i += 1

            entry_content = content[brace_pos + 1:i - 1]
            pos = i

            # Parse fields from entry content
            details = HierarchicalParser._parse_bib_fields(entry_content, entry_key)
            details = HierarchicalParser._clean_title_and_author(details)

            refs.append({
                'id': entry_key,
                'type': entry_type,
                'details': details
            })

        return refs


    @staticmethod
    def _parse_bib_fields(content: str, entry_key: str) -> dict[str, str]:
        """Parse BibTeX fields from entry content.
        Args:
            content (str): The content inside the BibTeX entry braces (after key,).
            entry_key (str): The entry key (to skip in parsing).
        Returns:
            dict: Dictionary of field names to values.
        """
        fields = {}

        # Remove the entry key part if present at the beginning
        content = content.strip()
        if content.startswith(entry_key):
            content = content[len(entry_key):].lstrip(',').strip()

        # Pattern for field = value
        # Value can be: {braced}, "quoted", or bare (number/macro)
        field_pattern = re.compile(r'(\w+)\s*=\s*')

        pos = 0
        while pos < len(content):
            match = field_pattern.search(content, pos)
            if not match:
                break

            field_name = match.group(1).lower()
            value_start = match.end()

            # Skip whitespace
            while value_start < len(content) and content[value_start].isspace():
                value_start += 1

            if value_start >= len(content):
                break

            # Determine value type and extract
            if content[value_start] == '{':
                # Braced value
                value, end_pos = HierarchicalParser._extract_braced_bib_value(content, value_start)
            elif content[value_start] == '\"':
                # Quoted value
                value, end_pos = HierarchicalParser._extract_quoted_bib_value(content, value_start)
            else:
                # Bare value (number or macro)
                value, end_pos = HierarchicalParser._extract_bare_bib_value(content, value_start)

            if value is not None:
                # Clean up LaTeX formatting in the value
                # value = value
                fields[field_name] = HierarchicalParser._clean_formatting(value)
                pos = end_pos
            else:
                pos = value_start + 1

        return fields


    @staticmethod
    def _extract_braced_bib_value(content: str, start: int) -> tuple[str | None, int]:
        """Extract braced value from BibTeX content.
        Args:
            content (str): The content string.
            start (int): Position of opening brace.
        Returns:
            tuple: (extracted_value, end_position)
        """
        if content[start] != '{':
            return None, start

        depth = 1
        i = start + 1
        while i < len(content) and depth > 0:
            if content[i] == '{':
                depth += 1
            elif content[i] == '}':
                depth -= 1
            elif content[i] == '\\' and i + 1 < len(content):
                i += 1  # Skip escaped character
            i += 1

        value = content[start + 1:i - 1]
        # Skip trailing comma or whitespace
        while i < len(content) and content[i] in ', \t\n':
            i += 1
        return value, i


    @staticmethod
    def _extract_quoted_bib_value(content: str, start: int) -> tuple[str | None, int]:
        """Extract quoted value from BibTeX content.
        Args:
            content (str): The content string.
            start (int): Position of opening quote.
        Returns:
            tuple: (extracted_value, end_position)
        """
        if content[start] != '"':
            return None, start

        i = start + 1
        while i < len(content):
            if content[i] == '"' and content[i - 1] != '\\':
                break
            i += 1

        value = content[start + 1:i]
        i += 1  # Skip closing quote
        # Skip trailing comma or whitespace
        while i < len(content) and content[i] in ', \t\n':
            i += 1
        return value, i


    @staticmethod
    def _extract_bare_bib_value(content: str, start: int) -> tuple[str | None, int]:
        """Extract bare value (number or macro) from BibTeX content.
        Args:
            content (str): The content string.
            start (int): Position to start extraction.
        Returns:
            tuple: (extracted_value, end_position)
        """
        i = start
        while i < len(content) and content[i] not in ',}\n':
            i += 1
        value = content[start:i].strip()
        # Skip trailing comma or whitespace
        while i < len(content) and content[i] in ', \t\n':
            i += 1
        return value if value else None, i


    @staticmethod
    def _extract_and_replace_braced(result: str, pattern: re.Pattern, max_iterations=50) -> str:
        """Helper function to extract content from braced commands and replace in result.
        Args:
            result (str): The string to process.
            pattern (re.Pattern): The regex pattern to match.
            max_iterations (int): Maximum iterations to prevent infinite loops.
        Returns:
            str: The updated result string.
        """
        iteration = 0
        while iteration < max_iterations:
            match = pattern.search(result)
            if not match:
                break

            start = match.start()
            content_start = match.end()

            # Find matching closing brace
            depth = 1
            i = content_start
            while i < len(result) and depth > 0:
                if result[i] == '{':
                    depth += 1
                elif result[i] == '}':
                    depth -= 1
                i += 1

            if depth == 0:
                content = result[content_start:i - 1]
                result = result[:start] + content + result[i:]
            else:
                content = result[content_start:]
                result = result[:start] + content
            iteration += 1
        return result


    @staticmethod
    def _clean_formatting(text: str) -> str:
        """Remove unnecessary LaTeX formatting commands while preserving content.
        Handles commands like \\textbf{}, \\emph{}, \\textit{}, {\\bf }, {\\it }, etc.
        Args:
            text (str): The text containing LaTeX formatting commands.
        Returns:
            str: Cleaned text with formatting commands removed.
        """
        if not text:
            return text

        result = text
        max_iterations = 50

        # Pattern 0: Remove REVTeX bibitem markers (no content to keep)
        result = re.sub(r'\\BibitemOpen\b', '', result)
        result = re.sub(r'\\BibitemShut\s*\{[^}]*\}', '', result)
        result = re.sub(r'\\bibitem\s*Open\b', '', result)

        # Pattern 0a: Remove IEEE bibliography interword spacing markers
        result = re.sub(r'\\BIBentry(?:ALT|STD)interwordspacing\b', '', result)

        # Pattern 0b: \href{url}{text} - two brace groups, keep second (the display text)
        href_pattern = re.compile(r'\\href\s*\{[^}]*\}\s*\{')
        result = HierarchicalParser._extract_and_replace_braced(result, href_pattern, max_iterations=max_iterations)

        # Pattern 0c: \bibfield{type}{content} - two brace groups, keep second (the content)
        # Also handles \bibinfo{type}{content}
        bibfield_pattern = re.compile(r'\\(?:bibfield|bibinfo)\s*\{[^}]*\}\s*\{')
        result = HierarchicalParser._extract_and_replace_braced(result, bibfield_pattern, max_iterations=max_iterations)

        # Pattern 1a: \footnote[optional]{content} style - extract content from braces and put in "(...)"
        result = re.sub(r'\s*\\footnote\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}\s*', r' (\1) ', result)

        # Pattern 1b: \cite_command[optional]{content} style - replace with content in parentheses
        result = re.sub(r'\s*\\cite(?:p|t|alp|alt)?\*?\s*(?:\[[^\]]*\])?\s*\{(.+?)\}\s*', r' [\1] ', result)

        # Pattern 1c: \command[optional]{content} style - \textls[-10]{}, etc.
        # Commands with optional arguments in brackets before braces
        cmd_opt_brace_pattern = re.compile(
            r'\\(?:textls|textsuperscript|textsubscript)\s*(?:\[[^\]]*\])?\s*\{'
        )
        result = HierarchicalParser._extract_and_replace_braced(result, cmd_opt_brace_pattern, max_iterations=max_iterations)

        # Pattern 1d: \command{content} style - extract content from single brace group
        # Includes: \textbf{}, \emph{}, \citenamefont{}, \bibnamefont{}, \bibfnamefont{}, etc.
        cmd_brace_pattern = re.compile(
            r'\\(?:textbf|textit|textrm|textsf|texttt|textsl|textsc|emph|underline|mbox|hbox|text|textls|'
            r'citenamefont|bibnamefont|bibfnamefont|natexlab|relax|doititle|ce|enquote|uppercase)\s*\{'
        )
        result = HierarchicalParser._extract_and_replace_braced(result, cmd_brace_pattern, max_iterations=max_iterations)

        # Pattern 2: {\command content} style - {\bf text}, {\it text}, {\em text}, etc.
        # These commands apply until the closing brace
        old_style_pattern = re.compile(
            r'\{\\(?:bf|it|em|rm|sf|tt|sl|sc|bfseries|itshape|mdseries|upshape|slshape|scshape|normalfont)\s+'
        )
        result = HierarchicalParser._extract_and_replace_braced(result, old_style_pattern, max_iterations=max_iterations)

        # Pattern 2b: Incomplete old-style at end - just {\bf or {\it etc. (no content or closing brace)
        # Remove these orphan command starts
        result = re.sub(r'\{\\(?:bf|it|em|rm|sf|tt|sl|sc|bfseries|itshape|mdseries|upshape|slshape|scshape|normalfont)\s*$', '', result)

        # Pattern 3: Simple command replacements (no braces)
        # \/, \@, \,, \;, \!, \>, \<, etc. - spacing commands
        result = re.sub(r'\\[/@,;!><]', '', result)

        # Pattern 3b: \and -> "and"
        result = re.sub(r'\\and\b', 'and', result)

        # Pattern 3c: \%, \&, \_, \# -> literal characters
        result = re.sub(r'\\%', '%', result)
        result = re.sub(r'\\&', '&', result)
        result = re.sub(r'\\_', '_', result)
        result = re.sub(r'\\#', '#', result)

        # Pattern 3d: \textquoteright{} and \textquoteleft{} -> apostrophe
        result = re.sub(r'\\(?:textquoteright|textquoteleft)', '\'', result)

        # Pattern 3e: \textemdash and \textendash -> dash
        result = re.sub(r'\\(?:textemdash|textendash)', '-', result)

        # Pattern 3f: \textbar -> vertical bar
        result = re.sub(r'\\textbar', '|', result)

        # Pattern 3g: \textquotedblleft and \textquotedblright -> double quote
        result = re.sub(r'\\(?:textquotedblleft|textquotedblright)', '"', result)

        # Pattern 3h: \LaTeX -> LaTeX
        result = re.sub(r'\\LaTeX\b', 'LaTeX', result)

        # Pattern 4: \\ (line break) -> space
        result = re.sub(r'\s*\\\\\s*', ' ', result)

        # Pattern 4b: \  (backslash space) -> space
        result = re.sub(r'\\ ', ' ', result)

        # Pattern 5: ~ (non-breaking space) -> space
        result = re.sub(r'~', ' ', result)

        # Pattern 6: Remove \label{...}
        result = re.sub(r'\\label\{[^}]*\}', '', result)

        # Pattern 7: Remove empty braces {}
        result = re.sub(r'\{\}', '', result)

        # Pattern 8: Remove remaining solo braces that just group content
        # Only remove if they don't contain commands
        # e.g., {word} -> word, but keep {\alpha}
        solo_brace_pattern = re.compile(r'\{([^{}\\]+)\}')
        iteration = 0
        while iteration < 5:
            new_result = solo_brace_pattern.sub(r'\1', result)
            if new_result == result:
                break
            result = new_result
            iteration += 1

        # Pattern 9: Remove leftover unmatched braces
        # This handles cases where { and } are on different lines and only partial content was extracted
        # Count braces to find unmatched ones
        open_count = result.count('{')
        close_count = result.count('}')

        if close_count > open_count:
            # More } than { - remove excess } from the end (most common case)
            excess = close_count - open_count
            # Remove trailing } characters
            while excess > 0 and result.rstrip().endswith('}'):
                result = result.rstrip()
                result = result[:-1]
                excess -= 1
            # If still excess, remove leading }
            while excess > 0 and result.lstrip().startswith('}'):
                result = result.lstrip()
                result = result[1:]
                excess -= 1

        elif open_count > close_count:
            # More { than } - remove excess { from the start (less common)
            excess = open_count - close_count
            # Remove leading { characters
            while excess > 0 and result.lstrip().startswith('{'):
                result = result.lstrip()
                result = result[1:]
                excess -= 1

        # Normalize inline math \( ... \) to $ ... $
        result = re.sub(r'\\\(', '$', result)
        result = re.sub(r'\\\)', '$', result)

        # Normalize whitespace
        result = ' '.join(result.split())

        return result.strip()


    @staticmethod
    def _clean_title_and_author(details: dict[str, str]) -> dict[str, str]:
        """Clean up formatting in title and author fields of details.
        Args:
            details (dict): The details dictionary with possible 'title' and 'author' keys.
        Returns:
            dict: The cleaned details dictionary.
        """
        if 'title' in details:
            cleaned = details['title'].strip('.,{}').strip()
            details['title'] = cleaned

        if 'author' in details:
            details['author'] = details['author'].strip(',;').strip()

        return details


    @staticmethod
    def _handle_missing_extension(file_path: str):
        """Handle missing or incorrect file extensions for LaTeX files.
        Args:
            file_path (str): The path to the LaTeX file.
        Returns:
            (str or None): The corrected file path with .tex extension, or None if the file should be ignored.
        """
        ext = os.path.splitext(file_path)[1]

        # If extension is missing or too short, assume .tex
        if len(ext) < 3:
            # Check if file with .tex exists
            if not os.path.exists(file_path + '.tex'):
                return None
            # Append .tex
            file_path += '.tex'
        # If extension is not .tex, ignore the file
        elif ext != '.tex':
            return None

        return file_path


    @staticmethod
    def _handle_case_insensitive_path(file_path: str) -> str:
        """Handle case-insensitive file paths for LaTeX files.
        Args:
            file_path (str): The path to the LaTeX file.
        Returns:
            str: The corrected file path with proper casing.
        """
        file_name = os.path.basename(file_path)

        # If file does not exist, try to find a case-insensitive match
        if not os.path.exists(file_path):
            dir_path = os.path.dirname(file_path)
            if dir_path and os.path.exists(dir_path):
                files = os.listdir(dir_path)
                for f_name in files:
                    # Compare file names in a case-insensitive manner
                    if f_name.lower() == file_name.lower():
                        # Reconstruct the full path with the matched file name
                        file_path = os.path.join(dir_path, f_name)
                        return file_path

        # If file exists, return as is
        return file_path


    @staticmethod
    def convert_refs_to_bibtex(refs: list[dict[str, str | dict[str, str]]]) -> str:
        """Convert reference entries to BibTeX format.
        Args:
            refs (list): List of reference entries.
        Returns:
            str: BibTeX formatted string.
        """
        lines = []
        for ref in refs:
            entry_type = ref.get('type', 'misc')
            entry_id = ref.get('id', 'unknown')
            details = ref.get('details', {})

            lines.append(f'@{entry_type}{{{entry_id},')

            if 'date' in details and 'year' not in details:
                # Extract year from date if possible
                year_match = re.search(r'(\d{4})', details['date'])
                if year_match:
                    details['year'] = year_match.group(1)

            for field in ['title', 'author', 'year']:
                value = details.get(field)
                if not value:
                    continue
                lines.append(f'  {field}={{{value}}},')

            lines.append('}')
            lines.append('')

        return '\n'.join(lines)


    @classmethod
    def set_quiet(cls, quiet: bool):
        """Set the quiet mode for the parser.
        Args:
            quiet (bool): If True, suppress warnings and info messages.
        """
        cls._quiet = quiet
