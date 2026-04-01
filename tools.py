import trafilatura
import os
from ddgs import DDGS
from config import Settings, SEARCH_ENGINE
from retriever import retrieve_and_rerank

def write_report(filename: str, content: str) -> str:
    os.makedirs(Settings.output_dir, exist_ok=True)
    path = Settings.output_dir + "/" + filename
    open(file=path, mode='wt', encoding="utf-8").write(content)
    return path


def web_search(query: str) -> list[dict]:
    try:
        text = DDGS().text(query, max_results=Settings.max_search_results, backend=SEARCH_ENGINE)
        if text is None:
            return "web_search error: failed to fetch search result"
        for item in text:
            if "body" in item:
                item["body"] = item["body"][:Settings.max_url_content_length]
        return text
    except Exception as e:
        return f"web_search error: {type(e).__name__}: {e}"


def read_url(url: str) -> str:
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return "read_url error: failed to fetch URL"
        text = trafilatura.extract(downloaded)
        if text is None:
            return "read_url error: failed to extract text from page"
        return text[:Settings.max_url_content_length]
    except Exception as e:
        return f"read_url error: {type(e).__name__}: {e}"


def knowledge_search(query: str) -> str:
    """Search the local knowledge base. Use for questions about ingested documents."""
    try:
        docs = retrieve_and_rerank(query)
        if not docs:
            return "knowledge_search: no relevant documents found"
        results = []
        for i, doc in enumerate(docs, 1):
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", "?")
            results.append(f"[{i}] Source: {source}, Page: {page}\n{doc.page_content}")
        return "\n\n".join(results)
    except FileNotFoundError as e:
        return f"knowledge_search error: {e}"
    except Exception as e:
        return f"knowledge_search error: {type(e).__name__}: {e}"


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "knowledge_search",
            "description": (
                "Searches the local knowledge base (ingested PDF/TXT documents) using hybrid "
                "semantic + BM25 retrieval with cross-encoder reranking. "
                "Use this FIRST for questions that may be covered by the loaded documents. "
                "Returns the top relevant text passages with their source and page number."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Performs WEB search for given query string and returns list of results "
                "each contains attributes title (page title), href (URL) and body "
                "(snippet — 1-2 sentences from the page). "
                "On failure or out of results returns text \"web_search error: \" and error description."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_url",
            "description": (
                "Loads and returns text of WEB page for given URL. "
                "On failure returns text \"read_url error: \" and error description."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL of the web page to fetch"}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_report",
            "description": (
                "Writes a report with the specified content in markdown format to a file "
                "with the specified name. Returns the full path to the created file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Name of the output file"},
                    "content": {"type": "string", "description": "Markdown content of the report"},
                },
                "required": ["filename", "content"]
            }
        }
    }
]

TOOLS_MAP = {
    "knowledge_search": knowledge_search,
    "web_search": web_search,
    "read_url": read_url,
    "write_report": write_report
}
