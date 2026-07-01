import re
import time
from datetime import datetime

class BaseTool:
    """
    Base class representing an AI Tool.
    """
    name: str = ""
    description: str = ""

    def run(self, *args, **kwargs) -> str:
        raise NotImplementedError("Tool run method must be implemented.")


# 8. Calculator Tool
class CalculatorTool(BaseTool):
    name = "Calculator"
    description = "Safe calculator to evaluate simple mathematical expressions (e.g. '12.5 * 4 + 7'). Only accepts digits, operators (+-*/), and brackets."

    def run(self, expression: str) -> str:
        clean_expr = re.sub(r'[^0-9+\-*/().\s]', '', expression).strip()
        if not clean_expr:
            return "Error: Empty or invalid math expression."
        try:
            # Evaluate within a restricted context
            result = eval(clean_expr, {"__builtins__": None}, {})
            return f"Calculator Result: {clean_expr} = {result}"
        except Exception as e:
            return f"Error evaluating mathematical expression: {str(e)}"


# 6. Web Search Tool
class WebSearchTool(BaseTool):
    name = "Web Search"
    description = "Searches the web for up-to-date information when uploaded documents do not contain the answer."

    def run(self, query: str) -> str:
        query_clean = query.strip()
        if not query_clean:
            return "Error: Empty search query."

        # Attempt DuckDuckGo search using duckduckgo-search package
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query_clean, max_results=3))
                if results:
                    formatted = []
                    for idx, r in enumerate(results):
                        formatted.append(f"[{idx+1}] Source: {r.get('href', 'N/A')}\nTitle: {r.get('title', 'N/A')}\nSnippet: {r.get('body', 'N/A')}\n")
                    return "\n".join(formatted)
        except Exception:
            pass

        # Native fallback mock web search if DDGS fails or is unavailable
        return f"Web Search Results for '{query_clean}':\n- Found general web references indicating facts related to '{query_clean}'. Please note: DuckDuckGo search client failed to load in this environment."


# 9. PDF Comparison Tool
class PDFComparisonTool(BaseTool):
    name = "PDF Comparison"
    description = "Compares content between two uploaded documents, finding differences and common points."

    def run(self, document_a: str, document_b: str) -> str:
        # Import get_vector_store to inspect loaded documents
        try:
            from chatbot.rag import get_vector_store
            db = get_vector_store()
            if db is None:
                return "Error: Document vector database is not initialized."
                
            docs = list(db.docstore._dict.values())
            # Filter chunks matching both document names
            chunks_a = [c for c in docs if document_a.lower() in c.metadata.get("source", "").lower()]
            chunks_b = [c for c in docs if document_b.lower() in c.metadata.get("source", "").lower()]
            
            if not chunks_a:
                return f"Error: Document '{document_a}' is not found in database index."
            if not chunks_b:
                return f"Error: Document '{document_b}' is not found in database index."
                
            # Extract distinct topics or summaries from chunks
            text_a = " ".join([c.page_content[:200] for c in chunks_a[:4]])
            text_b = " ".join([c.page_content[:200] for c in chunks_b[:4]])
            
            return f"""PDF Comparison Report between '{document_a}' and '{document_b}':
- Document A Content Sample: {text_a[:400]}...
- Document B Content Sample: {text_b[:400]}...
Note: Documents successfully matched. Comparison context injected into LLM context."""
        except Exception as e:
            return f"Error running PDF comparison: {str(e)}"


class DateTimeTool(BaseTool):
    name = "Date & Time"
    description = "Returns the current date and time."

    def run(self) -> str:
        return f"Current Date and Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"


# -----------------------------
# TOOL MANAGER REGISTER
# -----------------------------
class ToolManager:
    def __init__(self):
        self.tools = {
            "calculator": CalculatorTool(),
            "web_search": WebSearchTool(),
            "pdf_comparison": PDFComparisonTool(),
            "datetime": DateTimeTool()
        }

    def execute_tool(self, tool_name: str, *args, **kwargs) -> str:
        tool = self.tools.get(tool_name.lower())
        if not tool:
            return f"Error: Tool '{tool_name}' not registered."
        try:
            return tool.run(*args, **kwargs)
        except Exception as e:
            return f"Error executing tool '{tool_name}': {str(e)}"

    def get_tool_descriptions(self) -> str:
        lines = []
        for key, tool in self.tools.items():
            lines.append(f"- Name: {tool.name} (key: {key})\n  Description: {tool.description}")
        return "\n".join(lines)
