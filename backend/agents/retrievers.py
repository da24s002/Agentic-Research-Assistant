from ddgs import DDGS
import arxiv

class WebRetrieverAgent:
    def retrieve(self, query: str) -> list[str]:
        if not query:
            return []
        try:
            results = DDGS().text(query, max_results=3)
            return [f"[WEB] {r.get('title', '')}: {r.get('body', '')}" for r in results]
        except Exception as e:
            print(f"Web Search Error: {e}")
            return []

class ArxivRetrieverAgent:
    def retrieve(self, query: str) -> list[str]:
        if not query:
            return []
        try:
            client = arxiv.Client()
            search = arxiv.Search(
                query=query,
                max_results=3,
                sort_by=arxiv.SortCriterion.Relevance
            )
            results = []
            for paper in client.results(search):
                results.append(f"[ARXIV] {paper.title}: {paper.summary[:500]}...")
            return results
        except Exception as e:
            print(f"ArXiv Search Error: {e}")
            return []
