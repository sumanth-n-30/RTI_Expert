import os
import re
import chromadb

# Ensure offline cache loading for fast initialization without network timeouts
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from sentence_transformers import SentenceTransformer

# Setup Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_storage")

class VectorDB:
    def __init__(self, collection_name="rti_cases"):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        try:
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)
        except Exception:
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    @property
    def collection(self):
        try:
            return self.client.get_or_create_collection(name=self.collection_name)
        except Exception:
            return self.client.get_collection(name=self.collection_name)

    def _get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        embeddings = self.embedding_model.encode(texts)
        return embeddings.tolist()

    def add_cases(self, cases: list[dict]):
        """
        Add RTI cases to the vector database.
        Expected format for each case:
        {
            "id": "case_1",
            "query": "What is the budget for road repair?",
            "metadata": {
                "decision": "accepted",
                "reason": "Public expenditure information",
                "date": "2023-10-12"
            }
        }
        """
        if not cases:
            return

        ids = [str(case["id"]) for case in cases]
        documents = [case["query"] for case in cases]
        metadatas = [case.get("metadata", {}) for case in cases]
        
        embeddings = self._get_embeddings(documents)

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def _enrich_case(self, case_id: str, document: str, metadata: dict, distance: float = None) -> dict:
        """Parse raw case document & metadata into a clean, display-ready structure."""
        meta = dict(metadata or {})
        raw_decision = str(meta.get("decision", "pending")).lower()
        
        # Determine human-friendly status & label
        if raw_decision == "rejected":
            status = "rejected"
            status_label = meta.get("decision_label") or "Rejected / Exempted"
            doc_type = "Exemption / Denial"
        elif raw_decision == "transferred":
            status = "transferred"
            status_label = meta.get("decision_label") or "Transferred u/s 6(3)"
            doc_type = "Transferred Application"
        elif "-reply-" in case_id.lower() or raw_decision in ("accepted", "disposed"):
            status = "accepted"
            status_label = meta.get("decision_label") or "Disposed / Replied"
            doc_type = "Official Reply"
        else:
            status = "pending"
            status_label = meta.get("decision_label") or "Application Filed"
            doc_type = "Citizen Application"

        # Calculate similarity percentage if distance is present
        similarity_pct = None
        if distance is not None:
            try:
                # Map distance [0.6, 1.6] to [98%, 45%] for intuitive presentation
                score = 98.0 - ((float(distance) - 0.6) / 1.0) * 53.0
                similarity_pct = max(35, min(98, int(round(score))))
            except Exception:
                similarity_pct = 75

        # Structured details (prefer rich metadata from database.json)
        clean_title = meta.get("title")
        person_clean = meta.get("applicant")
        period = meta.get("period")

        if not clean_title or not person_clean:
            m = re.match(
                r'(\d{4}-\d{2})-(Qtr-\d+)-RTI-(No\.[0-9a-zA-Z\-]+)-(App|Reply|reply)-(.*?)\.pdf',
                case_id,
                re.IGNORECASE
            )
            if m:
                year, qtr, case_num, kind, person = m.groups()
                person_clean = person.replace('-', ' ').replace('_', ' ').strip().title()
                num_clean = case_num.replace('No.', 'RTI #')
                clean_title = f"{num_clean} - {person_clean}"
                period = f"{year} ({qtr.replace('-', ' ')})"
            else:
                clean_title = clean_title or case_id.replace('.pdf', '').replace('-', ' ').replace('_', ' ').title()
                person_clean = person_clean or "Applicant"
                period = period or "2019-20"

        # Clean excerpt of text
        clean_text = re.sub(r'[\r\n\t]+', ' ', document or "").strip()
        clean_text = re.sub(r'\s{2,}', ' ', clean_text)
        snippet = clean_text[:280] + ("..." if len(clean_text) > 280 else "")

        return {
            "id": case_id,
            "title": clean_title,
            "applicant": person_clean,
            "category": meta.get("category", "General Public Administration"),
            "doc_type": doc_type,
            "period": period,
            "decision": status,
            "decision_label": status_label,
            "reason": meta.get("reason", ""),
            "similarity_pct": similarity_pct,
            "distance": round(distance, 4) if distance is not None else None,
            "snippet": snippet,
            "query": document or "",
            "pdf_url": meta.get("pdf_url") or f"/api/case_pdf/{case_id}",
            "metadata": meta
        }

    def browse_cases(self, limit: int = 30, filter_type: str = None) -> list[dict]:
        """Retrieve stored RTI cases for browsing without a search query."""
        where = None
        if filter_type:
            ft = filter_type.lower()
            if ft in ("accepted", "reply", "replied"):
                where = {"decision": "accepted"}
            elif ft in ("pending", "app", "application"):
                where = {"decision": "pending"}

        try:
            results = self.collection.get(
                limit=limit,
                where=where,
                include=['documents', 'metadatas']
            )
            cases = []
            if results and results.get('ids'):
                for i in range(len(results['ids'])):
                    c_id = results['ids'][i]
                    doc = results['documents'][i] if results.get('documents') else ""
                    meta = results['metadatas'][i] if results.get('metadatas') else {}
                    cases.append(self._enrich_case(c_id, doc, meta, distance=None))
            return cases
        except Exception as e:
            print(f"[VectorDB Browse Error] {e}")
            return []

    def search_cases(self, query: str, top_k: int = 8, filter_type: str = None) -> list[dict]:
        """Search for semantically similar RTI queries and return enriched cases."""
        if not query or not query.strip() or query.strip() == "*":
            return self.browse_cases(limit=top_k * 2, filter_type=filter_type)

        query_embedding = self._get_embeddings([query])

        where = None
        if filter_type:
            ft = filter_type.lower()
            if ft in ("accepted", "reply", "replied"):
                where = {"decision": "accepted"}
            elif ft in ("pending", "app", "application"):
                where = {"decision": "pending"}

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where
        )
        
        retrieved_cases = []
        if results['documents'] and len(results['documents']) > 0:
            for i in range(len(results['documents'][0])):
                c_id = results['ids'][0][i]
                doc = results['documents'][0][i]
                meta = results['metadatas'][0][i]
                dist = results['distances'][0][i] if 'distances' in results and results['distances'] else None
                retrieved_cases.append(self._enrich_case(c_id, doc, meta, distance=dist))
                
        return retrieved_cases

# Singleton instance for easy import
db = VectorDB()
