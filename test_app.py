import os,tempfile,unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import app,local_embed

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env=patch.dict(os.environ,{"RAG_DB":self.tmp.name+"/index.db","OPENAI_EMBEDDING_MODEL":"","QDRANT_URL":"","OPENAI_API_KEY":"","OPENAI_MODEL":""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client=TestClient(app)
    def ingest(self,id,text):
        return self.client.post("/v1/documents",json={"id":id,"text":text})
    def query(self,q,**kw):
        return self.client.post("/v1/query",json={"question":q,**kw})
    def test_hybrid_rank_and_persist(self):
        self.assertEqual(self.ingest("refund","Refund requests must be filed within thirty days.").status_code,201)
        self.ingest("login","Reset your password using the portal.")
        self.assertEqual(self.query("refund days").json()["sources"][0]["document_id"],"refund")
        self.assertEqual(TestClient(app).post("/v1/query",json={"question":"password"}).json()["sources"][0]["document_id"],"login")
    def test_replacement(self):
        self.ingest("policy","refund refund refund")
        self.ingest("policy","password reset")
        self.assertEqual(self.query("password").json()["sources"][0]["text"],"password reset")
    @patch("app.search")
    def test_blank_query_rejected_before_retrieval(self,search):
        for question in (" ", "\t\n", " \t "):
            with self.subTest(question=question):
                response=self.query(question,generate=True)
                self.assertEqual(response.status_code,422)
                self.assertEqual(response.json()["detail"],"Blank question")
        search.assert_not_called()
    def test_empty_index(self):
        self.assertEqual(self.query("unknown").json()["mode"],"no_evidence")
    def test_provider_not_configured(self):
        self.ingest("policy","refund days")
        self.assertEqual(self.query("refund",generate=True).status_code,502)
    def test_embedding_deterministic(self):
        self.assertEqual(local_embed("refund"),local_embed("refund"))
        self.assertNotEqual(local_embed("refund"),local_embed("login"))
    @patch("app.answer",return_value={"answer":"Thirty days","citations":["policy:1"]})
    def test_generation_mode(self,_):
        self.ingest("policy","refund within thirty days")
        self.assertEqual(self.query("refund",generate=True).json()["mode"],"llm")
    @patch("app.httpx.post")
    def test_invalid_provider_citations(self,post):
        import httpx
        post.return_value=httpx.Response(200,request=httpx.Request("POST","https://api.openai.com"),json={"choices":[{"message":{"content":'{"answer":"wrong","citations":["missing:1"]}'}}]})
        self.ingest("policy","refund within thirty days")
        with patch.dict(os.environ,{"OPENAI_API_KEY":"mock","OPENAI_MODEL":"mock"}):
            self.assertEqual(self.query("refund",generate=True).status_code,502)

    @patch("app.httpx.Client")
    def test_qdrant_snapshot_lifecycle(self,client_factory):
        # Mocked protocol responses verify upload, query, cleanup, not a live Qdrant server.
        from unittest.mock import Mock
        import httpx
        client=client_factory.return_value.__enter__.return_value
        ok=Mock()
        client.put.return_value=ok
        client.delete.return_value=ok
        client.post.return_value=httpx.Response(200,request=httpx.Request("POST","http://qdrant"),json={"result":{"points":[{"payload":{"chunk_id":"policy:1"},"score":0.9}]}})
        self.ingest("policy","refund within thirty days")
        with patch.dict(os.environ,{"QDRANT_URL":"http://qdrant"}):
            # call retrieval directly because patching httpx.Client also affects TestClient
            from app import search
            self.assertEqual(search("refund",3)[0]["source"],"policy:1")
        self.assertEqual(client.put.call_count,2)
        self.assertEqual(client.delete.call_count,1)
