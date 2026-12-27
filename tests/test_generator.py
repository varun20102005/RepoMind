"""Offline streaming and fallback tests. No network, models or Qdrant required."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import httpx
from backend.generator import generate_streaming_answer, NO_ANSWER


class APIError(Exception):
    def __init__(self, code):
        self.code = code


class StreamingTests(unittest.TestCase):
    def simulate(self, streams, status, expected, empty=False):
        calls = []

        def generate(model, **kwargs):
            calls.append(model)
            for part in streams[len(calls)-1]:
                if isinstance(part, Exception):
                    raise part
                yield SimpleNamespace(text=part)

        client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=generate))
        docs = [] if empty else [dict(file_path='a.py', start_line=1, end_line=4,
                                     content='sample passage', score=0.8)]
        output = StringIO()
        with redirect_stdout(output):
            result = generate_streaming_answer(
                client, ['A', 'A', 'B'], 'question', docs, None, APIError
            )
        self.assertEqual(result, status)
        self.assertEqual(calls, list(expected))
        return output.getvalue()

    def test_normal_stream(self):
        self.simulate([['Text ', '[1]']], 'success', 'A')

    def test_503_switch(self):
        self.simulate([[APIError(503)], ['Backup [1]']], 'success', 'AB')

    def test_timeout(self):
        self.simulate([[' ', httpx.ReadTimeout('late')], ['OK [1]']], 'success', 'AB')

    def test_partial(self):
        self.simulate([['Partial', APIError(503)]], 'interrupted', 'A')

    def test_partial_timeout(self):
        self.simulate([['Partial', httpx.ReadTimeout('late')]], 'interrupted', 'A')

    def test_both_down(self):
        out = self.simulate([[APIError(503)], [APIError(504)]], 'retrieval_only', 'AB')
        self.assertIn('sample passage', out)

    def test_no_results(self):
        self.simulate([], 'no_results', '', empty=True)

    def test_bad_reference(self):
        self.simulate([['Answer [2]']], 'invalid_citations', 'A')

    def test_quota(self):
        self.simulate([[APIError(429)]], 'api_error', 'A')

    def test_abstain(self):
        self.simulate([[NO_ANSWER]], 'insufficient_evidence', 'A')
