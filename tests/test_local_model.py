"""The model benchmark is offline in tests. Exercise the real request and receipt contracts."""
import json
import unittest
from unittest.mock import MagicMock, patch

from bench import local_model


MODEL = "granite4:3b"
MESSAGES = [{"role": "user", "content": "Which function failed?"}]


def tags(**changes):
    model = {
        "name": MODEL, "model": MODEL, "digest": local_model.DIGEST,
        "size": 4683087332,
        "details": {"format": "gguf", "quantization_level": "Q4_K_M", "context_length": 32768},
        **changes,
    }
    return {"models": [model]}


def response(data, status=200):
    reply = MagicMock()
    reply.__enter__.return_value = reply
    reply.status = status
    reply.read.return_value = data if isinstance(data, bytes) else json.dumps(data).encode()
    return reply


def completion(**changes):
    return {
        "model": MODEL, "done": True, "done_reason": "stop",
        "prompt_eval_count": 81, "eval_count": 17, "total_duration": 2_500_000,
        "message": {"role": "assistant", "content": "check_quota"},
        **changes,
    }


class ModelAdapterTests(unittest.TestCase):
    def setUp(self):
        guard = patch.object(local_model, "HTTPConnection")
        self.http = guard.start()
        self.addCleanup(guard.stop)
        self.client = self.http.return_value

    def replies(self, *responses):
        self.client.getresponse.side_effect = responses

    def test_local_metadata_and_no_remote_resolution(self):
        self.replies(response(tags()), response({"version": "0.32.5"}))
        info = local_model.model_info(MODEL)
        self.assertEqual(info["digest"], local_model.DIGEST)
        self.assertEqual(info["version"], "0.32.5")
        self.assertEqual(info["context_length"], 32768)
        self.assertEqual(info["quantization"], "Q4_K_M")
        for call in self.http.call_args_list:
            self.assertEqual(call.args[:2], ("127.0.0.1", 11434))
            self.assertGreater(call.kwargs["timeout"], 0)
        self.assertEqual([c.args[:2] for c in self.client.request.call_args_list],
                         [("GET", "/api/tags"), ("GET", "/api/version")])

    def test_one_call_preserves_tool_payload_counters_and_output(self):
        tools = [{"type": "function", "function": {"name": "inspect"}}]
        format_spec = {"type": "object", "properties": {"line": {"type": "string"}}}
        call = {"id": "call_1", "function": {"index": 0, "name": "inspect", "arguments": {}}}
        answer = {"role": "assistant", "content": "", "tool_calls": [call]}
        self.replies(response(tags()), response(completion(message=answer)))
        result = local_model.chat(MESSAGES, seed=102, tools=tools, format=format_spec)
        self.assertEqual(result.message, answer)
        self.assertEqual((result.prompt_tokens, result.output_tokens, result.duration_ms), (81, 17, 2.5))
        self.assertEqual(result.done_reason, "stop")
        self.assertEqual(self.client.request.call_count, 2)
        post = self.client.request.call_args
        self.assertEqual(post.args[:2], ("POST", "/api/chat"))
        payload = json.loads(post.kwargs["body"])
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["messages"], MESSAGES)
        self.assertEqual(payload["tools"], tools)
        self.assertEqual(payload["format"], format_spec)
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["truncate"])
        self.assertEqual(payload["options"], {"seed": 102, "temperature": 0, "num_ctx": 8192, "num_predict": 160})

    def test_length_is_a_counted_failed_attempt_not_a_retry(self):
        self.replies(response(tags()), response(completion(done_reason="length")))
        result = local_model.chat(MESSAGES, max_tokens=17)
        self.assertEqual(result.done_reason, "length")
        self.assertEqual(result.output_tokens, 17)
        self.assertEqual(self.client.request.call_count, 2)

    def test_no_data_sent_to_unpinned_models(self):
        for entry in [{"models": []}, {"models": None}, {"models": [None]},
                      tags(digest="abc"), tags(name="another"), tags(details=None),
                      tags(remote_host="remote"), tags(remote_model="proxy"),
                      tags(size=0), tags(details={"format": "remote"})]:
            with self.subTest(tags=entry):
                self.client.reset_mock()
                self.replies(response(entry))
                with self.assertRaises(RuntimeError):
                    local_model.chat(MESSAGES)
                self.assertEqual(self.client.request.call_count, 1)
                self.assertEqual(self.client.request.call_args.args[:2], ("GET", "/api/tags"))

    def test_refuses_unbounded_or_nonlocal_requests(self):
        for opts in ({"model": "granite4:3b-cloud"}, {"model": "https://example.com"},
                     {"max_tokens": -1}, {"max_tokens": True}, {"context": 1},
                     {"context": 65536}, {"seed": -1}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                local_model.chat(MESSAGES, **opts)
        self.http.assert_not_called()

    def test_malformed_or_excessive_measurements_cannot_pass(self):
        for override in (
            {"error": "server failure"}, {"done": False}, {"done_reason": "load"},
            {"message": {}}, {"message": {"role": "user", "content": "oops"}},
            {"model": "other"}, {"remote_host": "remote"},
            {"prompt_eval_count": True}, {"prompt_eval_count": -1}, {"eval_count": None},
            {"total_duration": 0}, {"prompt_eval_count": 8192}, {"eval_count": 161},
        ):
            with self.subTest(override=override), self.assertRaises(RuntimeError):
                self.replies(response(tags()), response(completion(**override)))
                local_model.chat(MESSAGES)
        for field in ("prompt_eval_count", "eval_count", "total_duration"):
            record = completion()
            del record[field]
            self.replies(response(tags()), response(record))
            with self.assertRaises(RuntimeError):
                local_model.chat(MESSAGES)

    def test_redirect_timeout_and_size_limits_are_terminal(self):
        self.replies(response({}, 302))
        with self.assertRaisesRegex(RuntimeError, "302"):
            local_model.chat(MESSAGES)
        self.assertEqual(self.client.request.call_count, 1)
        self.replies(response(tags()), TimeoutError("timer"))
        with self.assertRaises(TimeoutError):
            local_model.chat(MESSAGES)
        self.client.close.assert_called()
        self.replies(response(b"x" * (local_model.MAX_BYTES + 1)))
        with self.assertRaisesRegex(RuntimeError, "size"):
            local_model.chat(MESSAGES)
        self.replies(response(tags()))
        with self.assertRaisesRegex(ValueError, "size"):
            local_model.chat([{"role": "user", "content": "x" * local_model.MAX_BYTES}])
