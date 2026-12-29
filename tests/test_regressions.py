import unittest

from inferqueue import AdmissionRejectedError, InferenceScheduler


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_request_must_fit_the_batch_budget(self):
        async def infer(reqs):
            return [req.payload for req in reqs]

        scheduler = InferenceScheduler(infer, max_batch_tokens=8)
        scheduler.start()
        try:
            for prompt, output in [(7, 2), (-1, 3), (3, -1)]:
                with self.assertRaises(AdmissionRejectedError):
                    await scheduler.submit("bad", "t", 1, prompt_tokens=prompt, max_new_tokens=output)
            result = await scheduler.submit("ok", "t", 2, prompt_tokens=6, max_new_tokens=2)
            self.assertEqual(result, 2)
        finally:
            await scheduler.stop()

