"""
Tests for the parts of FedSolace that do not need a model or a network.

Run from the project root:
    python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from common import secagg, storage
from common.crypto_utils import (
    decrypt_text, encrypt_text, hash_password, hash_token, lookup_key, verify_password,
)
from common.fl_utils import approval_decision
from common.models import gemini_rest_seconds
from common.replies import HISTORY_TURNS, build_contents, local_reply, mood_is_clear, tidy_reply
from common.safety import crisis_reply, detect_crisis, redact_pii


class CrisisDetectionTest(unittest.TestCase):
    def test_crisis_phrases_are_detected(self):
        for text in [
            "I want to kill myself",
            "i have been thinking about suicide",
            "sometimes I feel everyone would be better off without me",
            "I don't want to live anymore",
            "I keep wanting to hurt myself",
            "I wish I were dead",
            "mujhe jeena nahi chahta",
        ]:
            self.assertTrue(detect_crisis(text), text)

    def test_ordinary_messages_are_not_flagged(self):
        for text in [
            "I have been feeling stressed about my placements lately.",
            "This assignment is killing me",
            "I'm feeling great today!",
            "I could die of embarrassment after that presentation",
            "",
        ]:
            self.assertFalse(detect_crisis(text), text)

    def test_crisis_reply_has_the_helpline_numbers(self):
        reply = crisis_reply()
        self.assertIn("112", reply)
        self.assertIn("14416", reply)


class RedactionTest(unittest.TestCase):
    def test_email_link_and_phone_are_removed(self):
        text = "Mail me at riya.k@example.com or call +91 98765 43210, see https://example.com/me"
        redacted, count = redact_pii(text)
        self.assertEqual(count, 3)
        self.assertNotIn("example.com", redacted)
        self.assertNotIn("98765", redacted)
        self.assertIn("[email]", redacted)
        self.assertIn("[number]", redacted)
        self.assertIn("[link]", redacted)

    def test_ordinary_text_and_small_numbers_are_kept(self):
        text = "I slept 4 hours and have 2 exams on 12 May"
        self.assertEqual(redact_pii(text), (text, 0))


class ReplyTest(unittest.TestCase):
    def test_local_reply_does_not_repeat_itself(self):
        used = []
        for _ in range(4):
            used.append(local_reply("sadness", used))
        self.assertEqual(len(set(used)), 4)

    def test_unknown_emotion_still_gets_a_reply(self):
        self.assertTrue(local_reply("neutral"))
        self.assertTrue(local_reply(None))

    def test_conversation_is_trimmed_and_in_order(self):
        earlier = [(f"u{i}", f"b{i}") for i in range(10)]
        contents = build_contents(earlier, "now")
        self.assertEqual(len(contents), HISTORY_TURNS * 2 + 1)
        self.assertEqual([c["role"] for c in contents[:2]], ["user", "model"])
        self.assertEqual(contents[0]["parts"][0]["text"], "u4")
        self.assertEqual(contents[-1], {"role": "user", "parts": [{"text": "now"}]})

    def test_markdown_is_removed(self):
        self.assertEqual(tidy_reply("Hi **you**\n* one\n- two"), "Hi you\none\ntwo")
        self.assertEqual(tidy_reply("tired \u2014 really tired"), "tired, really tired")

    def test_mood_is_clear_only_when_both_models_agree_and_are_sure(self):
        self.assertTrue(mood_is_clear("negative", 0.98, "sadness", 0.9))
        self.assertTrue(mood_is_clear("positive", 0.98, "surprise", 0.9))    # surprise can be either
        self.assertFalse(mood_is_clear("positive", 0.98, "anger", 0.9))      # the two contradict each other
        self.assertFalse(mood_is_clear("negative", 0.6, "sadness", 0.9))     # sentiment model unsure
        self.assertFalse(mood_is_clear("negative", 0.98, "sadness", 0.3))    # emotion model unsure
        self.assertFalse(mood_is_clear("error", None, "sadness", 0.9))

    def test_unclear_mood_gets_a_reply_that_assumes_nothing(self):
        for _ in range(20):
            self.assertNotIn("great", local_reply(None).lower())


class GeminiFallbackTest(unittest.TestCase):
    def test_a_used_up_daily_quota_rests_the_model_for_as_long_as_google_says(self):
        details = '{"error": {"details": [{"retryDelay": "78934s"}]}}'
        self.assertEqual(gemini_rest_seconds(429, details), 78934.0)

    def test_short_waits_and_missing_waits(self):
        self.assertEqual(gemini_rest_seconds(429, '{"retryDelay": "4.5s"}'), 30.0)
        self.assertEqual(gemini_rest_seconds(429, "null"), 60.0)

    def test_slow_or_failing_models_rest_for_five_minutes(self):
        self.assertEqual(gemini_rest_seconds(504), 300.0)
        self.assertEqual(gemini_rest_seconds(None), 300.0)

    def test_a_wrong_model_name_rests_for_an_hour(self):
        self.assertEqual(gemini_rest_seconds(404), 3600.0)


class ApprovalTest(unittest.TestCase):
    START = {"accuracy": 0.82, "everyday_check": {"correct": 56, "total": 60}}

    def test_better_on_both_is_approved(self):
        approved, reason = approval_decision(self.START, {"accuracy": 0.9067, "everyday_check": {"correct": 58, "total": 60}})
        self.assertTrue(approved)
        self.assertIn("58 of 60", reason)

    def test_better_test_accuracy_but_worse_on_everyday_messages_is_rejected(self):
        approved, reason = approval_decision(self.START, {"accuracy": 0.88, "everyday_check": {"correct": 50, "total": 60}})
        self.assertFalse(approved)
        self.assertIn("50 of 60", reason)

    def test_lower_test_accuracy_is_rejected(self):
        approved, _ = approval_decision(self.START, {"accuracy": 0.80, "everyday_check": {"correct": 60, "total": 60}})
        self.assertFalse(approved)

    def test_without_an_everyday_check_only_the_test_set_counts(self):
        self.assertTrue(approval_decision({"accuracy": 0.8}, {"accuracy": 0.8})[0])
        self.assertFalse(approval_decision(None, {"accuracy": 0.8})[0])


class CryptoTest(unittest.TestCase):
    def test_text_round_trip(self):
        hex_token = encrypt_text("hello", "key-1")
        self.assertNotIn("hello", hex_token)
        self.assertEqual(decrypt_text(hex_token, "key-1"), "hello")
        with self.assertRaises(ValueError):
            decrypt_text(hex_token, "key-2")

    def test_lookup_key_is_stable_and_keyed(self):
        self.assertEqual(lookup_key("riya", "k"), lookup_key("riya", "k"))
        self.assertNotEqual(lookup_key("riya", "k"), lookup_key("riya", "other"))
        self.assertNotEqual(lookup_key("riya", "k"), lookup_key("asha", "k"))

    def test_password_hashing(self):
        salt, digest = hash_password("correct horse")
        self.assertTrue(verify_password("correct horse", salt, digest))
        self.assertFalse(verify_password("wrong horse", salt, digest))
        self.assertNotEqual(hash_password("correct horse")[1], digest)  # new salt each time
        self.assertEqual(len(hash_token("abc")), 64)


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.dir.name, "test.db")
        storage.init_db(self.db)

    def tearDown(self):
        self.dir.cleanup()

    def test_rows_are_kept_per_user(self):
        a = storage.save_chat_message("ua", "m1", "r1", user_key="A", encrypted_meta="x", db_path=self.db)
        storage.save_chat_message("ub", "m2", "r2", user_key="B", db_path=self.db)
        rows = storage.get_chat_rows("A", db_path=self.db)
        self.assertEqual([r["encrypted_message"] for r in rows], ["m1"])
        self.assertIsNone(storage.get_chat_row(a, "B", db_path=self.db))
        storage.update_chat_meta(a, "y", db_path=self.db)
        self.assertEqual(storage.get_chat_row(a, "A", db_path=self.db)["encrypted_meta"], "y")
        self.assertEqual(storage.delete_chat_rows("A", db_path=self.db), 1)
        self.assertEqual(len(storage.get_all_chat_rows(self.db)), 1)

    def test_username_is_unique(self):
        self.assertTrue(storage.create_user("riya", "s", "h", db_path=self.db))
        self.assertFalse(storage.create_user("riya", "s2", "h2", db_path=self.db))

    def test_old_database_gets_the_new_columns(self):
        import sqlite3
        old = os.path.join(self.dir.name, "old.db")
        conn = sqlite3.connect(old)
        conn.execute("CREATE TABLE chat_history (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, "
                     "encrypted_message TEXT NOT NULL, encrypted_reply TEXT NOT NULL, "
                     "timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)")
        conn.execute("INSERT INTO chat_history (user_id, encrypted_message, encrypted_reply) VALUES ('enc-u', 'm', 'r')")
        conn.commit()
        conn.close()
        storage.init_db(old)
        updated = storage.backfill_user_keys(lambda enc: "riya", lambda uid: "KEY-" + uid, db_path=old)
        self.assertEqual(updated, 1)
        self.assertEqual(len(storage.get_chat_rows("KEY-riya", db_path=old)), 1)


class SecureAggregationTest(unittest.TestCase):
    def _run_round(self, n_clients, clip=0.02, server_round=1):
        rng = np.random.default_rng(7)
        shapes = [(5, 3), (4,), ()]
        updates = [[rng.uniform(-0.01, 0.01, s).astype(np.float32) for s in shapes] for _ in range(n_clients)]
        weights = [int(w) for w in rng.integers(10, 400, n_clients)]
        keys = [secagg.generate_keypair() for _ in range(n_clients)]
        publics = secagg.split_public_keys(secagg.join_public_keys([pub for _, pub in keys]))
        masked = [
            secagg.mask_update(updates[i], weights[i], clip, keys[i][0], keys[i][1], publics, server_round)
            for i in range(n_clients)
        ]
        return updates, weights, masked, clip

    def test_masks_cancel_and_mean_matches_fedavg(self):
        for n_clients in (2, 3, 5):
            updates, weights, masked, clip = self._run_round(n_clients)
            mean = secagg.unmask_mean(masked, weights, clip)
            total = sum(weights)
            for layer in range(len(mean)):
                expected = sum(w * u[layer].astype(np.float64) for w, u in zip(weights, updates)) / total
                # The only error left is the rounding to 65,534 levels
                np.testing.assert_allclose(mean[layer], expected, atol=2 * clip / secagg.QUANT_LEVELS)

    def test_a_single_masked_update_looks_nothing_like_the_real_one(self):
        updates, weights, masked, clip = self._run_round(3)
        plain = secagg.quantize(updates[0][0], clip) * np.uint32(weights[0])
        self.assertFalse(np.array_equal(masked[0][0], plain))
        # Masked values are spread over the whole 32-bit range
        self.assertGreater(int(masked[0][0].max()), 2 ** 28)

    def test_a_missing_client_leaves_the_sum_masked(self):
        updates, weights, masked, clip = self._run_round(3)
        mean = secagg.unmask_mean(masked[:2], weights[:2], clip)
        expected = sum(w * u[0].astype(np.float64) for w, u in zip(weights[:2], updates[:2])) / sum(weights[:2])
        self.assertFalse(np.allclose(mean[0], expected, atol=1e-4))

    def test_zero_update_stays_zero(self):
        self.assertEqual(int(secagg.quantize(np.zeros(1, dtype=np.float32), 0.02)[0]), secagg.QUANT_LEVELS // 2)
        keys = [secagg.generate_keypair() for _ in range(3)]
        publics = [pub for _, pub in keys]
        masked = [secagg.mask_update([np.zeros(4, dtype=np.float32)], 10, 0.02, k, p, publics, 1) for k, p in keys]
        np.testing.assert_array_equal(secagg.unmask_mean(masked, [10, 10, 10], 0.02)[0], np.zeros(4, dtype=np.float32))

    def test_too_many_examples_is_refused(self):
        with self.assertRaises(ValueError):
            secagg.unmask_mean([[np.zeros(1, dtype=np.uint32)]], [70000], 0.02)
        with self.assertRaises(ValueError):
            secagg.mask_update([np.zeros(1, dtype=np.float32)], 5000, 0.02, None, b"", [], 1)


if __name__ == "__main__":
    unittest.main()
