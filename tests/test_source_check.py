import unittest

from wasl.source_check import Attempt, check_summary, rewrite_prompt, sentences, source_excerpt, verified_response, words


class SourceCheckTests(unittest.TestCase):
    def setUp(self):
        self.source = ("Each tank holds 5,000 liters of rainwater. The garden used 500 liters yesterday. "
                       "This water must not be used for drinking.")

    def verify(self, candidate):
        return check_summary(self.source, Attempt(candidate, "stop", 20), "en")

    def test_consistent_two_sentence_answer_passes(self):
        self.assertTrue(
            self.verify("Each tank holds five thousand liters of rainwater. The garden used 500 liters yesterday.").passed
        )

    def test_matching_number_in_wrong_role_is_rejected(self):
        for answer in (
            "Each tank holds 500 liters of rainwater. The garden used 500 liters yesterday.",
            "The tanks hold 5,000 liters of rainwater in total. The garden used 500 liters yesterday.",
        ):
            with self.subTest(answer=answer):
                self.assertFalse(self.verify(answer).passed)

    def test_negation_is_preserved(self):
        result = self.verify("Each tank holds 5,000 liters of rainwater. This water can be used for drinking.")
        self.assertTrue(any("negation" in r for r in result.reasons))

    def test_clear_actor_recipient_swap_is_rejected(self):
        cases = (
            ("en", "Mina gave Adil the spare key. They meet at the community hall.",
             "Adil gave Mina the spare key. They meet at the community hall."),
            ("ur", "مینا نے عادل کو اضافی چابی دی۔ دونوں گلزار میں ملیں گے۔",
             "عادل نے مینا کو اضافی چابی دی۔ دونوں گلزار میں ملیں گے۔"),
        )
        for language, source, answer in cases:
            with self.subTest(language=language):
                result = check_summary(source, Attempt(answer, "stop", 20), language)
                self.assertTrue(any("appears reversed" in r for r in result.reasons))

    def test_does_not_call_model_again_for_passing_draft(self):
        draft = Attempt("Each tank holds 5,000 liters of rainwater. The garden used 500 liters yesterday.", "stop", 20)

        def fail_if_called(_):
            self.fail("A passing draft shouldn't trigger a rewrite")

        self.assertEqual(verified_response(self.source, "Prompt", "en", draft, fail_if_called).kind, "draft")

    def test_one_rewrite_and_labeled_extractive_fallback(self):
        calls = []
        wrong = Attempt("Each tank holds 1,000 liters of rainwater.", "stop", 10)

        def retry(prompt):
            calls.append(prompt)
            return wrong

        result = verified_response(self.source, "Prompt", "en", wrong, retry)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.kind, "excerpt")
        self.assertEqual(result.text, "Source excerpt\n\n" + self.source)
        self.assertIn("write exactly two complete sentences", calls[0])

    def test_urdu_excerpt_preserves_source_wording(self):
        passage = "فنی مرکز پیر کو کھلے گا۔  داخلہ دوپہر تک ہوگا۔"
        self.assertEqual(source_excerpt(passage, "ur"), passage)
        self.assertEqual(sentences("ایک جواب۔دوسرا جواب۔"), ["ایک جواب۔", "دوسرا جواب۔"])

    def test_empty_input_abstains(self):
        wrong = Attempt("A draft.", "stop", 3)
        self.assertEqual(verified_response("", "", "en", wrong, lambda _: wrong).kind, "abstention")

    def test_number_and_sentence_normalization(self):
        self.assertEqual(words("۵٬۰۰۰ لیٹر، پانچ ہزار لیٹر، five thousand five hundred liters"),
                         ["5000", "liter", "5000", "liter", "5500", "liter"])
        self.assertEqual(len(sentences("It starts at 10:30 p.m. on Wednesday. Admission is free.")), 2)

    def test_common_rewrite_prompt_both_arms(self):
        plain = rewrite_prompt("Source", "Draft text", "en")
        checked = rewrite_prompt("Source", "Draft text", "en", ("Check 500 against 5000",))
        self.assertEqual(checked.replace("\n\nItems to recheck\n- Check 500 against 5000", ""), plain)


if __name__ == "__main__":
    unittest.main()
