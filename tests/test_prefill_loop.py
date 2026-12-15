import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from wasl.prefill_loop import loop_qwen2_layers, loop_qwen2_prefill


class PrefillLoopTests(unittest.TestCase):
    def test_cache_free_training_reuses_layer_weights_with_gradients(self):
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=48, hidden_size=24, intermediate_size=48, num_hidden_layers=6,
            num_attention_heads=4, num_key_value_heads=2,
        )).train()
        ids = torch.tensor([[3, 4, 5, 6, 7]])
        projection = model.model.layers[1].self_attn.q_proj
        outputs = []

        def capture(_module, _inputs, output):
            output.retain_grad()
            outputs.append(output)

        hook = projection.register_forward_hook(capture)
        try:
            with loop_qwen2_layers(model, training=True) as trace:
                with self.assertRaisesRegex(ValueError, "cache-free"):
                    model(ids, use_cache=True)
                prediction = model(ids, labels=ids, use_cache=False)
                self.assertIsNone(prediction.past_key_values)
                prediction.loss.backward()
            self.assertEqual(trace.looped_layers, [1, 2, 3, 4])
            self.assertEqual(len(outputs), 2)
            self.assertTrue(all(torch.count_nonzero(value.grad).item() for value in outputs))
        finally:
            hook.remove()

    def test_full_prompt_loops_once_and_single_token_decode_uses_normal_cache(self):
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=48, hidden_size=24, intermediate_size=48, num_hidden_layers=6,
            num_attention_heads=4, num_key_value_heads=2,
        )).eval()
        prompt = torch.tensor([[3, 4, 5, 6, 7]])
        with torch.inference_mode():
            baseline = model(prompt, use_cache=True)
            with loop_qwen2_prefill(model) as trace:
                first = model(prompt, use_cache=True)
                for index in range(6):
                    self.assertEqual(first.past_key_values.get_seq_length(index), 5)
                # Upstream layers are identical at the first looped layer, so its
                # cached keys must be the same as the native first pass.
                torch.testing.assert_close(first.past_key_values.layers[1].keys,
                                           baseline.past_key_values.layers[1].keys, rtol=0, atol=0)
                self.assertFalse(torch.equal(first.logits, baseline.logits))
                one_token = model(torch.tensor([[8]]), past_key_values=first.past_key_values, use_cache=True)
                for index in range(6):
                    self.assertEqual(one_token.past_key_values.get_seq_length(index), 6)
            self.assertEqual(trace.looped_layers, [1, 2, 3, 4])
            self.assertEqual(trace.cached_decode_layers, 4)
            restored = model(prompt, use_cache=True)
            torch.testing.assert_close(restored.logits, baseline.logits, rtol=0, atol=0)

    def test_wrapper_is_removed_after_exception(self):
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=48, hidden_size=24, intermediate_size=48, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2,
        )).eval()
        original = model.model.layers[0].forward
        with self.assertRaisesRegex(ValueError, "smoke"):
            with loop_qwen2_prefill(model):
                raise ValueError("smoke")
        self.assertEqual(model.model.layers[0].forward, original)

    def test_decode_substeps_share_history_and_commit_only_the_first(self):
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=48, hidden_size=24, intermediate_size=48, num_hidden_layers=6,
            num_attention_heads=4, num_key_value_heads=2,
        )).eval()
        layer = model.model.layers[1]
        original = layer.forward
        snapshots = []

        def spy(hidden_states, **kwargs):
            cache = kwargs.get("past_key_values")
            if hidden_states.shape[1] == 1:
                snapshots.append((cache.get_seq_length(1), cache.layers[1].keys.clone()))
            return original(hidden_states, **kwargs)

        layer.forward = spy
        prompt = torch.tensor([[3, 4, 5, 6, 7]])
        with torch.inference_mode():
            with loop_qwen2_prefill(model):
                base = model(prompt, use_cache=True)
                base = model(torch.tensor([[8]]), past_key_values=base.past_key_values, use_cache=True)
            snapshots.clear()
            with loop_qwen2_layers(model, include_decode=True) as trace:
                looped = model(prompt, use_cache=True)
                looped = model(torch.tensor([[8]]), past_key_values=looped.past_key_values, use_cache=True)
                self.assertEqual([length for length, _ in snapshots], [5, 5])
                torch.testing.assert_close(snapshots[0][1], snapshots[1][1], rtol=0, atol=0)
                torch.testing.assert_close(looped.past_key_values.layers[1].keys,
                                           base.past_key_values.layers[1].keys, rtol=0, atol=0)
                self.assertFalse(torch.equal(looped.logits, base.logits))
                for index in range(6):
                    self.assertEqual(looped.past_key_values.get_seq_length(index), 6)
                self.assertEqual(trace.looped_layers, [1, 2, 3, 4])
                self.assertEqual(trace.looped_decode_layers, 4)
                self.assertEqual(trace.cached_decode_layers, 0)


if __name__ == "__main__":
    unittest.main()
