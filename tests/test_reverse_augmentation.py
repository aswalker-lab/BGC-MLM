# -*- coding: utf-8 -*-
"""
Tests for the reversed-BGC data augmentation (src.data.wrappers):
reverse_content_span, maybe_reverse_content_span, check_reverse_prob,
augmented_random_split, and the reverse_prob argument of the TokenId datasets.

A BGC read in either direction makes the same product, so reversing the token order is a
label-preserving augmentation. The tests pin down the two things that have to hold for the
tokens to stay valid: CLS/SEP/PAD keep their places, and the structural tokens
<gene>/<short-gap>/<long-gap> (which sit between two neighbouring domains and state a
symmetric relation about that pair) stay between the same two domains.
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.wrappers import (
    reverse_content_span, maybe_reverse_content_span, check_reverse_prob,
    augmented_random_split, DEFAULT_REVERSE_PROB,
    MLMTokenIdDataset, BGCClassificationTokenIdDataset, BGCRegressionTokenIdDataset,
    BGCMultiTaskTokenIdDataset,
)

# PAD must be index 0 (asserted by src.data.loading); structural tokens after the specials,
# as src.training.trainer.BGCTrainer builds the vocabulary
TOKEN_LIST = ["PAD", "CLS", "SEP", "MASK", "UNK",
              "<gene>", "<short-gap>", "<long-gap>",
              "PF00001", "PF00002", "PF00003", "PF00004"]
PAD, CLS, SEP = 0, 1, 2
STRUCTURAL = {TOKEN_LIST.index(t) for t in ("<gene>", "<short-gap>", "<long-gap>")}
SEQ_LEN = 12


def encode(tokens):
    """ CLS + tokens + SEP, padded to SEQ_LEN, as src.data.loading stores a BGC. """
    ids = [CLS] + [TOKEN_LIST.index(t) for t in tokens] + [SEP]
    return torch.tensor(ids + [PAD] * (SEQ_LEN - len(ids)), dtype=torch.long)


# PF1 <gene> PF2 <short-gap> PF3: two genes, PF2 and PF3 on the second one
EXAMPLE = ["PF00001", "<gene>", "PF00002", "<short-gap>", "PF00003"]


class TestReverseContentSpan:

    def test_reverses_only_between_cls_and_sep(self):
        reversed_sequence = reverse_content_span(encode(EXAMPLE))
        assert reversed_sequence.tolist() == encode(
            ["PF00003", "<short-gap>", "PF00002", "<gene>", "PF00001"]).tolist()

    def test_cls_sep_and_pad_keep_their_places(self):
        sequence = encode(EXAMPLE)
        reversed_sequence = reverse_content_span(sequence)
        assert reversed_sequence[0].item() == CLS
        assert reversed_sequence[len(EXAMPLE) + 1].item() == SEP
        # padding stays trailing: batch_padding_collate trims to the last non-PAD position
        assert (reversed_sequence[len(EXAMPLE) + 2:] == PAD).all()
        assert (reversed_sequence[:len(EXAMPLE) + 2] != PAD).all()

    def test_token_multiset_is_preserved(self):
        sequence = encode(EXAMPLE)
        reversed_sequence = reverse_content_span(sequence)
        assert sorted(reversed_sequence.tolist()) == sorted(sequence.tolist())

    def test_structural_tokens_stay_between_the_same_two_domains(self):
        """
        The relation a structural token states is symmetric, so after the flip each one
        must still separate the same pair of domains (in the other order).
        """
        sequence = encode(EXAMPLE)
        reversed_sequence = reverse_content_span(sequence)

        def neighbour_pairs(ids):
            content = ids[1:int((ids != PAD).sum()) - 1].tolist()
            return {(content[i - 1], content[i], content[i + 1])
                    for i in range(1, len(content) - 1) if content[i] in STRUCTURAL}

        assert {(right, token, left) for left, token, right in neighbour_pairs(sequence)} \
            == neighbour_pairs(reversed_sequence)

    def test_never_starts_or_ends_with_a_structural_token(self):
        """
        A structural token is only ever emitted between two domains, so reversal cannot
        move one next to CLS or SEP.
        """
        reversed_sequence = reverse_content_span(encode(EXAMPLE))
        length = int((reversed_sequence != PAD).sum())
        assert reversed_sequence[1].item() not in STRUCTURAL
        assert reversed_sequence[length - 2].item() not in STRUCTURAL

    def test_double_reversal_is_the_identity(self):
        sequence = encode(EXAMPLE)
        assert reverse_content_span(reverse_content_span(sequence)).tolist() == sequence.tolist()

    def test_input_is_not_modified(self):
        sequence = encode(EXAMPLE)
        before = sequence.clone()
        reverse_content_span(sequence)
        assert sequence.tolist() == before.tolist()

    def test_unpadded_sequence(self):
        """ A BGC that fills max_bgc_length has no PAD to find the content span by. """
        tokens = [f"PF0000{(i % 4) + 1}" for i in range(SEQ_LEN - 2)]
        reversed_sequence = reverse_content_span(encode(tokens))
        assert reversed_sequence.tolist() == encode(list(reversed(tokens))).tolist()

    @pytest.mark.parametrize("tokens", [[], ["PF00001"]])
    def test_nothing_to_reverse(self, tokens):
        """ Fewer than two content tokens: returned unchanged, never corrupted. """
        sequence = encode(tokens)
        assert reverse_content_span(sequence).tolist() == sequence.tolist()


class TestMaybeReverse:

    def test_probability_zero_never_reverses(self):
        sequence = encode(EXAMPLE)
        for _ in range(20):
            assert maybe_reverse_content_span(sequence, 0.0).tolist() == sequence.tolist()

    def test_probability_one_always_reverses(self):
        sequence = encode(EXAMPLE)
        expected = reverse_content_span(sequence).tolist()
        for _ in range(20):
            assert maybe_reverse_content_span(sequence, 1.0).tolist() == expected

    def test_both_orientations_appear(self):
        sequence = encode(EXAMPLE)
        torch.manual_seed(0)
        seen = {tuple(maybe_reverse_content_span(sequence, 0.5).tolist()) for _ in range(50)}
        assert len(seen) == 2

    def test_reproducible_given_the_torch_seed(self):
        sequence = encode(EXAMPLE)
        draw = lambda: [maybe_reverse_content_span(sequence, 0.5).tolist() for _ in range(20)]
        torch.manual_seed(7)
        first = draw()
        torch.manual_seed(7)
        assert draw() == first


class TestCheckReverseProb:

    def test_default_is_one_half(self):
        assert DEFAULT_REVERSE_PROB == 0.5

    @pytest.mark.parametrize("value", [0, 0.5, 1])
    def test_accepts_valid_values(self, value):
        assert check_reverse_prob(value) == float(value)

    @pytest.mark.parametrize("value", [-0.1, 1.1])
    def test_rejects_out_of_range(self, value):
        with pytest.raises(ValueError):
            check_reverse_prob(value)


def token_id_matrix(n_bgcs=10):
    return np.stack([encode(EXAMPLE).numpy().astype(np.int32) for _ in range(n_bgcs)])


class TestDatasetReverseProb:
    """ reverse_prob of the TokenId datasets: 0 reproduces the stored row exactly. """

    def test_mlm_dataset_default_is_off(self):
        data = token_id_matrix()
        dataset = MLMTokenIdDataset(data, TOKEN_LIST, seq_len=SEQ_LEN)
        assert dataset.reverse_prob == 0.0

    def test_mlm_dataset_reverses_before_masking(self):
        """
        With reverse_prob 1 and the masking disabled by its own randomness, the unmasked
        positions of bert_input are the reversed sequence, and bert_label lines up with it.
        """
        data = token_id_matrix(1)
        dataset = MLMTokenIdDataset(data, TOKEN_LIST, seq_len=SEQ_LEN, reverse_prob=1.0)
        expected = reverse_content_span(encode(EXAMPLE))
        torch.manual_seed(0)
        for _ in range(10):
            item = dataset[0]
            selected = item["bert_label"] != PAD
            # every position the masking left alone holds the reversed sequence's token
            assert (item["bert_input"][~selected] == expected[~selected]).all()
            # the labels are the reversed sequence's tokens at the selected positions
            assert (item["bert_label"][selected] == expected[selected]).all()
            # CLS/SEP/PAD are never selected, so they survive the masking too
            assert item["bert_input"][0].item() == CLS
            assert item["bert_input"][len(EXAMPLE) + 1].item() == SEP

    @pytest.mark.parametrize("make_dataset", [
        lambda data, p: BGCClassificationTokenIdDataset(
            data, TOKEN_LIST, np.ones((len(data), 3), dtype=np.int64), seq_len=SEQ_LEN, reverse_prob=p),
        lambda data, p: BGCRegressionTokenIdDataset(
            data, TOKEN_LIST, np.ones((len(data), 2), dtype=np.float32), seq_len=SEQ_LEN, reverse_prob=p),
        lambda data, p: BGCMultiTaskTokenIdDataset(
            data, TOKEN_LIST, [np.ones((len(data), 2), dtype=np.float32)],
            [np.ones((len(data), 2), dtype=np.float32)], seq_len=SEQ_LEN, reverse_prob=p),
    ], ids=["classification", "regression", "multitask"])
    def test_finetuning_datasets(self, make_dataset):
        data = token_id_matrix(4)
        stored = encode(EXAMPLE).tolist()
        reversed_stored = reverse_content_span(encode(EXAMPLE)).tolist()

        plain = make_dataset(data, 0.0)
        assert plain.reverse_prob == 0.0
        assert plain[0]["bert_input"].tolist() == stored

        augmented = make_dataset(data, 1.0)
        item = augmented[0]
        assert item["bert_input"].tolist() == reversed_stored
        # bert_label still masks out CLS/SEP/PAD and matches bert_input elsewhere
        label = item["bert_label"]
        assert label[0].item() == 0 and label[len(EXAMPLE) + 1].item() == 0
        assert label[1:len(EXAMPLE) + 1].tolist() == item["bert_input"][1:len(EXAMPLE) + 1].tolist()

    def test_dataset_rejects_an_invalid_probability(self):
        with pytest.raises(ValueError):
            MLMTokenIdDataset(token_id_matrix(2), TOKEN_LIST, seq_len=SEQ_LEN, reverse_prob=2.0)


class TestAugmentedRandomSplit:

    def _datasets(self, n_bgcs=10):
        data = token_id_matrix(n_bgcs)
        labels = np.ones((n_bgcs, 3), dtype=np.int64)
        return (BGCClassificationTokenIdDataset(data, TOKEN_LIST, labels, seq_len=SEQ_LEN, reverse_prob=1.0),
                BGCClassificationTokenIdDataset(data, TOKEN_LIST, labels, seq_len=SEQ_LEN))

    def test_split_matches_random_split_with_the_same_seed(self):
        from torch.utils.data import random_split
        train_dataset, eval_dataset = self._datasets()
        torch.manual_seed(123)
        expected_train, expected_val = random_split(train_dataset, [8, 2])
        expected = (list(expected_train.indices), list(expected_val.indices))
        torch.manual_seed(123)
        train_set, val_set, eval_train_set = augmented_random_split(train_dataset, eval_dataset, 8)
        assert (list(train_set.indices), list(val_set.indices)) == expected
        assert list(eval_train_set.indices) == list(train_set.indices)

    def test_only_the_training_split_is_augmented(self):
        train_dataset, eval_dataset = self._datasets()
        train_set, val_set, eval_train_set = augmented_random_split(train_dataset, eval_dataset, 8)
        stored = encode(EXAMPLE).tolist()
        reversed_stored = reverse_content_span(encode(EXAMPLE)).tolist()
        assert train_set[0]["bert_input"].tolist() == reversed_stored
        assert val_set[0]["bert_input"].tolist() == stored
        assert eval_train_set[0]["bert_input"].tolist() == stored

    def test_mismatched_lengths_are_rejected(self):
        train_dataset, _ = self._datasets(10)
        _, eval_dataset = self._datasets(9)
        with pytest.raises(ValueError):
            augmented_random_split(train_dataset, eval_dataset, 8)
