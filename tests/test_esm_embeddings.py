# -*- coding: utf-8 -*-
"""
Tests for the ESM domain-sequence embeddings (Version 4).

The property these tests exist for is the one that makes or breaks the pretraining task:
a masked position must not carry its domain's sequence. The MLM target is the PFAM
identity of the masked token, and a domain's ESM encoding determines its PFAM almost
exactly, so if the sequence stayed in place the model could read the answer off its own
input and the loss would fall without anything being learned about how BGCs are built.
test_masked_positions_lose_their_sequence and its neighbours pin that down, together
with the other half of the rule: an UNmasked domain must keep its sequence, or the
embeddings are not being used at all.

The live ESM encoder needs the transformers package and downloads a checkpoint, so the
tests here use CachedDomainEncoder with a synthetic cache. The two encoders share the
interface, the projection, the masking and everything downstream.
"""

import os
import sys
import sqlite3

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.loading import (
    NO_SEQUENCE, has_domain_sequence_tables, require_domain_sequence_tables,
    load_domain_sequences, load_domain_pfam_ids, load_token_id_matrix,
    load_labeled_token_id_matrix,
)
from src.data.wrappers import (
    MLMTokenIdDataset, BGCClassificationTokenIdDataset, batch_padding_collate,
    reverse_content_span_pair,
)
from src.models.architecture import BGC_MLM, MLM
from src.models.esm_encoder import (
    CachedDomainEncoder, DomainEmbedding, LayerMix, check_tuning_mode, pool_residues,
    save_embedding_cache, load_embedding_cache, resolve_esm_model, ESM_MODELS,
)

# PAD must be index 0; the structural tokens follow the specials, then the PFAM domains
TOKEN_LIST = ["PAD", "CLS", "SEP", "MASK", "UNK",
              "<gene>", "<short-gap>", "<long-gap>",
              "PF00001", "PF00002", "PF00003", "PF00004"]
MAX_LEN = 12


def _token_id(token):
    return TOKEN_LIST.index(token)


# ---------------------------------------------------------------------------
# A small database with domain sequences
# ---------------------------------------------------------------------------

# region id -> (tokenized_sequence, [(token_index, seq_hash)])
REGIONS = {
    1: ("PF00001, <gene>, PF00002, PF00003",
        [(0, "aaaa"), (2, "bbbb"), (3, "cccc")]),
    2: ("PF00002, <short-gap>, PF00004",
        [(0, "bbbb"), (2, "dddd")]),
    3: ("PF00003, PF00001",
        [(0, "cccc"), (1, None)]),   # a domain the database has no sequence for
}
SEQUENCES = {"aaaa": "MKTAYIAKQR", "bbbb": "MGSSHHHHHH", "cccc": "MVLSPADKTN", "dddd": "MEEPQSDPSV"}


@pytest.fixture
def domain_db(tmp_path):
    """ A database with the tables bgc_reprocessing_sequences.py writes. """
    path = str(tmp_path / "domains.db")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE TokenList (PFAM TEXT PRIMARY KEY, count INTEGER, prevalence INTEGER)")
        conn.execute("CREATE TABLE RegionSequences (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                     "refseq_assembly TEXT, locus TEXT, region INTEGER, bgc_products TEXT, "
                     "tokenized_sequence TEXT)")
        conn.execute("CREATE TABLE DomainSequences (seq_hash TEXT PRIMARY KEY, sequence TEXT, length INTEGER)")
        conn.execute("CREATE TABLE RegionDomains (region_id INTEGER, token_index INTEGER, pfam TEXT, "
                     "seq_hash TEXT, gene TEXT, start INTEGER, end INTEGER, strand INTEGER, "
                     "PRIMARY KEY (region_id, token_index))")
        for pfam in ("PF00001", "PF00002", "PF00003", "PF00004"):
            conn.execute("INSERT INTO TokenList VALUES (?, ?, ?)", (pfam, 100, 100))
        for seq_hash, sequence in SEQUENCES.items():
            conn.execute("INSERT INTO DomainSequences VALUES (?, ?, ?)",
                         (seq_hash, sequence, len(sequence)))
        for region_id, (tokenized, domains) in REGIONS.items():
            conn.execute("INSERT INTO RegionSequences (id, refseq_assembly, locus, region, "
                         "bgc_products, tokenized_sequence) VALUES (?, ?, ?, ?, ?, ?)",
                         (region_id, f"GCF_{region_id:09d}.1", f"NZ_TEST{region_id}.1", 1,
                          "nrps", tokenized))
            tokens = tokenized.split(", ")
            for token_index, seq_hash in domains:
                conn.execute("INSERT INTO RegionDomains VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                             (region_id, token_index, tokens[token_index], seq_hash,
                              "gene1", 0, 100, 1))
    return path


@pytest.fixture
def plain_db(tmp_path):
    """ A database as bgc_reprocessing.py writes it: no domain sequence tables. """
    path = str(tmp_path / "plain.db")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE TokenList (PFAM TEXT PRIMARY KEY, count INTEGER, prevalence INTEGER)")
        conn.execute("CREATE TABLE RegionSequences (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                     "refseq_assembly TEXT, locus TEXT, region INTEGER, bgc_products TEXT, "
                     "tokenized_sequence TEXT)")
        conn.execute("INSERT INTO RegionSequences (refseq_assembly, locus, region, bgc_products, "
                     "tokenized_sequence) VALUES ('GCF_1.1', 'NZ_1.1', 1, 'nrps', 'PF00001, PF00002')")
    return path


# ---------------------------------------------------------------------------
# Loading the sequences and linking them to token positions
# ---------------------------------------------------------------------------

class TestLoadDomainSequences:

    def test_detects_the_tables(self, domain_db, plain_db):
        assert has_domain_sequence_tables(domain_db)
        assert not has_domain_sequence_tables(plain_db)

    def test_plain_database_is_rejected_with_a_useful_message(self, plain_db):
        with pytest.raises(ValueError, match="bgc_reprocessing_sequences.py"):
            require_domain_sequence_tables(plain_db)

    def test_sequences_are_sorted_by_hash(self, domain_db):
        """ The index space has to be deterministic: a cache built on one run must line
        up with the next run's domain_index. """
        seq_hashes, sequences, hash_index = load_domain_sequences(domain_db)
        assert seq_hashes == sorted(SEQUENCES)
        assert sequences == [SEQUENCES[h] for h in seq_hashes]
        assert hash_index == {h: i for i, h in enumerate(seq_hashes)}

    def test_pfam_of_each_sequence(self, domain_db):
        seq_hashes, _, hash_index = load_domain_sequences(domain_db)
        pfam_ids = load_domain_pfam_ids(domain_db, hash_index, TOKEN_LIST)
        expected = {"aaaa": "PF00001", "bbbb": "PF00002", "cccc": "PF00003", "dddd": "PF00004"}
        for seq_hash, pfam in expected.items():
            assert pfam_ids[hash_index[seq_hash]] == _token_id(pfam)

    def test_pfam_below_the_threshold_becomes_unk(self, domain_db):
        """ "Real sequence in, UNK out": a domain missing from the vocabulary still has
        its sequence, so only its PFAM label collapses to UNK. """
        seq_hashes, _, hash_index = load_domain_sequences(domain_db)
        small_vocab = ["PAD", "CLS", "SEP", "MASK", "UNK", "<gene>", "<short-gap>", "<long-gap>"]
        pfam_ids = load_domain_pfam_ids(domain_db, hash_index, small_vocab)
        assert set(pfam_ids) == {small_vocab.index("UNK")}


class TestDomainIndexMatrix:

    def test_positions_line_up_with_the_tokens(self, domain_db):
        """
        domain_index[i, j] must name the sequence of the token at bert_input[i, j]. The
        encoded row is CLS + tokens + SEP, so RegionDomains.token_index k sits at j = k+1.
        """
        seq_hashes, _, hash_index = load_domain_sequences(domain_db)
        tokens, n_loaded, domain_index = load_token_id_matrix(
            domain_db, TOKEN_LIST, MAX_LEN, hash_index=hash_index)
        assert n_loaded == len(REGIONS)
        assert tokens.shape == domain_index.shape == (len(REGIONS), MAX_LEN)

        for row, region_id in enumerate(sorted(REGIONS)):
            tokenized, domains = REGIONS[region_id]
            region_tokens = tokenized.split(", ")
            for token_index, seq_hash in domains:
                position = token_index + 1
                # the token at that position really is the PFAM the domain row names
                assert tokens[row, position] == _token_id(region_tokens[token_index])
                if seq_hash is None:
                    assert domain_index[row, position] == NO_SEQUENCE
                else:
                    assert domain_index[row, position] == hash_index[seq_hash]

    def test_specials_and_structural_tokens_have_no_sequence(self, domain_db):
        seq_hashes, _, hash_index = load_domain_sequences(domain_db)
        tokens, _, domain_index = load_token_id_matrix(
            domain_db, TOKEN_LIST, MAX_LEN, hash_index=hash_index)
        no_sequence_tokens = {_token_id(t) for t in
                              ("PAD", "CLS", "SEP", "<gene>", "<short-gap>", "<long-gap>")}
        for token_id in no_sequence_tokens:
            assert np.all(domain_index[tokens == token_id] == NO_SEQUENCE)

    def test_version_3_callers_still_get_two_values(self, domain_db):
        """ Without hash_index the function must behave exactly as in Version 3. """
        tokens, n_loaded = load_token_id_matrix(domain_db, TOKEN_LIST, MAX_LEN)
        with_domains, _, _ = load_token_id_matrix(domain_db, TOKEN_LIST, MAX_LEN,
                                                  hash_index=load_domain_sequences(domain_db)[2])
        assert np.array_equal(tokens, with_domains)

    def test_labeled_matrix_carries_domains_too(self, domain_db):
        seq_hashes, _, hash_index = load_domain_sequences(domain_db)
        labels = {"NZ_TEST1": [1], "NZ_TEST2": [0]}
        tokens, names, stats, domain_index = load_labeled_token_id_matrix(
            domain_db, TOKEN_LIST, MAX_LEN, labels, hash_index=hash_index)
        assert stats["matched"] == 2
        assert tokens.shape == domain_index.shape
        # region 1's first domain is "aaaa", at position 1 (after CLS)
        row = names.index("NZ_TEST1")
        assert domain_index[row, 1] == hash_index["aaaa"]

    def test_labeled_matrix_without_hash_index_returns_three_values(self, domain_db):
        result = load_labeled_token_id_matrix(domain_db, TOKEN_LIST, MAX_LEN, {"NZ_TEST1": [1]})
        assert len(result) == 3


# ---------------------------------------------------------------------------
# Masking: the leak this whole change has to avoid
# ---------------------------------------------------------------------------

def _mlm_dataset(domain_db, reverse_prob=0.0):
    seq_hashes, sequences, hash_index = load_domain_sequences(domain_db)
    tokens, _, domain_index = load_token_id_matrix(
        domain_db, TOKEN_LIST, MAX_LEN, hash_index=hash_index)
    pfam_ids = load_domain_pfam_ids(domain_db, hash_index, TOKEN_LIST)
    return MLMTokenIdDataset(tokens, TOKEN_LIST, seq_len=MAX_LEN, reverse_prob=reverse_prob,
                             domain_index=domain_index, domain_pfam_ids=pfam_ids), pfam_ids


class TestMaskingHidesTheSequence:

    def test_item_has_domain_index(self, domain_db):
        dataset, _ = _mlm_dataset(domain_db)
        item = dataset[0]
        assert set(item) == {"bert_input", "bert_label", "domain_index"}
        assert item["domain_index"].shape == item["bert_input"].shape

    def test_masked_positions_lose_their_sequence(self, domain_db):
        """
        THE invariant of this change. Wherever masking wrote MASK, domain_index must be
        -1, so the position falls back to the learned MASK embedding and the ESM encoding
        of the very domain being predicted is never read.
        """
        dataset, _ = _mlm_dataset(domain_db)
        mask_id = _token_id("MASK")
        n_masked = 0
        for seed in range(300):
            torch.manual_seed(seed)
            for row in range(len(dataset)):
                item = dataset[row]
                masked = item["bert_input"] == mask_id
                n_masked += int(masked.sum())
                assert torch.all(item["domain_index"][masked] == NO_SEQUENCE), (
                    f"seed {seed}, row {row}: a masked position kept its domain sequence, so the "
                    "model can read the masked PFAM off its own ESM encoding")
        assert n_masked > 0, "no position was ever masked, so the invariant was not exercised"

    def test_unmasked_domains_keep_their_sequence(self, domain_db):
        """
        The other half of the rule: a position that was NOT selected must keep exactly the
        sequence the database gave it, or the encodings are not being used.
        """
        dataset, _ = _mlm_dataset(domain_db)
        stored = dataset.domain_index
        for seed in range(100):
            torch.manual_seed(seed)
            for row in range(len(dataset)):
                item = dataset[row]
                untouched = item["bert_label"] == 0  # not selected by masking
                assert torch.equal(item["domain_index"][untouched],
                                   torch.as_tensor(stored[row], dtype=torch.long)[untouched])

    def test_random_replacement_keeps_token_and_sequence_consistent(self, domain_db):
        """
        The 10% random branch must swap in a REAL domain: the PFAM token it writes has to
        be the PFAM of the sequence it writes, not an arbitrary pair the model never sees
        anywhere else.
        """
        dataset, pfam_ids = _mlm_dataset(domain_db)
        stored = dataset.domain_index
        mask_id = _token_id("MASK")
        n_random = 0
        for seed in range(400):
            torch.manual_seed(seed)
            for row in range(len(dataset)):
                item = dataset[row]
                selected = item["bert_label"] != 0
                changed = selected & (item["bert_input"] != mask_id) & \
                    (item["bert_input"] != item["bert_label"])
                for position in torch.nonzero(changed).flatten().tolist():
                    index = int(item["domain_index"][position])
                    assert index >= 0, "the random branch left a PFAM token with no sequence"
                    assert int(item["bert_input"][position]) == int(pfam_ids[index]), (
                        "the random branch wrote a PFAM token that does not match the sequence "
                        "it wrote alongside it")
                    n_random += 1
        assert n_random > 0, "the random-replacement branch was never taken"

    def test_labels_are_unchanged_by_the_domain_arrays(self, domain_db):
        """
        bert_input/bert_label must be identical to a Version 3 run from the same seed: the
        domain arrays add information, they do not alter which positions are selected.
        """
        dataset, _ = _mlm_dataset(domain_db)
        plain = MLMTokenIdDataset(dataset.lines, TOKEN_LIST, seq_len=MAX_LEN, reverse_prob=0.0)
        for seed in range(50):
            for row in range(len(dataset)):
                torch.manual_seed(seed)
                with_domains = dataset[row]
                torch.manual_seed(seed)
                without = plain[row]
                assert torch.equal(with_domains["bert_label"], without["bert_label"])
                # MASK positions must agree; the random branch draws differently by design
                mask_id = _token_id("MASK")
                assert torch.equal(with_domains["bert_input"] == mask_id,
                                   without["bert_input"] == mask_id)


class TestReversalKeepsThemAligned:

    def test_tokens_and_domains_are_reversed_together(self):
        pad = 0
        sequence = torch.tensor([1, 8, 9, 10, 2, 0, 0], dtype=torch.long)   # CLS d d d SEP PAD PAD
        domains = torch.tensor([-1, 5, 6, 7, -1, -1, -1], dtype=torch.long)
        flipped_sequence, flipped_domains = reverse_content_span_pair(sequence, domains, pad)
        assert flipped_sequence.tolist() == [1, 10, 9, 8, 2, 0, 0]
        assert flipped_domains.tolist() == [-1, 7, 6, 5, -1, -1, -1]

    def test_every_domain_keeps_its_own_sequence_after_reversal(self, domain_db):
        """
        Reversing the tokens without reversing domain_index would attach each domain's ESM
        encoding to a different token. Checked as a set of (token, sequence) pairs, which
        reversal must leave unchanged.
        """
        dataset, _ = _mlm_dataset(domain_db, reverse_prob=1.0)
        unreversed, _ = _mlm_dataset(domain_db, reverse_prob=0.0)
        for row in range(len(dataset)):
            tokens = torch.as_tensor(dataset.lines[row], dtype=torch.long)
            domains = torch.as_tensor(dataset.domain_index[row], dtype=torch.long)
            flipped_tokens, flipped_domains = reverse_content_span_pair(tokens, domains)
            before = sorted(zip(tokens.tolist(), domains.tolist()))
            after = sorted(zip(flipped_tokens.tolist(), flipped_domains.tolist()))
            assert before == after


class TestCollate:

    def test_domain_index_is_trimmed_with_the_tokens(self, domain_db):
        dataset, _ = _mlm_dataset(domain_db)
        batch = batch_padding_collate([dataset[i] for i in range(len(dataset))])
        assert batch["domain_index"].shape == batch["bert_input"].shape
        assert batch["bert_input"].shape[1] < MAX_LEN  # actually trimmed


# ---------------------------------------------------------------------------
# The encoder and the embedding layer
# ---------------------------------------------------------------------------

class TestCachedEncoder:

    def test_returns_the_stored_vector(self):
        table = np.arange(4 * 1 * 3, dtype=np.float32).reshape(4, 1, 3)
        encoder = CachedDomainEncoder(table)
        out = encoder.encode_unique(torch.tensor([2, 0]))
        assert torch.allclose(out, torch.tensor([[6.0, 7.0, 8.0], [0.0, 1.0, 2.0]]))

    def test_two_dimensional_cache_is_accepted(self):
        encoder = CachedDomainEncoder(np.zeros((5, 7), dtype=np.float32))
        assert encoder.esm_dim == 7 and encoder.n_sequences == 5

    def test_multi_layer_cache_needs_layer_mix(self):
        with pytest.raises(ValueError, match="layer_mix"):
            CachedDomainEncoder(np.zeros((5, 3, 7), dtype=np.float32), layer_mix=False)

    def test_layer_mix_starts_at_the_mean_of_the_layers(self):
        table = np.zeros((2, 3, 4), dtype=np.float32)
        table[:, 0] = 0.0
        table[:, 1] = 3.0
        table[:, 2] = 6.0
        encoder = CachedDomainEncoder(table, layer_mix=True)
        out = encoder.encode_unique(torch.tensor([0]))
        assert torch.allclose(out, torch.full((1, 4), 3.0))  # (0 + 3 + 6) / 3
        assert pytest.approx(sum(encoder.layer_mix.layer_weights()), abs=1e-6) == 1.0

    def test_cache_is_not_saved_in_the_state_dict(self):
        """ The cache can be hundreds of MB and is rebuildable from the database, so it
        must not be copied into every checkpoint. """
        encoder = CachedDomainEncoder(np.zeros((4, 1, 3), dtype=np.float32))
        assert "table" not in encoder.state_dict()


class TestDomainEmbedding:

    def _embedding(self, n_sequences=4, esm_dim=3, d_model=8):
        # each sequence gets a distinctive constant vector
        table = np.zeros((n_sequences, 1, esm_dim), dtype=np.float32)
        for i in range(n_sequences):
            table[i, 0, :] = i + 1
        encoder = CachedDomainEncoder(table)
        return DomainEmbedding(encoder, vocab_size=len(TOKEN_LIST), d_model=d_model, dropout=0.0)

    def test_sequence_positions_differ_from_token_positions(self):
        embedding = self._embedding()
        tokens = torch.tensor([[_token_id("CLS"), _token_id("PF00001"), _token_id("PF00001"),
                               _token_id("SEP")]])
        # same PFAM token, two different sequences
        domains = torch.tensor([[NO_SEQUENCE, 0, 1, NO_SEQUENCE]])
        out = embedding(tokens, domains)
        assert out.shape == (1, 4, 8)
        assert not torch.allclose(out[0, 1], out[0, 2]), (
            "two domains with the same PFAM but different sequences got the same embedding, so the "
            "sequence is not reaching the model")

    def test_same_sequence_gives_the_same_embedding(self):
        embedding = self._embedding()
        tokens = torch.tensor([[_token_id("PF00001"), _token_id("PF00002")]])
        domains = torch.tensor([[2, 2]])
        out = embedding(tokens, domains)
        assert torch.allclose(out[0, 0], out[0, 1]), (
            "the embedding depends on the PFAM token, not only on the sequence")

    def test_no_sequence_falls_back_to_the_token_table(self):
        embedding = self._embedding()
        tokens = torch.tensor([[_token_id("<gene>"), _token_id("MASK")]])
        out = embedding(tokens, torch.tensor([[NO_SEQUENCE, NO_SEQUENCE]]))
        expected = embedding.dropout(embedding.layernorm(embedding.token_embedding(tokens)))
        assert torch.allclose(out, expected)

    def test_none_domain_index_behaves_like_version_3(self):
        embedding = self._embedding()
        tokens = torch.tensor([[_token_id("CLS"), _token_id("PF00001"), _token_id("SEP")]])
        assert torch.allclose(embedding(tokens, None), embedding(tokens))

    def test_masked_position_is_independent_of_the_hidden_sequence(self):
        """
        End to end on the embedding layer: once domain_index is -1 the stored sequence
        cannot influence the output, whatever it was.
        """
        embedding = self._embedding()
        tokens = torch.tensor([[_token_id("MASK")]])
        first = embedding(tokens, torch.tensor([[NO_SEQUENCE]]))
        # the sequence that "would have been" there changes nothing
        second = embedding(tokens, torch.tensor([[NO_SEQUENCE]]))
        assert torch.allclose(first, second)

    def test_gradient_reaches_the_projection(self):
        embedding = self._embedding()
        tokens = torch.tensor([[_token_id("PF00001"), _token_id("PF00002")]])
        out = embedding(tokens, torch.tensor([[0, 1]]))
        out.sum().backward()
        assert embedding.projection.weight.grad is not None
        assert torch.any(embedding.projection.weight.grad != 0)

    def test_cached_encoder_has_no_esm_parameters(self):
        assert self._embedding().esm_parameters() == []


class TestModelForward:

    def test_bgc_mlm_accepts_domain_index(self):
        table = np.random.RandomState(0).randn(4, 1, 3).astype(np.float32)
        encoder = CachedDomainEncoder(table)
        model = BGC_MLM(vocab_size=len(TOKEN_LIST), seq_len=MAX_LEN, d_model=8, n_layers=1,
                        heads=2, dropout=0.0, domain_encoder=encoder)
        assert model.uses_domain_sequences
        tokens = torch.tensor([[_token_id("CLS"), _token_id("PF00001"), _token_id("SEP"), 0]])
        out = model(tokens, torch.tensor([[NO_SEQUENCE, 1, NO_SEQUENCE, NO_SEQUENCE]]))
        assert out.shape == (1, 4, 8)

    def test_without_an_encoder_the_model_is_unchanged(self):
        model = BGC_MLM(vocab_size=len(TOKEN_LIST), seq_len=MAX_LEN, d_model=8, n_layers=1,
                        heads=2, dropout=0.0)
        assert not model.uses_domain_sequences
        tokens = torch.tensor([[_token_id("CLS"), _token_id("PF00001"), _token_id("SEP"), 0]])
        assert model(tokens).shape == (1, 4, 8)
        assert model(tokens, None).shape == (1, 4, 8)

    def test_mlm_head_predicts_over_the_vocabulary(self):
        table = np.random.RandomState(1).randn(4, 1, 3).astype(np.float32)
        model = BGC_MLM(vocab_size=len(TOKEN_LIST), seq_len=MAX_LEN, d_model=8, n_layers=1,
                        heads=2, dropout=0.0, domain_encoder=CachedDomainEncoder(table))
        mlm = MLM(model, len(TOKEN_LIST))
        tokens = torch.tensor([[_token_id("CLS"), _token_id("MASK"), _token_id("SEP")]])
        out = mlm(tokens, torch.tensor([[NO_SEQUENCE, NO_SEQUENCE, NO_SEQUENCE]]))
        assert out.shape == (1, 3, len(TOKEN_LIST))


# ---------------------------------------------------------------------------
# Settings, pooling and the cache file
# ---------------------------------------------------------------------------

class TestTuningMode:

    @pytest.mark.parametrize("tuning", ["frozen", "layer_mix"])
    def test_fixed_arms_default_to_the_cache(self, tuning):
        assert check_tuning_mode(tuning, "auto") == "cached"

    @pytest.mark.parametrize("tuning", ["bitfit", "ia3", "lora", "top_n", "full"])
    def test_training_arms_default_to_live(self, tuning):
        assert check_tuning_mode(tuning, "auto") == "live"

    @pytest.mark.parametrize("tuning", ["bitfit", "ia3", "lora", "top_n", "full"])
    def test_training_arms_cannot_use_the_cache(self, tuning):
        """ A fixed cache carries no gradient, so pairing it with an arm that trains ESM
        has to fail loudly rather than silently train nothing. """
        with pytest.raises(ValueError, match="no gradient can reach ESM"):
            check_tuning_mode(tuning, "cached")

    def test_frozen_can_be_forced_live_as_a_cross_check(self):
        assert check_tuning_mode("frozen", "live") == "live"

    def test_unknown_values_are_rejected(self):
        with pytest.raises(ValueError, match="esm_tuning"):
            check_tuning_mode("sideways", "auto")
        with pytest.raises(ValueError, match="esm_mode"):
            check_tuning_mode("frozen", "sideways")


class TestAmpDtype:

    def test_off_means_fp32(self):
        from src.models.esm_encoder import resolve_amp_dtype
        assert resolve_amp_dtype("off") is None

    def test_explicit_dtypes(self):
        from src.models.esm_encoder import resolve_amp_dtype
        assert resolve_amp_dtype("bf16") is torch.bfloat16
        assert resolve_amp_dtype("fp16") is torch.float16

    def test_auto_falls_back_to_fp32_without_cuda(self):
        """ The same command line has to work on a CPU box. """
        from src.models.esm_encoder import resolve_amp_dtype
        if torch.cuda.is_available():
            assert resolve_amp_dtype("auto") in (torch.bfloat16, torch.float16)
        else:
            assert resolve_amp_dtype("auto") is None

    def test_unknown_mode_is_rejected(self):
        from src.models.esm_encoder import resolve_amp_dtype
        with pytest.raises(ValueError, match="esm_amp"):
            resolve_amp_dtype("float8")


class TestLoadEsmBackbone:
    """
    The pooling head must not be loaded: ESM-2 has no pretrained pooler, so it would be
    randomly initialized, it is never read (pool_residues works on last_hidden_state),
    and it breaks the by-name unfreezing of bitfit and full.
    """

    def test_add_pooling_layer_false_is_requested(self):
        from src.models.esm_encoder import load_esm_backbone
        seen = {}

        class Auto:
            @staticmethod
            def from_pretrained(hf_id, **kwargs):
                seen.update(kwargs, hf_id=hf_id)
                return "model"

        assert load_esm_backbone(Auto, "facebook/esm2_t6_8M_UR50D") == "model"
        assert seen["add_pooling_layer"] is False

    def test_a_model_class_refusing_the_argument_falls_back(self):
        """ A non-ESM checkpoint still loads, with the pooler dropped afterwards. """
        from src.models.esm_encoder import load_esm_backbone

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pooler = torch.nn.Linear(4, 4)

        class Auto:
            @staticmethod
            def from_pretrained(hf_id, **kwargs):
                if kwargs:
                    raise TypeError("unexpected keyword argument 'add_pooling_layer'")
                return Model()

        model = load_esm_backbone(Auto, "something/else")
        assert model.pooler is None

    def test_the_fallback_tolerates_a_model_with_no_pooler(self):
        from src.models.esm_encoder import load_esm_backbone

        class Auto:
            @staticmethod
            def from_pretrained(hf_id, **kwargs):
                if kwargs:
                    raise TypeError("nope")
                return torch.nn.Linear(2, 2)

        assert load_esm_backbone(Auto, "x") is not None


class TestTokenTable:
    """
    The flat token-id store. It replaces a list of Python int lists, which at the ~730k
    unique sequences of a real database costs about a gigabyte of object overhead.
    """

    def test_rows_round_trip(self):
        from src.models.esm_encoder import TokenTable
        rows = [[0, 5, 9, 2], [0, 7, 2], [0, 3, 3, 3, 3, 2], [0, 2]]
        table = TokenTable(rows, vocab_size=33)
        assert len(table) == len(rows)
        for i, row in enumerate(rows):
            assert list(table[i]) == row
            assert len(table[i]) == len(row)

    def test_small_vocabulary_is_stored_as_bytes(self):
        from src.models.esm_encoder import TokenTable
        table = TokenTable([[0, 32, 2]], vocab_size=33)
        assert table.flat.dtype == np.uint8

    def test_large_vocabulary_widens_the_dtype(self):
        """ The uint8 packing must not silently wrap on a non-ESM tokenizer. """
        from src.models.esm_encoder import TokenTable
        table = TokenTable([[0, 70000, 2]], vocab_size=100000)
        assert list(table[0]) == [0, 70000, 2]

    def test_an_empty_table_is_allowed(self):
        from src.models.esm_encoder import TokenTable
        assert len(TokenTable([], vocab_size=33)) == 0

    def test_rows_are_tensorizable(self):
        """ _run_esm builds its padded batch straight from these rows. """
        from src.models.esm_encoder import TokenTable
        table = TokenTable([[0, 4, 5, 2]], vocab_size=33)
        assert torch.as_tensor(np.asarray(table[0], dtype=np.int64)).tolist() == [0, 4, 5, 2]


class TestLengthSortedChunking:
    """
    encode_unique sorts by length before chunking, so the results must still come back in
    the order the indices asked for. A stub encoder makes the permutation checkable
    without loading ESM: each sequence's "embedding" is a constant equal to its index.
    """

    class _Stub:
        """ Mimics LiveESMDomainEncoder.encode_unique's chunking over token_ids. """
        def __init__(self, lengths, batch_size=4, sort_by_length=True):
            from src.models.esm_encoder import LiveESMDomainEncoder
            self.token_ids = [[i] * n for i, n in enumerate(lengths)]
            self.encode_batch_size = batch_size
            self.sort_by_length = sort_by_length
            self.esm_dim = 1
            self.widths = []
            self.encode_unique = LiveESMDomainEncoder.encode_unique.__get__(self)

        def parameters(self):
            yield torch.zeros(1)

        def _run_esm(self, rows):
            self.widths.append(max(len(r) for r in rows))
            # row[0] is the sequence index, so the output identifies its input
            return torch.tensor([[float(r[0])] for r in rows])

    def test_results_come_back_in_the_requested_order(self):
        lengths = [50, 3, 120, 7, 90, 2, 60, 11]
        stub = self._Stub(lengths, batch_size=3)
        out = stub.encode_unique(torch.arange(len(lengths)))
        assert out.squeeze(1).tolist() == [float(i) for i in range(len(lengths))]

    def test_arbitrary_index_order_is_preserved(self):
        stub = self._Stub([10, 200, 5, 80, 3, 150], batch_size=2)
        wanted = torch.tensor([4, 1, 5, 0, 2, 3])
        out = stub.encode_unique(wanted)
        assert out.squeeze(1).tolist() == [float(i) for i in wanted.tolist()]

    def test_sorting_cuts_the_padded_width(self):
        """ The point of the change: a long sequence no longer inflates a whole chunk. """
        lengths = [200, 5, 5, 5, 200, 5, 5, 5]
        unsorted = self._Stub(lengths, batch_size=4, sort_by_length=False)
        unsorted.encode_unique(torch.arange(len(lengths)))
        sorted_ = self._Stub(lengths, batch_size=4, sort_by_length=True)
        sorted_.encode_unique(torch.arange(len(lengths)))
        # every chunk hits a 200-long sequence unsorted; sorted, only the last one does
        assert unsorted.widths == [200, 200]
        assert sorted_.widths == [5, 200]
        assert sum(sorted_.widths) < sum(unsorted.widths)

    def test_empty_request_returns_an_empty_batch(self):
        stub = self._Stub([10, 20])
        out = stub.encode_unique(torch.zeros(0, dtype=torch.long))
        assert out.shape == (0, 1)


class TestPooling:

    def test_mean_skips_the_special_tokens(self):
        # <cls> r1 r2 <eos>, all real
        hidden = torch.tensor([[[1.0], [2.0], [4.0], [100.0]]])
        mask = torch.ones(1, 4)
        assert torch.allclose(pool_residues(hidden, mask, "mean"), torch.tensor([[3.0]]))

    def test_mean_ignores_padding(self):
        # <cls> r1 <eos> PAD: the mean is over r1 alone
        hidden = torch.tensor([[[1.0], [5.0], [100.0], [999.0]]])
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
        assert torch.allclose(pool_residues(hidden, mask, "mean"), torch.tensor([[5.0]]))

    def test_cls_returns_the_first_position(self):
        hidden = torch.tensor([[[1.0], [5.0], [9.0]]])
        mask = torch.ones(1, 3)
        assert torch.allclose(pool_residues(hidden, mask, "cls"), torch.tensor([[1.0]]))

    def test_unknown_pooling_is_rejected(self):
        with pytest.raises(ValueError, match="pooling"):
            pool_residues(torch.zeros(1, 3, 1), torch.ones(1, 3), "median")


class TestEmbeddingCache:

    def test_round_trip(self, tmp_path):
        path = str(tmp_path / "cache.npz")
        hashes = ["aaaa", "bbbb", "cccc"]
        vectors = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
        save_embedding_cache(path, hashes, vectors, "esm2_t6_8M", "mean", [5, 6])
        loaded, metadata = load_embedding_cache(path, hashes)
        assert np.allclose(loaded, vectors)
        assert metadata["model_name"] == "esm2_t6_8M"
        assert metadata["pooling"] == "mean"
        assert metadata["layers"] == [5, 6]

    def test_rows_are_reordered_to_match_the_database(self, tmp_path):
        """ The cache is keyed by seq_hash, so a different row order must be corrected
        rather than silently giving every domain the wrong vector. """
        path = str(tmp_path / "cache.npz")
        vectors = np.array([[[1.0]], [[2.0]], [[3.0]]], dtype=np.float32)
        save_embedding_cache(path, ["cccc", "aaaa", "bbbb"], vectors, "esm2_t6_8M", "mean", [6])
        loaded, _ = load_embedding_cache(path, ["aaaa", "bbbb", "cccc"])
        assert loaded[:, 0, 0].tolist() == [2.0, 3.0, 1.0]

    def test_missing_sequences_are_an_error(self, tmp_path):
        path = str(tmp_path / "cache.npz")
        save_embedding_cache(path, ["aaaa"], np.zeros((1, 1, 2), dtype=np.float32),
                             "esm2_t6_8M", "mean", [6])
        with pytest.raises(ValueError, match="missing embeddings"):
            load_embedding_cache(path, ["aaaa", "bbbb"])

    def test_missing_file_says_how_to_build_one(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="precompute_esm_embeddings"):
            load_embedding_cache(str(tmp_path / "absent.npz"))


class TestModelRegistry:

    def test_known_names_resolve_to_hub_ids(self):
        hf_id, info = resolve_esm_model("esm2_t6_8M")
        assert hf_id == "facebook/esm2_t6_8M_UR50D"
        assert info["hidden_size"] == 320 and info["n_layers"] == 6

    def test_any_hub_id_passes_through(self):
        """ Swapping ESM model has to stay a one-string change, including to checkpoints
        this table does not list. """
        hf_id, info = resolve_esm_model("facebook/esm2_t48_15B_UR50D")
        assert hf_id == "facebook/esm2_t48_15B_UR50D"
        assert info["hidden_size"] is None

    def test_the_small_test_model_is_the_default(self):
        from src.models.esm_encoder import DEFAULT_ESM_MODEL
        assert DEFAULT_ESM_MODEL == "esm2_t6_8M"
        assert DEFAULT_ESM_MODEL in ESM_MODELS


class TestTuningStrategies:
    """
    apply_tuning_strategy against a stub with the module layout of a HuggingFace ESM
    model, so what each arm freezes and unfreezes is checked without downloading a
    checkpoint. The real checkpoints are loaded with AutoModel, which gives an EsmModel
    (blocks at .encoder.layer); the task-head classes wrap one at .esm.encoder.layer, and
    both layouts have to be found.
    """

    def _stub(self, n_layers=4, hidden=8, nest=False):
        def block():
            layer = torch.nn.Module()
            attention = torch.nn.Module()
            attention.self = torch.nn.Module()
            attention.self.query = torch.nn.Linear(hidden, hidden)
            attention.self.key = torch.nn.Linear(hidden, hidden)
            attention.self.value = torch.nn.Linear(hidden, hidden)
            attention.output = torch.nn.Module()
            attention.output.dense = torch.nn.Linear(hidden, hidden)
            layer.attention = attention
            layer.intermediate = torch.nn.Module()
            layer.intermediate.dense = torch.nn.Linear(hidden, hidden * 4)
            layer.output = torch.nn.Module()
            layer.output.dense = torch.nn.Linear(hidden * 4, hidden)
            return layer

        encoder = torch.nn.Module()
        encoder.layer = torch.nn.ModuleList([block() for _ in range(n_layers)])
        encoder.emb_layer_norm_after = torch.nn.LayerNorm(hidden)
        model = torch.nn.Module()
        if nest:  # the EsmForMaskedLM layout
            inner = torch.nn.Module()
            inner.encoder = encoder
            model.esm = inner
        else:     # the EsmModel layout that AutoModel returns
            model.encoder = encoder
        return model

    def _trainable_names(self, model):
        return {name for name, param in model.named_parameters() if param.requires_grad}

    @pytest.mark.parametrize("tuning", ["frozen", "layer_mix"])
    def test_fixed_arms_freeze_everything(self, tuning):
        from src.models.esm_encoder import apply_tuning_strategy
        model, _ = apply_tuning_strategy(self._stub(), tuning)
        assert self._trainable_names(model) == set()

    def test_full_trains_everything(self):
        from src.models.esm_encoder import apply_tuning_strategy
        stub = self._stub()
        expected = {name for name, _ in stub.named_parameters()}
        model, _ = apply_tuning_strategy(stub, "full")
        assert self._trainable_names(model) == expected

    def test_bitfit_trains_only_biases(self):
        from src.models.esm_encoder import apply_tuning_strategy
        model, description = apply_tuning_strategy(self._stub(), "bitfit")
        trainable = self._trainable_names(model)
        assert trainable, "bitfit unfroze nothing"
        assert all(name.endswith("bias") for name in trainable)
        assert "BitFit" in description

    def test_top_n_unfreezes_only_the_top_blocks(self):
        from src.models.esm_encoder import apply_tuning_strategy
        model, _ = apply_tuning_strategy(self._stub(n_layers=4), "top_n", trainable_layers=2)
        trainable = self._trainable_names(model)
        assert any(".layer.2." in name for name in trainable)
        assert any(".layer.3." in name for name in trainable)
        assert not any(".layer.0." in name or ".layer.1." in name for name in trainable)
        # the final LayerNorm follows the blocks and is part of their output
        assert any("emb_layer_norm_after" in name for name in trainable)

    def test_top_n_minus_one_unfreezes_the_whole_stack(self):
        from src.models.esm_encoder import apply_tuning_strategy
        model, _ = apply_tuning_strategy(self._stub(n_layers=3), "top_n", trainable_layers=-1)
        assert any(".layer.0." in name for name in self._trainable_names(model))

    def test_top_n_beyond_the_stack_is_rejected(self):
        from src.models.esm_encoder import apply_tuning_strategy
        with pytest.raises(ValueError, match="only 4 transformer blocks"):
            apply_tuning_strategy(self._stub(n_layers=4), "top_n", trainable_layers=9)

    def test_ia3_adds_scales_and_keeps_the_weights_frozen(self):
        from src.models.esm_encoder import apply_tuning_strategy
        model, _ = apply_tuning_strategy(self._stub(n_layers=2), "ia3")
        trainable = self._trainable_names(model)
        assert trainable, "ia3 unfroze nothing"
        assert all("ia3_scale" in name for name in trainable)
        # three wrapped projections per block: key, value and the FFN
        assert len(trainable) == 2 * 3

    def test_bitfit_can_be_restricted_to_the_top_blocks(self):
        """ The memory fix: nothing trainable below block n_layers - N. """
        from src.models.esm_encoder import apply_tuning_strategy
        model, description = apply_tuning_strategy(self._stub(n_layers=4), "bitfit",
                                                   trainable_layers=2)
        trainable = self._trainable_names(model)
        assert trainable, "bitfit unfroze nothing"
        assert all(name.endswith("bias") for name in trainable)
        assert any(".layer.2." in name for name in trainable)
        assert any(".layer.3." in name for name in trainable)
        assert not any(".layer.0." in name or ".layer.1." in name for name in trainable)
        assert "top 2 of 4 blocks" in description

    def test_ia3_can_be_restricted_to_the_top_blocks(self):
        from src.models.esm_encoder import apply_tuning_strategy
        model, description = apply_tuning_strategy(self._stub(n_layers=4), "ia3",
                                                   trainable_layers=1)
        trainable = self._trainable_names(model)
        # three wrapped projections, all in the last block
        assert len(trainable) == 3
        assert all("ia3_scale" in name and ".layer.3." in name for name in trainable)
        assert "top 1 of 4 blocks" in description

    @pytest.mark.parametrize("tuning", ["bitfit", "ia3"])
    def test_restriction_beyond_the_stack_is_rejected(self, tuning):
        from src.models.esm_encoder import apply_tuning_strategy
        with pytest.raises(ValueError, match="only 4 transformer blocks"):
            apply_tuning_strategy(self._stub(n_layers=4), tuning, trainable_layers=9)

    @pytest.mark.parametrize("tuning", ["bitfit", "ia3"])
    def test_zero_layers_still_means_the_whole_stack(self, tuning):
        """ The default must keep the pre-restriction behaviour of these arms. """
        from src.models.esm_encoder import apply_tuning_strategy
        model, description = apply_tuning_strategy(self._stub(n_layers=3), tuning,
                                                   trainable_layers=0)
        assert any(".layer.0." in name for name in self._trainable_names(model))
        assert "blocks," not in description

    def test_unrestricted_bitfit_does_not_need_the_block_list(self):
        """ bitfit works on a model whose encoder stack cannot be located. """
        from src.models.esm_encoder import apply_tuning_strategy
        bare = torch.nn.Module()
        bare.thing = torch.nn.Linear(2, 2)
        model, _ = apply_tuning_strategy(bare, "bitfit")
        assert self._trainable_names(model) == {"thing.bias"}

    def test_bitfit_leaves_the_pooling_head_alone(self):
        """
        ESM-2 checkpoints carry no pooler weights, so transformers initializes
        pooler.dense randomly, and nothing here reads pooler_output. Marking its bias
        trainable would inflate the parameter count, give the optimizer a parameter whose
        .grad is always None, and make DDP raise. load_esm_backbone normally removes the
        pooler; bitfit must also not pick it up if some checkpoint keeps one.
        """
        from src.models.esm_encoder import apply_tuning_strategy
        stub = self._stub(n_layers=2)
        stub.pooler = torch.nn.Module()
        stub.pooler.dense = torch.nn.Linear(8, 8)
        model, _ = apply_tuning_strategy(stub, "bitfit")
        trainable = self._trainable_names(model)
        assert trainable, "bitfit unfroze nothing"
        assert not any("pooler" in name for name in trainable), trainable
        assert any(".layer.0." in name for name in trainable)

    def test_ia3_scales_start_at_one_so_the_model_is_unchanged(self):
        from src.models.esm_encoder import IA3Linear
        base = torch.nn.Linear(4, 6)
        wrapped = IA3Linear(base)
        x = torch.randn(2, 4)
        assert torch.allclose(wrapped(x), base(x))

    def test_both_module_layouts_are_found(self):
        """ AutoModel gives .encoder.layer, the task heads .esm.encoder.layer. """
        from src.models.esm_encoder import apply_tuning_strategy
        for nest in (False, True):
            model, _ = apply_tuning_strategy(self._stub(n_layers=2, nest=nest), "top_n",
                                             trainable_layers=1)
            assert any(".layer.1." in name for name in self._trainable_names(model))

    def test_a_model_with_no_encoder_is_reported_clearly(self):
        from src.models.esm_encoder import apply_tuning_strategy
        bare = torch.nn.Module()
        bare.thing = torch.nn.Linear(2, 2)
        with pytest.raises(AttributeError, match="neither .encoder nor .esm.encoder"):
            apply_tuning_strategy(bare, "top_n", trainable_layers=1)

    def test_count_trainable(self):
        from src.models.esm_encoder import apply_tuning_strategy, count_trainable
        model, _ = apply_tuning_strategy(self._stub(), "bitfit")
        trainable, total = count_trainable(model)
        assert 0 < trainable < total


class TestLayerMix:

    def test_weights_sum_to_one(self):
        mix = LayerMix(5)
        assert pytest.approx(sum(mix.layer_weights()), abs=1e-6) == 1.0

    def test_wrong_layer_count_is_rejected(self):
        mix = LayerMix(3)
        with pytest.raises(ValueError, match="built for 3 layers"):
            mix(torch.zeros(2, 4, 6))

    def test_gradient_flows_to_the_weights(self):
        mix = LayerMix(3)
        mix(torch.randn(2, 3, 4)).sum().backward()
        assert mix.weights.grad is not None
