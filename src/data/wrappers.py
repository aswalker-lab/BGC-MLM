import numpy as np
import torch
import random
from torch.utils.data import Dataset, Subset, random_split
from torch.utils.data.dataloader import default_collate
from src.data.datasets import BGCDataset


# Per-position keys of the dataset items; trimmed by batch_padding_collate
SEQUENCE_KEYS = ("bert_input", "bert_label", "domain_index")

# domain_index value for a position with no domain sequence (see src.data.loading)
NO_SEQUENCE = -1

# Default probability of reversing a training BGC (reverse_prob of the TokenId datasets)
DEFAULT_REVERSE_PROB = 0.5


def reverse_content_span(sequence, pad_id=0):
    """
    Reverses the token order of one BGC, keeping CLS first, SEP last and PAD trailing.

    Data augmentation for the fact that a BGC read in either direction makes the same
    product: bgc_reprocessing.py tokenizes domains in genomic-coordinate order (strand is
    ignored), so the reverse order is an equally valid reading of the same cluster.

    Only the content span sequence[1 : length - 1] is reversed, where length is the number
    of non-PAD positions (CLS + domains/structural tokens + SEP). CLS stays at position 0,
    SEP at the end of the content and PAD stays trailing. Reversing the whole padded row
    instead would put PAD at the front, which batch_padding_collate (which trims to the
    last non-PAD position) cannot shorten, so every batch would run at max_bgc_length.

    The structural tokens <gene>, <short-gap> and <long-gap> need no rewriting. Each sits
    BETWEEN two neighbouring domains and states a symmetric relation about that pair:
    <gene> that they are on different genes, <short-gap>/<long-gap> the intergenic
    distance between them. A separator between positions i and i+1 is still between those
    two domains after the flip, so reversing the interleaved list in place is correct, and
    a structural token (which by construction never starts or ends a sequence) cannot be
    moved next to CLS or SEP.

    Args:
        sequence (torch.Tensor): 1D token indices, CLS + content + SEP + PAD..., with no
            PAD inside the content (reverse BEFORE masking, which can insert PAD).
        pad_id (int): index of PAD (0; asserted by src.data.loading).

    Returns:
        torch.Tensor: a new tensor with the content span reversed (the input is not
        modified). Returned unchanged when there is nothing to reverse (fewer than two
        content tokens between CLS and SEP).
    """
    length = int((sequence != pad_id).sum())  # CLS + content + SEP
    if length < 4:  # CLS, SEP and at most one content token: reversal is a no-op
        return sequence
    reversed_sequence = sequence.clone()
    reversed_sequence[1:length - 1] = sequence[1:length - 1].flip(0)
    return reversed_sequence


def maybe_reverse_content_span(sequence, reverse_prob, pad_id=0):
    """
    reverse_content_span with probability reverse_prob, otherwise sequence unchanged.

    The coin is drawn with torch.rand, so pl.seed_everything(seed, workers=True) makes the
    augmentation reproducible and gives each DataLoader worker its own stream. The draw
    happens per __getitem__, so a BGC is seen in both orientations across epochs.
    """
    if reverse_prob <= 0:
        return sequence
    if reverse_prob < 1 and float(torch.rand(())) >= reverse_prob:
        return sequence
    return reverse_content_span(sequence, pad_id)


def reverse_content_span_pair(sequence, domain_index, pad_id=0):
    """
    reverse_content_span applied to a BGC's tokens and to its domain_index together.

    The two arrays are positionally aligned -- domain_index[j] is the domain sequence of
    the token at position j -- so reversing one without the other would attach every
    domain's ESM encoding to a different token. The span to reverse is taken from the
    TOKENS, because domain_index cannot be used to find the end of the content: its
    "no sequence" value (-1) appears both inside the content (special and structural
    tokens) and in the padding.

    Returns (sequence, domain_index), both new tensors, or the inputs unchanged when
    there is nothing to reverse.
    """
    length = int((sequence != pad_id).sum())  # CLS + content + SEP
    if length < 4:
        return sequence, domain_index
    reversed_sequence = sequence.clone()
    reversed_sequence[1:length - 1] = sequence[1:length - 1].flip(0)
    reversed_domains = domain_index.clone()
    reversed_domains[1:length - 1] = domain_index[1:length - 1].flip(0)
    return reversed_sequence, reversed_domains


def maybe_reverse_content_span_pair(sequence, domain_index, reverse_prob, pad_id=0):
    """
    reverse_content_span_pair with probability reverse_prob, on one coin draw shared by
    both arrays. domain_index None falls back to maybe_reverse_content_span.
    """
    if domain_index is None:
        return maybe_reverse_content_span(sequence, reverse_prob, pad_id), None
    if reverse_prob <= 0:
        return sequence, domain_index
    if reverse_prob < 1 and float(torch.rand(())) >= reverse_prob:
        return sequence, domain_index
    return reverse_content_span_pair(sequence, domain_index, pad_id)


def check_reverse_prob(reverse_prob):
    """ Validates a reverse_prob argument and returns it as a float. """
    reverse_prob = float(reverse_prob)
    if not 0 <= reverse_prob <= 1:
        raise ValueError(f"reverse_prob must be between 0 and 1, got {reverse_prob}")
    return reverse_prob


def augmented_random_split(train_dataset, eval_dataset, n_train):
    """
    Splits into train/val the way the scripts did, but with the validation split (and a
    second view of the training split) taken from an unaugmented copy of the dataset.

    train_dataset and eval_dataset must hold the same rows in the same order and differ
    only in reverse_prob (> 0 and 0). random_split runs on train_dataset exactly as
    before, so with the same --seed the indices of both splits are unchanged; the
    validation Subset is then re-pointed at eval_dataset, so validation loss, metrics and
    predictions are always computed on the stored (unreversed) orientation.

    Returns:
        (train_set, val_set, eval_train_set): train_set is augmented, val_set and
        eval_train_set are not. All three are Subsets with an .indices attribute;
        eval_train_set holds the same indices as train_set, for metrics after training.
    """
    if len(train_dataset) != len(eval_dataset):
        raise ValueError(f"train and eval datasets differ in length: {len(train_dataset)} "
                         f"and {len(eval_dataset)}")
    n_total = len(train_dataset)
    train_set, val_set = random_split(train_dataset, [n_train, n_total - n_train])
    train_indices, val_indices = list(train_set.indices), list(val_set.indices)
    return train_set, Subset(eval_dataset, val_indices), Subset(eval_dataset, train_indices)


def batch_padding_collate(batch):
    """
    collate_fn for DataLoader: batch padding.

    Datasets store every BGC padded to max_bgc_length. This stacks the items as the
    default collate does, then cuts bert_input and bert_label to the length of the
    longest BGC in the batch (its last non-PAD position, i.e. its SEP), so a batch of
    short BGCs is not processed at max_bgc_length. Only PAD positions are removed.
    The last non-PAD position is used rather than the number of non-PAD tokens because
    the MLM random replacement can put a PAD (index 0) inside a sequence.
    """
    batch = default_collate(batch)
    tokens = batch["bert_input"]
    positions = torch.arange(1, tokens.size(1) + 1, device=tokens.device)
    length = int(((tokens != 0) * positions).max())
    for key in SEQUENCE_KEYS:
        if key in batch:
            batch[key] = batch[key][:, :max(length, 1)]
    return batch

class MLMDataset(Dataset):
    def __init__(self, data, token_list, seq_len=20):
        self.seq_len = seq_len
        self.token_list = token_list
        self.corpus_lines = len(data)
        self.lines = data
    
    def __len__(self):
        return self.corpus_lines
    
    def maskSequence(self, sequence, token_list):
        output_label = []
        output = []
        for i, token in enumerate(sequence):
            if token == "SEP" or token == "CLS" or token == "PAD":
                output.append(token_list.index(token))
                output_label.append(token_list.index("PAD"))
                continue
            
            prob = random.random()
            if prob < 0.15:
                prob /= 0.15
                if prob < 0.8:
                    output.append(token_list.index("MASK"))
                elif prob < 0.9:
                    output.append(random.randrange(len(token_list)))
                else:
                    output.append(token_list.index(token))
                output_label.append(token_list.index(token))
            else:
                output.append(token_list.index(token))
                output_label.append(0)
        output = {"bert_input": output, "bert_label": output_label}
        return {key: torch.tensor(value) for key, value in output.items()}
    
    def get_sent(self, index):
        return self.lines[index]
    
    def __getitem__(self, item):
        bgc = self.get_sent(item)
        bgc_object = self.maskSequence(bgc, self.token_list)
        return bgc_object

class MLMTokenIdDataset(Dataset):
    """
    Memory-efficient version of MLMDataset used for pretraining.

    data is a 2D integer numpy array (n_bgcs, seq_len) of token indices that
    already include CLS/SEP/PAD, instead of lists of token strings. A single
    numpy array is shared between DataLoader worker processes without being
    copied; lists of Python strings are gradually copied into every worker.

    Masking matches MLMDataset.maskSequence: CLS/SEP/PAD are never selected;
    other tokens are selected with p=0.15 and replaced with MASK (80%), a random
    token (10%) or left unchanged (10%). Labels are the original token index at
    selected positions and 0 (PAD, ignored by the loss) elsewhere. Random numbers
    come from torch instead of Python's random module.

    Difference from MLMDataset (and the original): the random token is drawn
    uniformly from the vocabulary without the special tokens PAD, CLS, SEP and MASK
    (UNK and the structural tokens <gene>, <short-gap>, <long-gap> can be drawn).
    The original drew from the whole vocabulary, so a token could be replaced by
    PAD, which the attention mask then treated as padding.

    reverse_prob is the probability of reversing the BGC's token order (reverse_content_span)
    before masking, as data augmentation: a reversed BGC is the same cluster read in the
    other direction and makes the same product. Reversing before masking keeps bert_label
    aligned with bert_input and keeps the content span free of the PAD that the random
    replacement can introduce. Use 0 for validation and test.

    ESM domain sequences (Version 4)
    --------------------------------
    domain_index, when given, is an int array of the same shape as data holding the row
    of each position's domain sequence in the unique-sequence table, and -1 where the
    position has none (src.data.loading.load_token_id_matrix). It is returned as a third
    per-position key, "domain_index", which DomainEmbedding uses to decide whether a
    position's vector comes from its ESM encoding or from the learned token table.

    Masking then has to hide the sequence as well as the token. The MLM target is the
    PFAM identity of the masked domain, and that domain's ESM encoding determines its
    PFAM almost exactly, so a masked position that kept its sequence would let the model
    read the answer straight off the input instead of inferring it from the rest of the
    cluster: the loss would drop without anything being learned about how BGCs are put
    together. Each of the three masking branches is therefore applied to both arrays:

        80% MASK    token -> MASK and domain_index -> -1, so the position falls back to
                    the learned MASK embedding and its sequence is never read
        10% random  token AND domain_index are replaced together, by a real
                    (sequence, PFAM) pair drawn from domain_pfam_ids, so the position
                    holds a well-formed different domain rather than a PFAM token with
                    no sequence -- a combination that occurs nowhere else
        10% keep    both left as they are, as in BERT

    domain_pfam_ids (src.data.loading.load_domain_pfam_ids) is the PFAM token index of
    every unique sequence; it is required when domain_index is given, because without it
    the random branch cannot keep the token and the sequence consistent.
    """
    def __init__(self, data, token_list, seq_len=20, reverse_prob=0.0,
                 domain_index=None, domain_pfam_ids=None):
        self.seq_len = seq_len
        self.token_list = token_list
        self.reverse_prob = check_reverse_prob(reverse_prob)
        self.lines = data
        self.corpus_lines = len(data)
        self.pad_id = token_list.index("PAD")
        self.cls_id = token_list.index("CLS")
        self.sep_id = token_list.index("SEP")
        self.mask_id = token_list.index("MASK")
        self.vocab_size = len(token_list)
        # Token indices the random replacement can draw from: all but PAD/CLS/SEP/MASK
        excluded = {self.pad_id, self.cls_id, self.sep_id, self.mask_id}
        self.random_token_ids = torch.tensor(
            [i for i in range(self.vocab_size) if i not in excluded], dtype=torch.long)
        if len(self.random_token_ids) == 0:
            raise ValueError("token_list has no tokens besides PAD/CLS/SEP/MASK to use for random replacement")

        self.domain_index = domain_index
        if domain_index is not None:
            if len(domain_index) != len(data):
                raise ValueError(f"domain_index has {len(domain_index)} rows but the token matrix has "
                                 f"{len(data)}")
            if domain_pfam_ids is None:
                raise ValueError(
                    "domain_index was given without domain_pfam_ids. The random-replacement branch of "
                    "masking has to swap in a real (sequence, PFAM) pair, so it needs the PFAM token of "
                    "every unique sequence (src.data.loading.load_domain_pfam_ids).")
            self.domain_pfam_ids = torch.as_tensor(np.asarray(domain_pfam_ids), dtype=torch.long)
            if len(self.domain_pfam_ids) == 0:
                raise ValueError("domain_pfam_ids is empty: there are no domain sequences to draw from")
        else:
            self.domain_pfam_ids = None

    def __len__(self):
        return self.corpus_lines

    def maskSequence(self, sequence, domain_index=None):
        sequence = torch.as_tensor(sequence, dtype=torch.long)
        if domain_index is not None:
            domain_index = torch.as_tensor(domain_index, dtype=torch.long)
        # Augmentation first: on the stored row, which has no PAD inside the content span.
        # The tokens and their domain sequences are reversed together, on one coin draw.
        sequence, domain_index = maybe_reverse_content_span_pair(
            sequence, domain_index, self.reverse_prob, self.pad_id)

        special = (sequence == self.pad_id) | (sequence == self.cls_id) | (sequence == self.sep_id)
        prob = torch.rand(sequence.shape)
        selected = (prob < 0.15) & ~special
        prob = prob / 0.15
        to_mask = selected & (prob < 0.8)
        to_random = selected & (prob >= 0.8) & (prob < 0.9)

        output = sequence.clone()
        output[to_mask] = self.mask_id

        if domain_index is None:
            output[to_random] = self.random_token_ids[
                torch.randint(len(self.random_token_ids), (int(to_random.sum()),))]
            output_label = torch.where(selected, sequence, torch.zeros_like(sequence))
            return {"bert_input": output, "bert_label": output_label}

        output_domains = domain_index.clone()
        # Hide the masked positions' sequences: without this the ESM encoding gives the
        # masked PFAM away and the MLM task becomes trivial
        output_domains[to_mask] = NO_SEQUENCE
        # Replace with a real domain: its sequence and its PFAM token, kept in step
        n_random = int(to_random.sum())
        if n_random:
            drawn = torch.randint(len(self.domain_pfam_ids), (n_random,))
            output_domains[to_random] = drawn
            output[to_random] = self.domain_pfam_ids[drawn]

        output_label = torch.where(selected, sequence, torch.zeros_like(sequence))
        return {"bert_input": output, "bert_label": output_label, "domain_index": output_domains}

    def get_sent(self, index):
        return self.lines[index]

    def get_domains(self, index):
        return None if self.domain_index is None else self.domain_index[index]

    def __getitem__(self, item):
        return self.maskSequence(self.get_sent(item), self.get_domains(item))

class specificMaskMLMDataset(Dataset):
    def __init__(self, data, token_list, mask_indices, seq_len=20):
        self.seq_len = seq_len
        self.token_list = token_list
        self.corpus_lines = len(data)
        self.lines = data
        self.mask_indices = mask_indices
    
    def __len__(self):
        return self.corpus_lines
    
    def get_sent(self, index):
        return self.lines[index]
    
    def makeItem(self, sequence, token_list):
        output_label = []
        output = []
        for i, token in enumerate(sequence):
            if token == "SEP" or token == "CLS" or token == "PAD":
                output.append(token_list.index(token))
                output_label.append(token_list.index("PAD"))
                continue
            if i in self.mask_indices:
                output.append(token_list.index("MASK"))
                output_label.append(token_list.index(token))
            else:
                output.append(token_list.index(token))
                output_label.append(0)
        output = {"bert_input": output, "bert_label": output_label}
        return {key: torch.tensor(value) for key, value in output.items()}
    
    def __getitem__(self, item):
        bgc = self.get_sent(item)
        bgc_object = self.makeItem(bgc, self.token_list)
        return bgc_object

class UnmaskedBERTDataset(Dataset):
    def __init__(self, data, token_list, seq_len=20):
        self.seq_len = seq_len
        self.token_list = token_list
        self.corpus_lines = len(data)
        self.lines = data
    
    def __len__(self):
        return self.corpus_lines
    
    def get_sent(self, index):
        return self.lines[index]
    
    def makeItem(self, sequence, token_list):
        output_label = []
        output = []
        for i, token in enumerate(sequence):
            if token == "SEP" or token == "CLS" or token == "PAD":
                output.append(token_list.index(token))
                output_label.append(token_list.index("PAD"))
                continue
            output.append(token_list.index(token))
            output_label.append(token_list.index(token))
        output = {"bert_input": output, "bert_label": output_label}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return {key: torch.tensor(value).to(device) for key, value in output.items()}
    
    def __getitem__(self, item):
        bgc = self.get_sent(item)
        bgc_object = self.makeItem(bgc, self.token_list)
        return bgc_object

class BGCClassificationDatasets(Dataset):
    def __init__(self, data, token_list, classifications, seq_len=20):
        self.seq_len = seq_len
        self.token_list = token_list
        self.corpus_lines = len(data)
        self.lines = data
        self.classifications = classifications
        
    def __len__(self):
        return self.corpus_lines
    
    def get_sent(self, index):
        return self.lines[index]
    
    def get_classification(self,index):
        return self.classifications[index]
    
    def makeItem(self, sequence, token_list, classification_label):
        output_label = []
        output = []
        for i, token in enumerate(sequence):
            if token == "SEP" or token == "CLS" or token == "PAD":
                output.append(token_list.index(token))
                output_label.append(token_list.index("PAD"))
                continue
            output.append(token_list.index(token))
            output_label.append(token_list.index(token))
        output = {"bert_input": output, "bert_label": output_label, "classification_label": classification_label}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return {key: torch.tensor(value).to(device) for key, value in output.items()}
    
    def __getitem__(self, item):
        bgc = self.get_sent(item)
        classification = self.get_classification(item)
        bgc_object = self.makeItem(bgc, self.token_list, classification)
        return bgc_object

class BGCClassificationTokenIdDataset(Dataset):
    """
    Token-index version of BGCClassificationDatasets for the database pipeline.

    data: int32 numpy array (n_bgcs, seq_len) of token indices including CLS/SEP/PAD
    (src.data.loading.load_labeled_token_id_matrix). classifications: (n_bgcs, n_tasks)
    0/1 labels. Returns the same keys as BGCClassificationDatasets:
        bert_input            token indices (no masking)
        bert_label            token indices with CLS/SEP/PAD set to 0 (unused by the classifier)
        classification_label  0/1 labels
    Unlike BGCClassificationDatasets, tensors stay on the CPU (moving them to CUDA
    inside __getitem__ breaks DataLoader worker processes); Lightning moves batches.

    reverse_prob is the probability of reversing the BGC's token order
    (reverse_content_span) as data augmentation; the labels are per BGC, so a reversed
    BGC keeps them. Use 0 for validation, test and any evaluation pass. Inherited by
    BGCRegressionTokenIdDataset and BGCMultiTaskTokenIdDataset.

    domain_index (Version 4), when given, is the matching array of domain-sequence rows
    (src.data.loading.load_labeled_token_id_matrix) and is returned as the key
    "domain_index", reversed together with the tokens. Nothing is masked here, so unlike
    MLMTokenIdDataset these datasets need no domain_pfam_ids: every domain keeps its own
    sequence. The subclasses inherit it through bert_input_for / item_for.
    """
    def __init__(self, data, token_list, classifications, seq_len=20, reverse_prob=0.0,
                 domain_index=None):
        self.seq_len = seq_len
        self.token_list = token_list
        self.reverse_prob = check_reverse_prob(reverse_prob)
        self.lines = data
        self.classifications = classifications
        self.corpus_lines = len(data)
        self.pad_id = token_list.index("PAD")
        self.special_ids = torch.tensor([token_list.index(t) for t in ("PAD", "CLS", "SEP")])
        if domain_index is not None and len(domain_index) != len(data):
            raise ValueError(f"domain_index has {len(domain_index)} rows but the token matrix has "
                             f"{len(data)}")
        self.domain_index = domain_index

    def __len__(self):
        return self.corpus_lines

    def get_sent(self, index):
        return self.lines[index]

    def get_classification(self, index):
        return self.classifications[index]

    def get_domains(self, index):
        return None if self.domain_index is None else self.domain_index[index]

    def bert_input_for(self, item):
        """
        The BGC's token indices, reversed with probability reverse_prob. Kept for callers
        that only need the tokens; item_for also returns the domain indices.
        """
        return self.item_for(item)[0]

    def item_for(self, item):
        """
        (bert_input, domain_index) for one BGC, reversed together with probability
        reverse_prob. domain_index is None when the dataset was built without one.
        """
        bert_input = torch.as_tensor(self.get_sent(item), dtype=torch.long)
        domains = self.get_domains(item)
        if domains is not None:
            domains = torch.as_tensor(domains, dtype=torch.long)
        return maybe_reverse_content_span_pair(bert_input, domains, self.reverse_prob, self.pad_id)

    def base_item(self, item):
        """ The per-position keys every one of these datasets returns. """
        bert_input, domains = self.item_for(item)
        bert_label = torch.where(torch.isin(bert_input, self.special_ids),
                                 torch.zeros_like(bert_input), bert_input)
        batch = {"bert_input": bert_input, "bert_label": bert_label}
        if domains is not None:
            batch["domain_index"] = domains
        return batch

    def __getitem__(self, item):
        batch = self.base_item(item)
        batch["classification_label"] = torch.as_tensor(self.get_classification(item), dtype=torch.long)
        return batch


class BGCRegressionTokenIdDataset(BGCClassificationTokenIdDataset):
    """
    Token-index version of BGCRegressionDatasets for the database pipeline.

    data: int32 numpy array (n_bgcs, seq_len) from src.data.loading.load_labeled_token_id_matrix.
    values: (n_bgcs, n_tasks) float targets. Returns the same keys as BGCRegressionDatasets:
        bert_input        token indices (no masking)
        bert_label        token indices with CLS/SEP/PAD set to 0 (unused by the regression model)
        regression_value  float32 targets
    Tensors stay on the CPU (see BGCClassificationTokenIdDataset).
    reverse_prob: see BGCClassificationTokenIdDataset.
    """
    def __init__(self, data, token_list, values, seq_len=20, reverse_prob=0.0, domain_index=None):
        super().__init__(data, token_list, values, seq_len=seq_len, reverse_prob=reverse_prob,
                         domain_index=domain_index)

    def get_values(self, index):
        return self.classifications[index]

    def __getitem__(self, item):
        batch = self.base_item(item)
        batch["regression_value"] = torch.as_tensor(self.get_values(item), dtype=torch.float32)
        return batch


class BGCRegressionDatasets(Dataset):
    def __init__(self, data, token_list, values, seq_len=20):
        self.seq_len = seq_len
        self.token_list = token_list
        self.corpus_lines = len(data)
        self.lines = data
        self.values = values
        
    def __len__(self):
        return self.corpus_lines
    
    def get_sent(self, index):
        return self.lines[index]
    
    def get_values(self,index):
        return self.values[index]
    
    def makeItem(self, sequence, token_list, regression_value):
        output_label = []
        output = []
        for i, token in enumerate(sequence):
            if token == "SEP" or token == "CLS" or token == "PAD":
                output.append(token_list.index(token))
                output_label.append(token_list.index("PAD"))
                continue
            output.append(token_list.index(token))
            output_label.append(token_list.index(token))
        output = {"bert_input": output, "bert_label": output_label, "regression_value": regression_value}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return {key: torch.tensor(value).to(device) for key, value in output.items()}
    
    def __getitem__(self, item):
        bgc = self.get_sent(item)
        values = self.get_values(item)
        bgc_object = self.makeItem(bgc, self.token_list, values)
        return bgc_object

class BGCTargetEmbeddingDataset(Dataset):
    def __init__(self, data, token_list, target_embedding, seq_len=20):
        self.seq_len = seq_len
        self.token_list = token_list
        self.corpus_lines = len(data)
        self.lines = data
        self.target_embedding = target_embedding
        
    def __len__(self):
        return self.corpus_lines
    
    def get_sent(self, index):
        return self.lines[index]
    
    def get_target_embedding(self,index):
        return self.target_embedding[index]
    
    def makeItem(self, sequence, token_list, target_embedding):
        output_label = []
        output = []
        for i, token in enumerate(sequence):
            if token == "SEP" or token == "CLS" or token == "PAD":
                output.append(token_list.index(token))
                output_label.append(token_list.index("PAD"))
                continue
            output.append(token_list.index(token))
            output_label.append(token_list.index(token))
        output = {"bert_input": output, "bert_label": output_label, "target_embedding": target_embedding}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return {key: torch.tensor(value).to(device) for key, value in output.items()}
    
    def __getitem__(self, item):
        bgc = self.get_sent(item)
        target_embedding = self.get_target_embedding(item)
        bgc_object = self.makeItem(bgc, self.token_list, target_embedding)
        return bgc_object


class BGCMultiTaskTokenIdDataset(BGCClassificationTokenIdDataset):
    """
    Token-index dataset for multitask fine-tuning (run_multitask.py).

    data: int32 numpy array (n_bgcs, seq_len) of token indices from
    src.data.loading.load_labeled_token_id_matrix.
    task_targets / task_masks: one array per task, in task order, as returned by
    src.data.loading.multitask_arrays. Missing labels are 0 in the target with 0 in the
    mask, so the loss can skip them without NaN reaching the gradient.

    Returns, for n tasks:
        bert_input        token indices (no masking)
        bert_label        token indices with CLS/SEP/PAD set to 0 (unused by the heads)
        task<k>_target    targets of task k: float32 (n_outputs,) for regression and
                          multilabel, int64 scalar class index for multiclass
        task<k>_mask      float32, 1 where task k has a label for this BGC: (n_outputs,)
                          for regression and multilabel, scalar for multiclass
    Tensors stay on the CPU (see BGCClassificationTokenIdDataset).
    reverse_prob: see BGCClassificationTokenIdDataset.
    """
    def __init__(self, data, token_list, task_targets, task_masks, seq_len=20, reverse_prob=0.0,
                 domain_index=None):
        if len(task_targets) != len(task_masks):
            raise ValueError(f"{len(task_targets)} target arrays but {len(task_masks)} mask arrays")
        super().__init__(data, token_list, None, seq_len=seq_len, reverse_prob=reverse_prob,
                         domain_index=domain_index)
        self.task_targets = task_targets
        self.task_masks = task_masks

    def get_classification(self, index):
        raise NotImplementedError("BGCMultiTaskTokenIdDataset stores one target array per task "
                                  "(task_targets); use __getitem__")

    def __getitem__(self, item):
        batch = self.base_item(item)
        for k, (targets, mask) in enumerate(zip(self.task_targets, self.task_masks)):
            dtype = torch.long if targets.ndim == 1 else torch.float32
            batch[f"task{k}_target"] = torch.as_tensor(targets[item], dtype=dtype)
            batch[f"task{k}_mask"] = torch.as_tensor(mask[item], dtype=torch.float32)
        return batch
