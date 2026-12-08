import torch
import random
from torch.utils.data import Dataset
from src.data.datasets import BGCDataset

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
    token from the whole vocabulary (10%) or left unchanged (10%). Labels are the
    original token index at selected positions and 0 (PAD, ignored by the loss)
    elsewhere. Random numbers come from torch instead of Python's random module,
    so the masks are not identical to MLMDataset's but have the same distribution.
    """
    def __init__(self, data, token_list, seq_len=20):
        self.seq_len = seq_len
        self.token_list = token_list
        self.lines = data
        self.corpus_lines = len(data)
        self.pad_id = token_list.index("PAD")
        self.cls_id = token_list.index("CLS")
        self.sep_id = token_list.index("SEP")
        self.mask_id = token_list.index("MASK")
        self.vocab_size = len(token_list)

    def __len__(self):
        return self.corpus_lines

    def maskSequence(self, sequence):
        sequence = torch.as_tensor(sequence, dtype=torch.long)
        special = (sequence == self.pad_id) | (sequence == self.cls_id) | (sequence == self.sep_id)
        prob = torch.rand(sequence.shape)
        selected = (prob < 0.15) & ~special
        prob = prob / 0.15
        to_mask = selected & (prob < 0.8)
        to_random = selected & (prob >= 0.8) & (prob < 0.9)

        output = sequence.clone()
        output[to_mask] = self.mask_id
        output[to_random] = torch.randint(self.vocab_size, (int(to_random.sum()),))
        output_label = torch.where(selected, sequence, torch.zeros_like(sequence))
        return {"bert_input": output, "bert_label": output_label}

    def get_sent(self, index):
        return self.lines[index]

    def __getitem__(self, item):
        return self.maskSequence(self.get_sent(item))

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
    """
    def __init__(self, data, token_list, classifications, seq_len=20):
        self.seq_len = seq_len
        self.token_list = token_list
        self.lines = data
        self.classifications = classifications
        self.corpus_lines = len(data)
        self.special_ids = torch.tensor([token_list.index(t) for t in ("PAD", "CLS", "SEP")])

    def __len__(self):
        return self.corpus_lines

    def get_sent(self, index):
        return self.lines[index]

    def get_classification(self, index):
        return self.classifications[index]

    def __getitem__(self, item):
        bert_input = torch.as_tensor(self.get_sent(item), dtype=torch.long)
        bert_label = torch.where(torch.isin(bert_input, self.special_ids), torch.zeros_like(bert_input), bert_input)
        classification_label = torch.as_tensor(self.get_classification(item), dtype=torch.long)
        return {"bert_input": bert_input, "bert_label": bert_label, "classification_label": classification_label}


class BGCRegressionTokenIdDataset(BGCClassificationTokenIdDataset):
    """
    Token-index version of BGCRegressionDatasets for the database pipeline.

    data: int32 numpy array (n_bgcs, seq_len) from src.data.loading.load_labeled_token_id_matrix.
    values: (n_bgcs, n_tasks) float targets. Returns the same keys as BGCRegressionDatasets:
        bert_input        token indices (no masking)
        bert_label        token indices with CLS/SEP/PAD set to 0 (unused by the regression model)
        regression_value  float32 targets
    Tensors stay on the CPU (see BGCClassificationTokenIdDataset).
    """
    def __init__(self, data, token_list, values, seq_len=20):
        super().__init__(data, token_list, values, seq_len=seq_len)

    def get_values(self, index):
        return self.classifications[index]

    def __getitem__(self, item):
        bert_input = torch.as_tensor(self.get_sent(item), dtype=torch.long)
        bert_label = torch.where(torch.isin(bert_input, self.special_ids), torch.zeros_like(bert_input), bert_input)
        regression_value = torch.as_tensor(self.get_values(item), dtype=torch.float32)
        return {"bert_input": bert_input, "bert_label": bert_label, "regression_value": regression_value}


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
