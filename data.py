import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Tuple
import json
import random
from tqdm import tqdm
import os
import copy
import torch.nn.functional as F
import ast

class Tokenizer:

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_id: int = self.tokenizer.bos_token_id
        self.eos_id: int = self.tokenizer.eos_token_id

    def encode(self, s: str, bos: bool, eos: bool) -> List[int]:
        assert type(s) is str
        t = self.tokenizer.encode(s)
        while t[0] == self.bos_id:
            t = t[1:]
        while t[-1] == self.eos_id:
            t = t[:-1]
        if bos and self.bos_id is not None:
            t = [self.bos_id] + t
        if eos and self.eos_id is not None:
            t = t + [self.eos_id]
        return t

    def decode(self, t: List[int]) -> str:
        return self.tokenizer.decode(t)

class BaseDataset(Dataset):

    def __init__(self, tokenizer=None, max_len=2048, test=False, category='', dedup=False, seed=None):
        super().__init__()
        self.data = None
        self.inputs = None
        if tokenizer is not None:
            self.tokenizer = Tokenizer(tokenizer)
        if seed is not None:
            random.seed(seed)
        self.test = test
        self.max_len = max_len
        self.category = category
        self.dedup = dedup

    def __len__(self):
        return len(self.data)

    def get_inputs(self):
        inputs = []
        for i in tqdm(range(len(self.data))):
            inputs.append(self.pre(i))
        self.inputs = inputs

    def get_all(self):
        temp = []
        for i in range(len(self.data)):
            temp.append(self.get_history(self.data.iloc[i]))
        return temp

    def get_inputs_list(self):
        return self.inputs

    def __getitem__(self, idx):
        return self.inputs[idx]

    def pre(self, idx):
        raise NotImplementedError(None)

    def get_history(self, row):
        return {}

    def generate_prompt(self, data_point):
        return f"### User Input: \n{data_point['input']}\n\n### Response:\n{data_point['output']}"

class CSVBaseDataset(BaseDataset):

    def __init__(self, train_file, sample=-1, seed=0, max_len=2048, category='', dedup=False, tokenizer=None, test=False):
        super().__init__(tokenizer, max_len, test, category, dedup, seed)
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)

class JSONBaseDataset(BaseDataset):

    def __init__(self, item_file=None, index_file=None, tokenizer=None, max_len=2048, test=False, category='', dedup=False, seed=None):
        super().__init__(tokenizer, max_len, test, category, dedup, seed)
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)

class SFTData(CSVBaseDataset):

    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', K=4, dedup=False):
        super().__init__(train_file, sample, seed, max_len, category, dedup, tokenizer, test)
        self.instructs = [f'Given a list of {category} the user recetenly enjoy, please write a new {category} that the user may bought', f"Considering the {category} that has recently captured the user's interest, kindly create a compilation of other {category} that the user might have played prior to this.", f"Based on the user's current gaming preference, please draft a list of potential {category} they may have experienced beforehand.", f"Reflecting on the {category} the user has taken pleasure in recently, we request that you formulate a list of {category} that may have preceded the user's current enjoyment.", f'In light of the recent gaming enjoyment expressed by the user, please assemble a list of {category} that could potentially include past titles the user has engaged with.', f'Taking into account the {category} that has lately provided enjoyment to the user, please put together an inventory of {category} the user might have explored previously.', f"Given the user's newfound enjoyment of a particular {category}, would you kindly generate a roster of other {category} that might resonate with their past gaming experiences?", f"In response to the user's recent fondness for a specific {category}, we seek your assistance in listing possible {category} the user may have delighted in earlier.", f'With respect to the {category} currently enjoyed by the user, please compile a suggestive list of {category} they may have played in the past.', f'Bearing in mind the {category} that the user has recently been enthralled by, please construct a catalog of other {category} that the user potentially partook in beforehand.', f"In relation to the user's recent entertainment with a given {category}, it would be appreciated if you could curate a list of {category} that might form part of the user's previous gaming history."]
        self.get_inputs()

    def generate_example_prompt(self, data_point):
        return f"### Example {data_point['idx']}:\n{data_point['input']} \n\n### Response:\n{data_point['output']}\n"

    def get_history(self, row):
        row['history_item_title'] = eval(row['history_item_title'])
        L = len(row['history_item_title'])
        history = ''
        history_str = '::'.join(row['history_item_title'])
        for i in range(L):
            if i == 0:
                history += '"' + row['history_item_title'][i] + '"'
            else:
                history += ',\t"' + row['history_item_title'][i] + '"'
        target_item = str(row['item_title'])
        target_item = '"' + target_item + '"\n'
        target_item_id = row['item_id']
        last_history_item_id = eval(row['history_item_id'])[-1]
        return {'input': f'The user has palyed the following {self.category}s before: {history}', 'output': target_item, 'history_str': history_str, 'dedup': target_item_id == last_history_item_id}

    def pre(self, idx):
        instruction = f'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\n{self.instructs[random.randint(0, len(self.instructs) - 1)]}\n \n'
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        prompt = self.generate_prompt(history)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history['input'] = ''
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(len(tokens))
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class D3Dataset(CSVBaseDataset):

    def __init__(self, train_file, max_len=2048, sample=-1, seed=0, category='', dedup=False):
        super().__init__(train_file, sample, seed, max_len, category, dedup, tokenizer=None, test=False)
        self.prompt2history = {}
        self.history2target = {}
        self.instructs = [f'Given a list of {category} the user recetenly enjoy, please write a new {category} that the user may bought', f"Considering the {category} that has recently captured the user's interest, kindly create a compilation of other {category} that the user might have played prior to this.", f"Based on the user's current gaming preference, please draft a list of potential {category} they may have experienced beforehand.", f"Reflecting on the {category} the user has taken pleasure in recently, we request that you formulate a list of {category} that may have preceded the user's current enjoyment.", f'In light of the recent gaming enjoyment expressed by the user, please assemble a list of {category} that could potentially include past titles the user has engaged with.', f'Taking into account the {category} that has lately provided enjoyment to the user, please put together an inventory of {category} the user might have explored previously.', f"Given the user's newfound enjoyment of a particular {category}, would you kindly generate a roster of other {category} that might resonate with their past gaming experiences?", f"In response to the user's recent fondness for a specific {category}, we seek your assistance in listing possible {category} the user may have delighted in earlier.", f'With respect to the {category} currently enjoyed by the user, please compile a suggestive list of {category} they may have played in the past.', f'Bearing in mind the {category} that the user has recently been enthralled by, please construct a catalog of other {category} that the user potentially partook in beforehand.', f"In relation to the user's recent entertainment with a given {category}, it would be appreciated if you could curate a list of {category} that might form part of the user's previous gaming history."]
        self.get_inputs()

    def get_history(self, row):
        row['history_item_title'] = eval(row['history_item_title'])
        L = len(row['history_item_title'])
        history = ''
        history_str = '::'.join(row['history_item_title'])
        for i in range(L):
            if i == 0:
                history += '"' + row['history_item_title'][i] + '"'
            else:
                history += ',\t"' + row['history_item_title'][i] + '"'
        target_item = str(row['item_title'])
        target_item = '"' + target_item + '"\n'
        target_item_id = row['item_id']
        last_history_item_id = eval(row['history_item_id'])[-1]
        return {'input': f'The user has palyed the following {self.category}s before: {history}', 'output': target_item, 'history_str': history_str, 'dedup': target_item_id == last_history_item_id}

    def pre(self, idx):
        instruction = f'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\n{self.instructs[random.randint(0, len(self.instructs) - 1)]}\n \n'
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        prompt = self.generate_prompt(history)
        self.prompt2history[instruction + prompt] = history['history_str']
        self.history2target[history['history_str']] = target_item
        return {'prompt': instruction + prompt, 'completion': target_item}

class EvalD3Dataset(CSVBaseDataset):

    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', K=4, dedup=False):
        super().__init__(train_file, sample, seed, max_len, category, dedup, tokenizer, test)
        self.instructs = [f'Given a list of {category} the user recetenly enjoy, please write a new {category} that the user may bought', f"Considering the {category} that has recently captured the user's interest, kindly create a compilation of other {category} that the user might have played prior to this.", f"Based on the user's current gaming preference, please draft a list of potential {category} they may have experienced beforehand.", f"Reflecting on the {category} the user has taken pleasure in recently, we request that you formulate a list of {category} that may have preceded the user's current enjoyment.", f'In light of the recent gaming enjoyment expressed by the user, please assemble a list of {category} that could potentially include past titles the user has engaged with.', f'Taking into account the {category} that has lately provided enjoyment to the user, please put together an inventory of {category} the user might have explored previously.', f"Given the user's newfound enjoyment of a particular {category}, would you kindly generate a roster of other {category} that might resonate with their past gaming experiences?", f"In response to the user's recent fondness for a specific {category}, we seek your assistance in listing possible {category} the user may have delighted in earlier.", f'With respect to the {category} currently enjoyed by the user, please compile a suggestive list of {category} they may have played in the past.', f'Bearing in mind the {category} that the user has recently been enthralled by, please construct a catalog of other {category} that the user potentially partook in beforehand.', f"In relation to the user's recent entertainment with a given {category}, it would be appreciated if you could curate a list of {category} that might form part of the user's previous gaming history."]
        self.get_inputs()

    def generate_example_prompt(self, data_point):
        return f"### Example {data_point['idx']}:\n{data_point['input']} \n\n### Response:\n{data_point['output']}\n"

    def get_history(self, row):
        row['history_item_title'] = eval(row['history_item_title'])
        L = len(row['history_item_title'])
        history = ''
        for i in range(L):
            if i == 0:
                history += '"' + row['history_item_title'][i] + '"'
            else:
                history += ',\t"' + row['history_item_title'][i] + '"'
        target_item = str(row['item_title'])
        target_item = '"' + target_item + '"'
        target_item_id = row['item_id']
        last_history_item_id = eval(row['history_item_id'])[-1]
        return {'input': f'The user has palyed the following {self.category}s before: {history}', 'output': target_item + '\n', 'dedup': target_item_id == last_history_item_id}

    def pre(self, idx):
        instruction = f'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\n{self.instructs[random.randint(0, len(self.instructs) - 1)]}\n\n'
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        prompt = self.generate_prompt(history)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history['input'] = ''
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(len(tokens))
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class SidDataset(CSVBaseDataset):

    def __init__(self, train_file, max_len=2048, sample=-1, seed=0, category='', dedup=False):
        super().__init__(train_file, sample, seed, max_len, category, dedup, tokenizer=None, test=False)
        self.prompt2history = {}
        self.history2target = {}
        self.get_inputs()

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid'])
        history = ''
        history_str = '::'.join(row['history_item_sid'])
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ', ' + row['history_item_sid'][i]
        target_item = str(row['item_sid'])
        target_item_sid = row['item_sid']
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {'input': f'The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?', 'output': target_item + '\n', 'history_str': history_str, 'dedup': target_item_sid == last_history_item_sid}

    def pre(self, idx):
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        prompt = self.generate_prompt(history)
        self.prompt2history[prompt] = history['history_str']
        self.history2target[history['history_str']] = target_item
        return {'prompt': prompt, 'completion': target_item}

class SidSFTDataset(CSVBaseDataset):

    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', K=4, dedup=False):
        super().__init__(train_file, sample, seed, max_len, category, dedup, tokenizer, test)
        self.get_inputs()

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid'])
        history = ''
        history_str = ', '.join(row['history_item_sid'])
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ', ' + row['history_item_sid'][i]
        target_item = str(row['item_sid'])
        target_item_sid = row['item_sid']
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {'input': f'The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?', 'output': target_item + '\n', 'history_str': history_str, 'dedup': target_item_sid == last_history_item_sid}

    def pre(self, idx):
        instruction = 'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you predict the next possible item that the user may expect?\n\n'
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        prompt = self.generate_prompt(history)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history['input'] = ''
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(len(tokens))
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class SidSFTDataset_GPR(CSVBaseDataset):

    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', K=4, dedup=False):
        super().__init__(train_file, sample, seed, max_len, category, dedup, tokenizer, test)
        try:
            with open(f'data/{category}/{category}.user.json', 'r') as f:
                self.user_features = json.load(f)
        except FileNotFoundError:
            try:
                dataset_dir = os.path.dirname(train_file)
                with open(f'data/{category}/{category}.user.json', 'r') as f:
                    self.user_features = json.load(f)
            except:
                self.user_features = {}
        try:
            with open(f'data/{category}/{category}.item.json', 'r') as f:
                self.item_features = json.load(f)
        except FileNotFoundError:
            self.item_features = {}
        self.get_inputs()

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid'])
        history = ''
        history_str = ', '.join(row['history_item_sid'])
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ', ' + row['history_item_sid'][i]
        target_item = str(row['item_sid'])
        target_item_sid = row['item_sid']
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {'input': f'The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?', 'output': target_item + '\n', 'history_str': history_str, 'dedup': target_item_sid == last_history_item_sid}

    def pre(self, idx):
        instruction = 'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you predict the next possible item that the user may expect?\n\n'
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        row = self.data.iloc[idx]
        user_id = str(row.get('user_id_original_str', ''))
        u_token = self.user_features.get(user_id, '[USER_UNKNOWN]')
        e_token = row.get('e_token', '[CTX_HOMEPAGE]')
        try:
            history_item_ids = eval(str(row['history_item_id']))
            history_sids = eval(str(row['history_item_sid']))
        except:
            history_item_ids = []
            history_sids = []
        history_str = ''
        for i, item_id in enumerate(history_item_ids):
            item_type = self.item_features.get(str(item_id), {}).get('item_type', 'O')
            token_prefix = '[O_TOKEN]' if item_type == 'O' else '[I_TOKEN]'
            if i > 0:
                history_str += ', '
            sid = history_sids[i] if i < len(history_sids) else ''
            history_str += f'{token_prefix}{sid}'
        target_item_id = str(row['item_id'])
        target_sid = str(row['item_sid'])
        target_type = self.item_features.get(target_item_id, {}).get('item_type', 'O')
        target_prefix = '[O_TOKEN]' if target_type == 'O' else '[I_TOKEN]'
        target_item_with_prefix = f'{target_prefix}{target_sid}\n'
        input_text = f'{u_token} {e_token} The user has interacted with items {history_str} in chronological order. Can you predict the next possible item that the user may expect?'
        history = {'input': input_text, 'output': target_item_with_prefix}
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        prompt = self.generate_prompt(history)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history['input'] = ''
        attention_mask = [1] * len(tokens)
        final_value = self.item_features.get(target_item_id, {}).get('final_value', 0.0)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask, 'final_value': final_value}
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(len(tokens))
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:], 'final_value': final_value}

class EvalSidDataset(CSVBaseDataset):

    def __init__(self, train_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', K=4, dedup=False):
        super().__init__(train_file, sample, seed, max_len, category, dedup, tokenizer, test)
        self.get_inputs()

    def generate_example_prompt(self, data_point):
        return f"### Example {data_point['idx']}:\n{data_point['input']} \n\n### Response:\n{data_point['output']}\n"

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid'])
        history = ''
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ', ' + row['history_item_sid'][i]
        target_item = str(row['item_sid'])
        target_item_sid = row['item_sid']
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {'input': f'Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}', 'output': target_item + '\n', 'dedup': target_item_sid == last_history_item_sid}

    def pre(self, idx):
        instruction = f'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you predict the next possible item that the user may expect?\n\n'
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history = self.get_history(self.data.iloc[idx])
        target_item = history['output']
        history['output'] = ''
        negative_prompt_ids = copy.deepcopy(tokens)
        prompt = self.generate_prompt(history)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        history['input'] = ''
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(len(tokens))
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class SidItemFeatDataset(JSONBaseDataset):

    def __init__(self, item_file, index_file, tokenizer=None, max_len=2048, sample=-1, test=False, seed=0, category=''):
        super().__init__(item_file=item_file, index_file=index_file, tokenizer=tokenizer, max_len=max_len, test=test, category=category, dedup=False, seed=seed)
        self.sid2title = {}
        self.title2sid = {}
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]['title']
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    self.sid2title[combined_sid] = title
                    self.title2sid[title] = combined_sid
        self.data = []
        for sid, title in self.sid2title.items():
            self.data.append({'task': 'sid2title', 'input': sid, 'output': title})
        for title, sid in self.title2sid.items():
            self.data.append({'task': 'title2sid', 'input': title, 'output': sid})
        if sample > 0 and sample < len(self.data):
            self.data = random.sample(self.data, sample)
        if self.tokenizer is not None:
            self.get_inputs()

    def generate_prompt(self, data_point):
        if data_point['task'] == 'title2sid':
            prompt = f"Which item has the title: {data_point['input']}?"
            response = data_point['output']
        else:
            prompt = f'''What is the title of item "{data_point['input']}"?'''
            response = data_point['output']
        return f'### User Input: \n{prompt}\n\n### Response:\n'

    def pre(self, idx):
        if self.tokenizer is None:
            return self.data[idx]
        instruction = 'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nAnswer the question about item identification.\n\n'
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        data_point = self.data[idx]
        prompt = self.generate_prompt(data_point)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        target = data_point['output'] + '\n'
        golden_tokens = self.tokenizer.encode(target, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(f'Sequence length {len(tokens)} exceeds max_len {self.max_len}')
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class RLTitle2SidDataset(JSONBaseDataset):

    def __init__(self, item_file, index_file, sample=-1, seed=0, category='', dedup=False):
        super().__init__(item_file, index_file, tokenizer=None, max_len=1024, test=False, category=category, dedup=dedup, seed=seed)
        self.prompt2history = {}
        self.history2target = {}
        self.sid2title = {}
        self.title2sid = {}
        self.sid2description = {}
        self.description2sid = {}
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]['title']
                description = self.item_feat[item_id]['description']
                if isinstance(description, str) and description.startswith("['") and description.endswith("']"):
                    try:
                        desc_list = eval(description)
                        description = desc_list[0] if desc_list else description
                    except:
                        pass
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    self.sid2title[combined_sid] = title
                    self.title2sid[title] = combined_sid
                    self.sid2description[combined_sid] = description
                    self.description2sid[description] = combined_sid
        self.data = []
        for title, sid in self.title2sid.items():
            self.data.append({'task': 'title2sid', 'input': title, 'output': sid})
        for description, sid in self.description2sid.items():
            self.data.append({'task': 'description2sid', 'input': description, 'output': sid})
        if sample > 0 and sample < len(self.data):
            self.data = random.sample(self.data, sample)
        self.get_inputs()

    def generate_prompt(self, data_point):
        if data_point['task'] == 'title2sid':
            prompt = f"Which item has the title: {data_point['input']}?"
            response = data_point['output']
        else:
            prompt = f'''An item can be described as follows: "{data_point['input']}". Which item is it describing?'''
            response = data_point['output']
        return f'### User Input: \n{prompt}\n\n### Response:\n'

    def pre(self, idx):
        data_point = self.data[idx]
        prompt = self.generate_prompt(data_point)
        target_item = data_point['output'] + '\n'
        self.prompt2history[prompt] = data_point['input']
        self.history2target[data_point['input']] = target_item
        return {'prompt': prompt, 'completion': target_item}

class RLSid2TitleDataset(JSONBaseDataset):

    def __init__(self, item_file, index_file, sample=-1, seed=0, category='', dedup=False):
        super().__init__(item_file, index_file, tokenizer=None, max_len=1024, test=False, category=category, dedup=dedup, seed=seed)
        self.prompt2history = {}
        self.history2target = {}
        self.sid2title = {}
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]['title']
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    self.sid2title[combined_sid] = title
        self.data = []
        for sid, title in self.sid2title.items():
            self.data.append({'task': 'sid2title', 'input': sid, 'output': title})
        if sample > 0 and sample < len(self.data):
            self.data = random.sample(self.data, sample)
        self.get_inputs()

    def generate_prompt(self, data_point):
        prompt = f'''What is the title of item "{data_point['input']}"?'''
        response = data_point['output']
        return f'### User Input: \n{prompt}\n\n### Response:\n'

    def pre(self, idx):
        data_point = self.data[idx]
        prompt = self.generate_prompt(data_point)
        target_item = data_point['output'] + '\n'
        self.prompt2history[prompt] = data_point['input']
        self.history2target[data_point['input']] = target_item
        return {'prompt': prompt, 'completion': target_item}

class RLSidhis2TitleDataset(BaseDataset):

    def __init__(self, train_file, item_file, index_file, sample=-1, seed=0, category='', dedup=False):
        BaseDataset.__init__(self, tokenizer=None, max_len=1024, test=False, category=category, dedup=dedup, seed=seed)
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        self.prompt2history = {}
        self.history2target = {}
        self.id2title = {}
        for item_id, features in self.item_feat.items():
            self.id2title[item_id] = features['title']
        self.get_inputs()

    def get_history(self, row):
        row['history_item_sid'] = eval(row['history_item_sid'])
        L = len(row['history_item_sid'])
        history = ''
        history_str = '::'.join(row['history_item_sid'])
        for i in range(L):
            if i == 0:
                history += row['history_item_sid'][i]
            else:
                history += ', ' + row['history_item_sid'][i]
        target_item_id = str(row['item_id'])
        if target_item_id in self.id2title:
            target_title = self.id2title[target_item_id]
        else:
            target_title = f'Unknown item {target_item_id}'
        target_item_sid = row['item_sid']
        last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
        return {'input': f'The user has interacted with items {history} in chronological order. Can you predict the title of the next item that the user may expect? Analyze user preferences and then predict the title of the next item.', 'output': target_title + '\n', 'history_str': history_str, 'dedup': target_item_sid == last_history_item_sid}

    def pre(self, idx):
        history = self.get_history(self.data.iloc[idx])
        if self.dedup and history['dedup']:
            return None
        target_item = history['output']
        history['output'] = ''
        prompt = self.generate_prompt(history)
        self.prompt2history[prompt] = history['history_str']
        self.history2target[history['history_str']] = target_item
        return {'prompt': prompt, 'completion': target_item}

class FusionSeqRecDataset(BaseDataset):

    def __init__(self, train_file, item_file, index_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', dedup=False):
        BaseDataset.__init__(self, tokenizer, max_len, test, category, dedup, seed)
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        self.sid2title = {}
        self.sid2description = {}
        for item_id, sids in self.indices.items():
            if item_id in self.item_feat:
                title = self.item_feat[item_id]['title']
                description = self.item_feat[item_id]['description']
                processed_description = self._process_description(description, title)
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    self.sid2title[combined_sid] = title
                    self.sid2description[combined_sid] = processed_description
        self.get_inputs()

    def _process_description(self, description, title):
        if not description or description == '':
            return title
        if isinstance(description, list):
            desc_list = description
        elif isinstance(description, str) and description.startswith('[') and description.endswith(']'):
            try:
                desc_list = eval(description)
            except:
                return description if description.strip() else title
        else:
            return description if description.strip() else title
        if desc_list:
            non_empty_descriptions = [desc for desc in desc_list if desc and desc.strip()]
            if non_empty_descriptions:
                longest_desc = max(non_empty_descriptions, key=len)
                return longest_desc
            else:
                return title
        else:
            return title

    def generate_prompt_title(self, history):
        return f'The user has sequentially interacted with items {history}. Can you recommend the next item for him? Tell me the title of the item'

    def generate_prompt_description(self, history):
        return f"Please review the user's historical interactions: {history}, and describe what kind of item he still needs."

    def get_history(self, row):
        history_item_sid = eval(row['history_item_sid'])
        history_str = ', '.join(history_item_sid)
        target_sid = row['item_sid']
        if target_sid in self.sid2title:
            target_title = self.sid2title[target_sid]
        else:
            target_title = target_sid
        if target_sid in self.sid2description:
            target_description = self.sid2description[target_sid]
            if isinstance(target_description, str) and target_description.startswith("['") and target_description.endswith("']"):
                try:
                    desc_list = eval(target_description)
                    target_description = desc_list[0] if desc_list else target_description
                except:
                    pass
        else:
            target_description = f'An item with semantic ID {target_sid}'
        last_history_sid = history_item_sid[-1] if history_item_sid else None
        is_duplicate = target_sid == last_history_sid
        return {'history_str': history_str, 'target_title': target_title, 'target_description': target_description, 'target_sid': target_sid, 'dedup': is_duplicate}

    def generate_formatted_prompt(self, prompt, response):
        return f'### User Input: \n{prompt}\n\n### Response:\n'

    def pre(self, idx):
        instruction = 'Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you recommend the next item for the user based on their interaction history?\n\n'
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history_data = self.get_history(self.data.iloc[idx])
        if self.dedup and history_data['dedup']:
            return None
        prompt = self.generate_prompt_title(history_data['history_str'])
        target = history_data['target_title'] + '\n'
        formatted_prompt = self.generate_formatted_prompt(prompt, '')
        tokens = tokens + self.tokenizer.encode(formatted_prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        golden_tokens = self.tokenizer.encode(target, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(f'Sequence length {len(tokens)} exceeds max_len {self.max_len}')
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class TitleHistory2SidSFTDataset(BaseDataset):

    def __init__(self, train_file, item_file, index_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', dedup=False):
        BaseDataset.__init__(self, tokenizer, max_len, test, category, dedup, seed)
        self.data = pd.read_csv(train_file)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        with open(item_file, 'r') as f:
            self.item_feat = json.load(f)
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        self.id2sid = {}
        for item_id, sids in self.indices.items():
            if len(sids) >= 3:
                combined_sid = sids[0] + sids[1] + sids[2]
                self.id2sid[item_id] = combined_sid
        self.get_inputs()

    def get_history(self, row):
        history_item_title = eval(row['history_item_title'])
        history_titles = ', '.join([f'"{title}"' for title in history_item_title])
        target_item_id = str(row['item_id'])
        if target_item_id in self.id2sid:
            target_sid = self.id2sid[target_item_id]
        else:
            target_sid = target_item_id
        is_duplicate = False
        if self.dedup and 'history_item_id' in row:
            try:
                history_item_id = eval(row['history_item_id'])
                last_history_item_id = str(history_item_id[-1]) if history_item_id else None
                is_duplicate = target_item_id == last_history_item_id
            except:
                is_duplicate = False
        return {'input': f'The user has interacted with the following {self.category} items in chronological order: {history_titles}. Can you predict the next item the user may expect?', 'output': target_sid + '\n', 'history_titles': history_titles, 'target_sid': target_sid, 'dedup': is_duplicate}

    def pre(self, idx):
        instruction = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nBased on the user's historical interaction with item titles, predict the semantic ID of the next item they may expect.\n\n"
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        history_data = self.get_history(self.data.iloc[idx])
        if self.dedup and history_data['dedup']:
            return None
        target_output = history_data['output']
        history_data['output'] = ''
        prompt = self.generate_prompt(history_data)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        golden_tokens = self.tokenizer.encode(target_output, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(f'Sequence length {len(tokens)} exceeds max_len {self.max_len}')
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class PreferenceSFTDataset(BaseDataset):

    def __init__(self, user_preference_file, index_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', dedup=False):
        super().__init__(tokenizer, max_len, test, category, dedup, seed)
        with open(user_preference_file, 'r') as f:
            try:
                preference_data = json.load(f)
            except json.JSONDecodeError:
                f.seek(0)
                preference_data = []
                for line in f:
                    line = line.strip()
                    if line:
                        preference_data.append(json.loads(line))
        self.training_samples = []
        for item in preference_data:
            if item.get('split') == 'train':
                user_id = item['user']
                preference_text = item.get('user_preference', '')
                context = item.get('context', {})
                history_items = context.get('history_items', [])
                target_item = context.get('target_item')
                interaction_history = history_items + ([target_item] if target_item is not None else [])
                self.training_samples.append({'user_id': user_id, 'preference_text': preference_text, 'interaction_history': interaction_history})
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        self.data = self._prepare_preference_data()
        if sample > 0 and sample < len(self.data):
            self.data = random.sample(self.data, sample)
        self.get_inputs()

    def _prepare_preference_data(self):
        matched_data = []
        for sample in self.training_samples:
            interaction_history = sample['interaction_history']
            if not interaction_history or len(interaction_history) < 2:
                continue
            input_history = interaction_history[:-1]
            target_item = interaction_history[-1]
            row_dict = {'user_id': sample['user_id'], 'user_preference': sample['preference_text'], 'input_history': input_history, 'target_item_id': target_item}
            matched_data.append(row_dict)
        return matched_data

    def _convert_to_semantic_ids(self, item_ids):
        semantic_ids = []
        for item_id in item_ids:
            item_id_str = str(item_id)
            if item_id_str in self.indices:
                sids = self.indices[item_id_str]
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    semantic_ids.append(combined_sid)
                else:
                    semantic_ids.append(item_id_str)
            else:
                semantic_ids.append(item_id_str)
        return semantic_ids

    def get_history(self, row_data):
        input_history_ids = row_data['input_history']
        history_semantic_ids = self._convert_to_semantic_ids(input_history_ids)
        history_str = ', '.join(history_semantic_ids)
        user_preference = row_data['user_preference']
        target_item_id = row_data['target_item_id']
        target_semantic_ids = self._convert_to_semantic_ids([target_item_id])
        target_sid = target_semantic_ids[0] if target_semantic_ids else str(target_item_id)
        result = {'input': f"The user has interacted with items {history_str} in chronological order. Can you analyze the user's preferences and predict the next item?", 'output': f'### Reasoning:\n{user_preference}\n### Response:\n{target_sid}', 'history_semantic_ids': history_semantic_ids, 'user_preference': user_preference, 'target_sid': target_sid}
        return result

    def pre(self, idx):
        instruction = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nAnalyze the user's interaction history, provide insights about their preferences, and predict the next item's semantic ID.\n\n"
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        row_data = self.data[idx]
        history_and_pref = self.get_history(row_data)
        if not history_and_pref['history_semantic_ids'] or not history_and_pref['target_sid']:
            return None
        target_output = history_and_pref['output']
        history_and_pref['output'] = ''
        prompt = self.generate_prompt(history_and_pref)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        golden_tokens = self.tokenizer.encode(target_output, bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(f'Sequence length {len(tokens)} exceeds max_len {self.max_len}')
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class UserPreference2sidSFTDataset(BaseDataset):

    def __init__(self, user_preference_file, index_file, tokenizer, max_len=2048, sample=-1, test=False, seed=0, category='', dedup=False):
        super().__init__(tokenizer, max_len, test, category, dedup, seed)
        with open(user_preference_file, 'r') as f:
            try:
                preference_data = json.load(f)
            except json.JSONDecodeError:
                f.seek(0)
                preference_data = []
                for line in f:
                    line = line.strip()
                    if line:
                        preference_data.append(json.loads(line))
        self.training_samples = []
        for item in preference_data:
            if item.get('split') == 'train':
                user_id = item['user']
                preference_text = item.get('user_preference', '')
                context = item.get('context', {})
                history_items = context.get('history_items', [])
                target_item = context.get('target_item')
                interaction_history = history_items + ([target_item] if target_item is not None else [])
                self.training_samples.append({'user_id': user_id, 'preference_text': preference_text, 'interaction_history': interaction_history})
        with open(index_file, 'r') as f:
            self.indices = json.load(f)
        self.data = self._prepare_sequence_data()
        if sample > 0 and sample < len(self.data):
            self.data = random.sample(self.data, sample)
        self.get_inputs()

    def _prepare_sequence_data(self):
        matched_data = []
        for sample in self.training_samples:
            interaction_history = sample['interaction_history']
            if not interaction_history or len(interaction_history) < 2:
                continue
            input_history = interaction_history[:-1]
            target_item = interaction_history[-1]
            row_dict = {'user_id': sample['user_id'], 'user_preference': sample['preference_text'], 'input_history': input_history, 'target_item_id': target_item}
            matched_data.append(row_dict)
        return matched_data

    def _convert_to_semantic_ids(self, item_ids):
        semantic_ids = []
        for item_id in item_ids:
            item_id_str = str(item_id)
            if item_id_str in self.indices:
                sids = self.indices[item_id_str]
                if len(sids) >= 3:
                    combined_sid = sids[0] + sids[1] + sids[2]
                    semantic_ids.append(combined_sid)
                else:
                    semantic_ids.append(item_id_str)
            else:
                semantic_ids.append(item_id_str)
        return semantic_ids

    def get_input_and_target(self, row_data):
        input_history_ids = row_data['input_history']
        history_semantic_ids = self._convert_to_semantic_ids(input_history_ids)
        history_str = ', '.join(history_semantic_ids)
        user_preference = row_data['user_preference']
        target_item_id = row_data['target_item_id']
        target_semantic_ids = self._convert_to_semantic_ids([target_item_id])
        target_sid = target_semantic_ids[0] if target_semantic_ids else str(target_item_id)
        return {'input': f"The user has interacted with items {history_str} in chronological order. Can you analyze the user's preferences?\n### Reasoning:\n{user_preference}\nCan you predict the next possible item that the user may expect?", 'output': target_sid, 'history_semantic_ids': history_semantic_ids, 'user_preference': user_preference, 'target_sid': target_sid}

    def pre(self, idx):
        instruction = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nBased on the user interaction history and preference analysis, predict the next item's semantic ID.\n\n"
        tokens = self.tokenizer.encode(instruction, bos=True, eos=False)
        row_data = self.data[idx]
        input_and_target = self.get_input_and_target(row_data)
        if not input_and_target['history_semantic_ids'] or not input_and_target['target_sid']:
            return None
        target_output = input_and_target['output']
        input_and_target['output'] = ''
        prompt = self.generate_prompt(input_and_target)
        tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
        attention_mask = [1] * len(tokens)
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        golden_tokens = self.tokenizer.encode(target_output + '\n', bos=False, eos=True)
        input_prompt_len = len(tokens)
        tokens = tokens + golden_tokens
        attention_mask = [1] * len(tokens)
        labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
        if len(tokens) >= self.max_len:
            print(f'Sequence length {len(tokens)} exceeds max_len {self.max_len}')
        return {'input_ids': tokens[-self.max_len:], 'attention_mask': attention_mask[-self.max_len:], 'labels': labels[-self.max_len:]}

class POIBaseDataset(BaseDataset):

    def __init__(self, train_file, user_sid_csv, poi_sid_csv, poi_categories_csv=None, user_pref_json=None, poi_user_counts_csv=None, tokenizer=None, max_len=2048, sample=-1, seed=0, test=False, category=''):
        super().__init__(tokenizer, max_len, test, category, dedup=False, seed=seed)
        self.sample = sample
        self.seed = seed
        self.user_id_to_sid = self._load_user_sid(user_sid_csv)
        self.poi_id_to_sid = self._load_poi_sid(poi_sid_csv)
        if poi_categories_csv:
            self.poi_id_to_category = self._load_poi_categories(poi_categories_csv)
        if user_pref_json:
            self.user_pref = self._load_user_pref(user_pref_json)
        if poi_user_counts_csv:
            self.poi_user_counts = self._load_poi_user_counts(poi_user_counts_csv)
        if train_file and train_file.strip() and os.path.exists(train_file):
            self.raw_data = pd.read_csv(train_file)
            if sample > 0 and len(self.raw_data) > sample:
                self.raw_data = self.raw_data.sample(sample, random_state=seed)
            self.data = None
        else:
            self.raw_data = None
            self.data = []

    def _load_user_sid(self, path):
        df = pd.read_csv(path)
        return dict(zip(df['user_id'].astype(str), df['sid']))

    def _load_poi_sid(self, path):
        df = pd.read_csv(path)
        return dict(zip(df['poi_id'].astype(str), df['sid']))

    def _load_poi_categories(self, path):
        df = pd.read_csv(path)
        return dict(zip(df['poi_id'].astype(str), df['category']))

    def _load_user_pref(self, path):
        pref = {}
        with open(path, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                pref[item['user']] = item['user_preference']
        return pref

    def _load_poi_user_counts(self, path):
        df = pd.read_csv(path)
        df['user_ids'] = df['user_ids'].apply(lambda x: x.split(',') if pd.notna(x) else [])
        df.set_index('poi_id', inplace=True)
        df.index = df.index.astype(str).str.strip()
        return df.to_dict(orient='index')

class POISeqSFTDataset(POIBaseDataset):

    def __init__(self, train_file, user_sid_csv, poi_sid_csv, tokenizer=None, max_len=2048, sample=-1, seed=0, test=False, category='', loo_k=0):
        super().__init__(train_file, user_sid_csv, poi_sid_csv, poi_categories_csv=None, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=test, category=category)
        self.loo_k = loo_k if not test else 0
        self.too_long_count = 0
        self._build_samples()
        if tokenizer is not None and len(self.data) > 0:
            self.get_inputs()

    def _build_samples(self):
        if self.raw_data is None:
            self.data = []
            return
        samples = []
        seen_keys = set()
        for idx, row in self.raw_data.iterrows():
            uid = str(row['uid'])
            pids = ast.literal_eval(row['pids'])
            times = ast.literal_eval(row['times'])
            target_poi = str(row['target'])
            target_time = row['target_time']
            all_pids = pids + [target_poi]
            all_times = times + [target_time]
            seq_len = len(all_pids)
            if self.loo_k > 0:
                max_loo = min(seq_len - 1, self.loo_k)
                if max_loo > 0:
                    start_idx = seq_len - max_loo
                    for i in range(start_idx, seq_len):
                        hist_pids = all_pids[:i]
                        hist_times = all_times[:i]
                        target_poi_i = all_pids[i]
                        target_time_i = all_times[i]
                        user_sid = self.user_id_to_sid.get(uid, uid)
                        hist_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in hist_pids]
                        target_sid = self.poi_id_to_sid.get(str(target_poi_i), str(target_poi_i))
                        key = (user_sid, tuple(hist_sids), tuple(hist_times), target_sid, target_time_i)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        samples.append({'user_sid': user_sid, 'hist_sids': hist_sids, 'hist_times': hist_times, 'target_sid': target_sid, 'target_time': target_time_i})
                else:
                    continue
            else:
                user_sid = self.user_id_to_sid.get(uid, uid)
                hist_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in pids]
                target_sid = self.poi_id_to_sid.get(str(target_poi), str(target_poi))
                key = (user_sid, tuple(hist_sids), tuple(times), target_sid, target_time)
                if key not in seen_keys:
                    seen_keys.add(key)
                    samples.append({'user_sid': user_sid, 'hist_sids': hist_sids, 'hist_times': times, 'target_sid': target_sid, 'target_time': target_time})
        self.samples = samples
        self.data = samples

    def get_history(self, sample):
        return sample

    def pre(self, idx):
        sample = self.samples[idx]
        user_sid = sample['user_sid']
        hist_sids = sample['hist_sids']
        hist_times = sample['hist_times']
        target_sid = sample['target_sid']
        target_time = sample['target_time']
        history_items = [f'at {t}, visit {sid}' for sid, t in zip(hist_sids, hist_times)]
        history_str = '; '.join(history_items)
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nCan you predict the next possible POI that the user may visit at the specified time based on their POI visit history?\n'
        prompt = f"### User Input:\nBased on the user_{user_sid}'s POI visit history: {history_str}. Can you predict the next POI that the user_{user_sid} may visit at {target_time}?\n"
        prompt_full = instruction + task_instruction + prompt + '### Response:\n'
        target_text = target_sid + '\n'
        if self.test:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            attention_mask = [1] * len(tokens)
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            target_tokens = self.tokenizer.encode(target_text, bos=False, eos=True)
            input_prompt_len = len(tokens)
            all_tokens = tokens + target_tokens
            labels = [-100] * input_prompt_len + all_tokens[input_prompt_len:]
            attention_mask = [1] * len(all_tokens)
            if len(all_tokens) > self.max_len:
                self.too_long_count += 1
                all_tokens = all_tokens[-self.max_len:]
                attention_mask = attention_mask[-self.max_len:]
                labels = labels[-self.max_len:]
            return {'input_ids': all_tokens, 'attention_mask': attention_mask, 'labels': labels}

class POICategoryPredSFTDataset(POIBaseDataset):

    def __init__(self, train_file, user_sid_csv, poi_sid_csv, poi_categories_csv, tokenizer=None, max_len=2048, sample=-1, seed=0, test=False, category='', loo_k=0):
        super().__init__(train_file, user_sid_csv, poi_sid_csv, poi_categories_csv=poi_categories_csv, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=test, category=category)
        self.loo_k = loo_k if not test else 0
        self.too_long_count = 0
        self._build_samples()
        if tokenizer is not None and len(self.data) > 0:
            self.get_inputs()

    def _build_samples(self):
        if self.raw_data is None:
            self.data = []
            return
        samples = []
        seen_keys = set()
        for idx, row in self.raw_data.iterrows():
            uid = str(row['uid'])
            pids = ast.literal_eval(row['pids'])
            times = ast.literal_eval(row['times'])
            target_poi = str(row['target'])
            target_time = row['target_time']
            all_pids = pids + [target_poi]
            all_times = times + [target_time]
            seq_len = len(all_pids)
            if self.loo_k > 0 and seq_len > self.loo_k:
                start_idx = seq_len - self.loo_k
                for i in range(start_idx, seq_len):
                    hist_pids = all_pids[:i]
                    hist_times = all_times[:i]
                    target_poi_i = all_pids[i]
                    target_time_i = all_times[i]
                    user_sid = self.user_id_to_sid.get(uid, uid)
                    hist_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in hist_pids]
                    target_category = self.poi_id_to_category.get(str(target_poi_i), '')
                    key = (user_sid, tuple(hist_sids), tuple(hist_times), target_category, target_time_i)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    samples.append({'user_sid': user_sid, 'hist_sids': hist_sids, 'hist_times': hist_times, 'target_category': target_category, 'target_time': target_time_i})
            else:
                user_sid = self.user_id_to_sid.get(uid, uid)
                hist_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in pids]
                target_category = self.poi_id_to_category.get(str(target_poi), '')
                key = (user_sid, tuple(hist_sids), tuple(times), target_category, target_time)
                if key not in seen_keys:
                    seen_keys.add(key)
                    samples.append({'user_sid': user_sid, 'hist_sids': hist_sids, 'hist_times': times, 'target_category': target_category, 'target_time': target_time})
        self.samples = samples
        self.data = samples

    def get_history(self, sample):
        return sample

    def pre(self, idx):
        sample = self.samples[idx]
        user_sid = sample['user_sid']
        hist_sids = sample['hist_sids']
        hist_times = sample['hist_times']
        target_category = sample['target_category']
        target_time = sample['target_time']
        history_items = [f'visit {sid} at {t}' for sid, t in zip(hist_sids, hist_times)]
        history_str = ', '.join(history_items)
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nCan you recommend the next POI for the user at the specified time based on their POI visit history ?\n'
        prompt = f"### User Input:\nAnalyzing the user {user_sid}'s past POI visits: {history_str}. Can you recommend the next POI for the user {user_sid} at {target_time}? Tell me the category of the POI.\n"
        prompt_full = instruction + task_instruction + prompt + '### Response:\n'
        target_text = target_category + '\n'
        if self.test:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            attention_mask = [1] * len(tokens)
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            target_tokens = self.tokenizer.encode(target_text, bos=False, eos=True)
            input_prompt_len = len(tokens)
            all_tokens = tokens + target_tokens
            labels = [-100] * input_prompt_len + all_tokens[input_prompt_len:]
            attention_mask = [1] * len(all_tokens)
            if len(all_tokens) > self.max_len:
                self.too_long_count += 1
                all_tokens = all_tokens[-self.max_len:]
                attention_mask = attention_mask[-self.max_len:]
                labels = labels[-self.max_len:]
            return {'input_ids': all_tokens, 'attention_mask': attention_mask, 'labels': labels}

class POICategoryHistorySFTDataset(POIBaseDataset):

    def __init__(self, train_file, user_sid_csv, poi_sid_csv, poi_categories_csv, tokenizer=None, max_len=2048, sample=-1, seed=0, test=False, category='', loo_k=0):
        super().__init__(train_file, user_sid_csv, poi_sid_csv, poi_categories_csv=poi_categories_csv, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=test, category=category)
        self.loo_k = loo_k if not test else 0
        self.too_long_count = 0
        self._build_samples()
        if tokenizer is not None and len(self.data) > 0:
            self.get_inputs()

    def _build_samples(self):
        if self.raw_data is None:
            self.data = []
            return
        samples = []
        seen_keys = set()
        for idx, row in self.raw_data.iterrows():
            uid = str(row['uid'])
            pids = ast.literal_eval(row['pids'])
            times = ast.literal_eval(row['times'])
            target_poi = str(row['target'])
            target_time = row['target_time']
            all_pids = pids + [target_poi]
            all_times = times + [target_time]
            seq_len = len(all_pids)
            if self.loo_k > 0:
                max_loo = min(seq_len - 1, self.loo_k)
                if max_loo > 0:
                    start_idx = seq_len - max_loo
                    for i in range(start_idx, seq_len):
                        hist_pids = all_pids[:i]
                        hist_times = all_times[:i]
                        target_poi_i = all_pids[i]
                        target_time_i = all_times[i]
                        user_sid = self.user_id_to_sid.get(uid, uid)
                        hist_categories = [self.poi_id_to_category.get(str(pid), '') for pid in hist_pids]
                        target_sid = self.poi_id_to_sid.get(str(target_poi_i), str(target_poi_i))
                        key = (user_sid, tuple(hist_categories), tuple(hist_times), target_sid, target_time_i)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        samples.append({'user_sid': user_sid, 'hist_categories': hist_categories, 'hist_times': hist_times, 'target_sid': target_sid, 'target_time': target_time_i})
            else:
                user_sid = self.user_id_to_sid.get(uid, uid)
                hist_categories = [self.poi_id_to_category.get(str(pid), '') for pid in pids]
                target_sid = self.poi_id_to_sid.get(str(target_poi), str(target_poi))
                key = (user_sid, tuple(hist_categories), tuple(times), target_sid, target_time)
                if key not in seen_keys:
                    seen_keys.add(key)
                    samples.append({'user_sid': user_sid, 'hist_categories': hist_categories, 'hist_times': times, 'target_sid': target_sid, 'target_time': target_time})
        self.samples = samples
        self.data = samples

    def get_history(self, sample):
        return sample

    def pre(self, idx):
        sample = self.samples[idx]
        user_sid = sample['user_sid']
        hist_categories = sample['hist_categories']
        hist_times = sample['hist_times']
        target_sid = sample['target_sid']
        target_time = sample['target_time']
        history_items = [f'visit {cat} at {t}' for cat, t in zip(hist_categories, hist_times) if cat]
        history_str = ', '.join(history_items)
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nCan you recommend the next POI for the user at the specified time based on their POI category visit history ?\n'
        prompt = f"### User Input:\nAccording to the user {user_sid}'s POI category visit record: {history_str}. Can you recommend the next POI for the user {user_sid} at {target_time}?\n"
        prompt_full = instruction + task_instruction + prompt + '### Response:\n'
        target_text = target_sid + '\n'
        if self.test:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            attention_mask = [1] * len(tokens)
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            target_tokens = self.tokenizer.encode(target_text, bos=False, eos=True)
            input_prompt_len = len(tokens)
            all_tokens = tokens + target_tokens
            labels = [-100] * input_prompt_len + all_tokens[input_prompt_len:]
            attention_mask = [1] * len(all_tokens)
            if len(all_tokens) > self.max_len:
                self.too_long_count += 1
                all_tokens = all_tokens[-self.max_len:]
                attention_mask = attention_mask[-self.max_len:]
                labels = labels[-self.max_len:]
            return {'input_ids': all_tokens, 'attention_mask': attention_mask, 'labels': labels}

class POISid2CategorySFTDataset(BaseDataset):

    def __init__(self, poi_sid_csv, poi_categories_csv, tokenizer=None, max_len=512, sample=-1, seed=0, test=False, category=''):
        super().__init__(tokenizer, max_len, test, category, dedup=False, seed=seed)
        poi_sid_df = pd.read_csv(poi_sid_csv)
        poi_cat_df = pd.read_csv(poi_categories_csv)
        self.poi_sid_map = dict(zip(poi_sid_df['poi_id'].astype(str), poi_sid_df['sid']))
        self.poi_cat_map = dict(zip(poi_cat_df['poi_id'].astype(str), poi_cat_df['category']))
        self.samples = []
        for poi_id in self.poi_sid_map.keys():
            if poi_id in self.poi_cat_map:
                self.samples.append({'sid': self.poi_sid_map[poi_id], 'category': self.poi_cat_map[poi_id]})
        if sample > 0 and sample < len(self.samples):
            self.samples = random.sample(self.samples, sample)
        self.data = self.samples
        if tokenizer is not None:
            self.get_inputs()

    def pre(self, idx):
        sample = self.samples[idx]
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nAnswer the question about item identification.\n'
        prompt = f'''### User Input:\nWhat is the hierarchical category of POI "{sample['sid']}"?\n'''
        prompt_full = instruction + task_instruction + prompt + '### Response:\n'
        target_text = sample['category'] + '\n'
        if self.test:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            attention_mask = [1] * len(tokens)
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            target_tokens = self.tokenizer.encode(target_text, bos=False, eos=True)
            input_prompt_len = len(tokens)
            all_tokens = tokens + target_tokens
            labels = [-100] * input_prompt_len + all_tokens[input_prompt_len:]
            attention_mask = [1] * len(all_tokens)
            if len(all_tokens) > self.max_len:
                all_tokens = all_tokens[-self.max_len:]
                attention_mask = attention_mask[-self.max_len:]
                labels = labels[-self.max_len:]
            return {'input_ids': all_tokens, 'attention_mask': attention_mask, 'labels': labels}

class UserPreferenceSFTDataset(BaseDataset):

    def __init__(self, user_pref_json, user_sid_csv, tokenizer=None, max_len=512, sample=-1, seed=0, test=False, category=''):
        super().__init__(tokenizer, max_len, test, category, dedup=False, seed=seed)
        self.user_pref = {}
        with open(user_pref_json, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                self.user_pref[item['user']] = item['user_preference']
        user_sid_df = pd.read_csv(user_sid_csv)
        self.user_id_to_sid = dict(zip(user_sid_df['user_id'].astype(str), user_sid_df['sid']))
        self.samples = []
        for user_id in self.user_pref.keys():
            if user_id in self.user_id_to_sid:
                self.samples.append({'user_sid': self.user_id_to_sid[user_id], 'preference': self.user_pref[user_id]})
        if sample > 0 and sample < len(self.samples):
            self.samples = random.sample(self.samples, sample)
        self.data = self.samples
        if tokenizer is not None:
            self.get_inputs()

    def pre(self, idx):
        sample = self.samples[idx]
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nAnswer the question about user identification.\n'
        prompt = f"### User Input:\nWhat is the preference of user_{sample['user_sid']}?\n"
        prompt_full = instruction + task_instruction + prompt + '### Response:\n'
        target_text = sample['preference'] + '\n'
        if self.test:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            attention_mask = [1] * len(tokens)
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            target_tokens = self.tokenizer.encode(target_text, bos=False, eos=True)
            input_prompt_len = len(tokens)
            all_tokens = tokens + target_tokens
            labels = [-100] * input_prompt_len + all_tokens[input_prompt_len:]
            attention_mask = [1] * len(all_tokens)
            if len(all_tokens) > self.max_len:
                all_tokens = all_tokens[-self.max_len:]
                attention_mask = attention_mask[-self.max_len:]
                labels = labels[-self.max_len:]
            return {'input_ids': all_tokens, 'attention_mask': attention_mask, 'labels': labels}

class Preference2UserSFTDataset(BaseDataset):

    def __init__(self, user_pref_json, user_sid_csv, tokenizer=None, max_len=512, sample=-1, seed=0, test=False, category=''):
        super().__init__(tokenizer, max_len, test, category, dedup=False, seed=seed)
        self.user_pref = {}
        with open(user_pref_json, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                self.user_pref[item['user']] = item['user_preference']
        user_sid_df = pd.read_csv(user_sid_csv)
        self.user_id_to_sid = dict(zip(user_sid_df['user_id'].astype(str), user_sid_df['sid']))
        self.samples = []
        for user_id in self.user_pref.keys():
            if user_id in self.user_id_to_sid:
                self.samples.append({'preference': self.user_pref[user_id], 'user_sid': self.user_id_to_sid[user_id]})
        if sample > 0 and sample < len(self.samples):
            self.samples = random.sample(self.samples, sample)
        self.data = self.samples
        if tokenizer is not None:
            self.get_inputs()

    def pre(self, idx):
        sample = self.samples[idx]
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nAnswer the question about user identification.\n'
        prompt = f"### User Input:\nWhich user has the preference: {sample['preference']}?\n"
        prompt_full = instruction + task_instruction + prompt + '### Response:\n'
        target_text = sample['user_sid'] + '\n'
        if self.test:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            attention_mask = [1] * len(tokens)
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            target_tokens = self.tokenizer.encode(target_text, bos=False, eos=True)
            input_prompt_len = len(tokens)
            all_tokens = tokens + target_tokens
            labels = [-100] * input_prompt_len + all_tokens[input_prompt_len:]
            attention_mask = [1] * len(all_tokens)
            if len(all_tokens) > self.max_len:
                all_tokens = all_tokens[-self.max_len:]
                attention_mask = attention_mask[-self.max_len:]
                labels = labels[-self.max_len:]
            return {'input_ids': all_tokens, 'attention_mask': attention_mask, 'labels': labels}

class POIUserCategory2SidSFTDataset(POIBaseDataset):

    def __init__(self, poi_user_counts_csv, user_sid_csv, poi_sid_csv, poi_categories_csv, tokenizer=None, max_len=512, sample=-1, seed=0, test=False, category=''):
        super().__init__(train_file='', user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, poi_categories_csv=poi_categories_csv, poi_user_counts_csv=poi_user_counts_csv, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=test, category=category)
        self.samples = []
        for poi_id_raw, data in self.poi_user_counts.items():
            poi_id = str(poi_id_raw).strip()
            if poi_id not in self.poi_id_to_sid or poi_id not in self.poi_id_to_category:
                continue
            user_ids_list = data['user_ids']
            if not user_ids_list:
                continue
            user_sids = [self.user_id_to_sid.get(uid, None) for uid in user_ids_list]
            user_sids = [sid for sid in user_sids if sid is not None]
            if not user_sids:
                continue
            user_sids_display = ','.join(user_sids[:6])
            self.samples.append({'category': self.poi_id_to_category[poi_id], 'user_sids': user_sids_display, 'sid': self.poi_id_to_sid[poi_id]})
        if sample > 0 and sample < len(self.samples):
            self.samples = random.sample(self.samples, sample)
        self.data = self.samples
        if tokenizer is not None:
            self.get_inputs()

    def pre(self, idx):
        sample = self.samples[idx]
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nAnswer the question about POI identification.\n'
        raw_user_sids = sample['user_sids'].split(',')
        prefixed_user_sids = [f'user_{sid.strip()}' for sid in raw_user_sids]
        user_sids_display = ', '.join(prefixed_user_sids)
        prompt = f"### User Input:\nWhich POI has the hierarchical category: {sample['category']}, and has been visited by these users: {user_sids_display}?\n"
        prompt_full = instruction + task_instruction + prompt + '### Response:\n'
        target_text = sample['sid'] + '\n'
        if self.test:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            attention_mask = [1] * len(tokens)
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            target_tokens = self.tokenizer.encode(target_text, bos=False, eos=True)
            input_prompt_len = len(tokens)
            all_tokens = tokens + target_tokens
            labels = [-100] * input_prompt_len + all_tokens[input_prompt_len:]
            attention_mask = [1] * len(all_tokens)
            if len(all_tokens) > self.max_len:
                all_tokens = all_tokens[-self.max_len:]
                attention_mask = attention_mask[-self.max_len:]
                labels = labels[-self.max_len:]
            return {'input_ids': all_tokens, 'attention_mask': attention_mask, 'labels': labels}

class POISeq2PreferenceSFTDataset(POIBaseDataset):

    def __init__(self, train_file, user_sid_csv, poi_sid_csv, user_pref_train_json, tokenizer=None, max_len=2048, sample=-1, seed=0, test=False, category=''):
        super().__init__(train_file, user_sid_csv, poi_sid_csv, poi_categories_csv=None, tokenizer=tokenizer, max_len=max_len, sample=-1, seed=seed, test=test, category=category)
        self.row_to_pref = {}
        with open(user_pref_train_json, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                self.row_to_pref[int(item['row_index'])] = item['user_preference']
        print(f'[DEBUG] row_to_pref keys range: {min(self.row_to_pref.keys())} - {max(self.row_to_pref.keys())}, total {len(self.row_to_pref)}')
        self._build_samples(sample, seed)
        if tokenizer is not None and len(self.samples) > 0:
            self.get_inputs()

    def _build_samples(self, sample, seed):
        if self.raw_data is None:
            self.samples = []
            self.data = []
            return
        valid_indices = []
        for idx in self.raw_data.index:
            if idx in self.row_to_pref:
                valid_indices.append(idx)
        print(f'[DEBUG] raw_data has {len(self.raw_data)} rows, indices: {list(self.raw_data.index)[:10]}...')
        print(f'[DEBUG] valid indices count: {len(valid_indices)}')
        if sample > 0 and sample < len(valid_indices):
            random.seed(seed)
            valid_indices = random.sample(valid_indices, sample)
        else:
            valid_indices = valid_indices
        self.samples = []
        for idx in valid_indices:
            row = self.raw_data.loc[idx]
            uid = str(row['uid'])
            pids = ast.literal_eval(row['pids'])
            times = ast.literal_eval(row['times'])
            target_poi = str(row['target'])
            target_time = row['target_time']
            pref = self.row_to_pref[idx]
            all_pids = pids + [target_poi]
            all_times = times + [target_time]
            user_sid = self.user_id_to_sid.get(uid, uid)
            history_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in all_pids]
            history_items = [f'visit {sid} at {t}' for sid, t in zip(history_sids, all_times)]
            history_str = ', '.join(history_items)
            self.samples.append({'user_sid': user_sid, 'history_str': history_str, 'preference': pref})
        self.data = self.samples
        print(f'[Task 8 dataset] Built {len(self.samples)} samples from {len(valid_indices)} valid rows')

    def get_history(self, sample):
        return sample

    def pre(self, idx):
        sample = self.samples[idx]
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = "### Instruction:\nAnalyze the user's POI visit history, provide insights about their preferences.\n"
        prompt = f"### User Input:\nBased on the user_{sample['user_sid']}'s trajectory: {sample['history_str']}. Can you provide insights about the user_{sample['user_sid']}'s preferences?\n"
        prompt_full = instruction + task_instruction + prompt + '### Response:\n'
        target_text = sample['preference'] + '\n'
        if self.test:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            attention_mask = [1] * len(tokens)
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            tokens = self.tokenizer.encode(prompt_full, bos=True, eos=False)
            target_tokens = self.tokenizer.encode(target_text, bos=False, eos=True)
            input_prompt_len = len(tokens)
            all_tokens = tokens + target_tokens
            labels = [-100] * input_prompt_len + all_tokens[input_prompt_len:]
            attention_mask = [1] * len(all_tokens)
            if len(all_tokens) > self.max_len:
                all_tokens = all_tokens[-self.max_len:]
                attention_mask = attention_mask[-self.max_len:]
                labels = labels[-self.max_len:]
            return {'input_ids': all_tokens, 'attention_mask': attention_mask, 'labels': labels}

class CPTUserTrajectoryDataset(POIBaseDataset):

    def __init__(self, train_file, user_sid_csv, poi_sid_csv, tokenizer=None, max_len=2048, sample=-1, seed=0, test=False, category='', loo_k=0):
        super().__init__(train_file, user_sid_csv, poi_sid_csv, poi_categories_csv=None, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=test, category=category)
        self.loo_k = loo_k if not test else 0
        self._build_samples()
        if tokenizer is not None and len(self.data) > 0:
            self.get_inputs()

    def _build_samples(self):
        if self.raw_data is None:
            self.data = []
            return
        samples = []
        seen_keys = set()
        for idx, row in self.raw_data.iterrows():
            uid = str(row['uid'])
            pids = ast.literal_eval(row['pids'])
            times = ast.literal_eval(row['times'])
            target_poi = str(row['target'])
            target_time = row['target_time']
            all_pids = pids + [target_poi]
            all_times = times + [target_time]
            seq_len = len(all_pids)
            if self.loo_k > 0 and seq_len > self.loo_k:
                start_idx = seq_len - self.loo_k
                for i in range(start_idx, seq_len):
                    hist_pids = all_pids[:i]
                    hist_times = all_times[:i]
                    user_sid = self.user_id_to_sid.get(uid, uid)
                    hist_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in hist_pids]
                    key = (user_sid, tuple(hist_sids), tuple(hist_times))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    samples.append({'user_sid': user_sid, 'hist_sids': hist_sids, 'hist_times': hist_times})
            else:
                user_sid = self.user_id_to_sid.get(uid, uid)
                hist_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in pids]
                key = (user_sid, tuple(hist_sids), tuple(times))
                if key not in seen_keys:
                    seen_keys.add(key)
                    samples.append({'user_sid': user_sid, 'hist_sids': hist_sids, 'hist_times': times})
        self.samples = samples
        self.data = samples
        print(f'[CPT dataset] Built {len(self.samples)} samples')

    def pre(self, idx):
        sample = self.samples[idx]
        user_sid = sample['user_sid']
        hist_sids = sample['hist_sids']
        hist_times = sample['hist_times']
        events = [f'at {t}, visit {sid}' for sid, t in zip(hist_sids, hist_times)]
        trajectory = '; '.join(events)
        text = f"the user_{user_sid}'s POI visit history: {trajectory}."
        tokens = self.tokenizer.encode(text, bos=True, eos=True)
        attention_mask = [1] * len(tokens)
        if len(tokens) > self.max_len:
            tokens = tokens[-self.max_len:]
            attention_mask = attention_mask[-self.max_len:]
        if self.test:
            return {'input_ids': tokens, 'attention_mask': attention_mask}
        else:
            return {'input_ids': tokens, 'attention_mask': attention_mask, 'labels': tokens.copy()}

class POIRLDataset(POIBaseDataset):

    def __init__(self, train_file, user_sid_csv, poi_sid_csv, tokenizer=None, max_len=2048, sample=-1, seed=0, test=False, category='', loo_k=0):
        super().__init__(train_file, user_sid_csv, poi_sid_csv, poi_categories_csv=None, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=test, category=category)
        self.loo_k = loo_k if not test else 0
        self.too_long_count = 0
        self.prompt2history = {}
        self.history2target = {}
        self._build_samples()

    def _build_samples(self):
        if self.raw_data is None:
            self.samples = []
            return
        samples = []
        seen_keys = set()
        for idx, row in self.raw_data.iterrows():
            uid = str(row['uid'])
            pids = ast.literal_eval(row['pids'])
            times = ast.literal_eval(row['times'])
            target_poi = str(row['target'])
            target_time = row['target_time']
            all_pids = pids + [target_poi]
            all_times = times + [target_time]
            seq_len = len(all_pids)
            if self.loo_k > 0 and seq_len > self.loo_k:
                start_idx = seq_len - self.loo_k
                for i in range(start_idx, seq_len):
                    hist_pids = all_pids[:i]
                    hist_times = all_times[:i]
                    target_poi_i = all_pids[i]
                    target_time_i = all_times[i]
                    user_sid = self.user_id_to_sid.get(uid, uid)
                    hist_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in hist_pids]
                    key = (user_sid, tuple(hist_sids), tuple(hist_times), target_poi_i, target_time_i)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    samples.append({'user_sid': user_sid, 'hist_sids': hist_sids, 'hist_times': hist_times, 'target_sid': self.poi_id_to_sid.get(str(target_poi_i), str(target_poi_i)), 'target_time': target_time_i})
            else:
                user_sid = self.user_id_to_sid.get(uid, uid)
                hist_sids = [self.poi_id_to_sid.get(str(pid), str(pid)) for pid in pids]
                target_sid = self.poi_id_to_sid.get(str(target_poi), str(target_poi))
                key = (user_sid, tuple(hist_sids), tuple(times), target_sid, target_time)
                if key not in seen_keys:
                    seen_keys.add(key)
                    samples.append({'user_sid': user_sid, 'hist_sids': hist_sids, 'hist_times': times, 'target_sid': target_sid, 'target_time': target_time})
        self.samples = samples
        print(f'[POIRLDataset] Built {len(self.samples)} samples')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.pre(idx)

    def pre(self, idx):
        sample = self.samples[idx]
        user_sid = sample['user_sid']
        hist_sids = sample['hist_sids']
        hist_times = sample['hist_times']
        target_sid = sample['target_sid']
        target_time = sample['target_time']
        history_items = [f'visit {sid} at {t}' for sid, t in zip(hist_sids, hist_times)]
        history_str = ', '.join(history_items)
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nCan you predict the next possible POI that the user may visit at the specified time based on their POI visit history?\n'
        user_input = f"### User Input:\nBased on the user {user_sid}'s POI visit history: {history_str}. Can you predict the next POI that the user {user_sid} may visit at {target_time}?\n"
        prompt = instruction + task_instruction + user_input + '### Response:\n'
        history_key = '::'.join([f'{sid}@{t}' for sid, t in zip(hist_sids, hist_times)])
        self.prompt2history[prompt] = history_key
        self.history2target[history_key] = target_sid + '\n'
        return {'prompt': prompt, 'completion': target_sid + '\n'}

class RLSid2CategoryDataset(POIBaseDataset):

    def __init__(self, poi_sid_csv, poi_categories_csv, tokenizer=None, max_len=512, sample=-1, seed=0, test=False, category=''):
        super().__init__(train_file='', user_sid_csv=None, poi_sid_csv=poi_sid_csv, poi_categories_csv=poi_categories_csv, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=test, category=category)
        self.prompt2history = {}
        self.history2target = {}
        self._build_samples()

    def _build_samples(self):
        if not hasattr(self, 'poi_id_to_sid') or not hasattr(self, 'poi_id_to_category'):
            return
        self.samples = []
        for poi_id in self.poi_id_to_sid.keys():
            if poi_id in self.poi_id_to_category:
                sid = self.poi_id_to_sid[poi_id]
                cat = self.poi_id_to_category[poi_id]
                self.samples.append({'sid': sid, 'category': cat})
        if self.sample > 0 and len(self.samples) > self.sample:
            self.samples = random.sample(self.samples, self.sample)
        print(f'[RLSid2CategoryDataset] Built {len(self.samples)} samples')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.pre(idx)

    def pre(self, idx):
        sample = self.samples[idx]
        sid = sample['sid']
        category = sample['category']
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nAnswer the question about POI identification.\n'
        user_input = f'### User Input:\nWhat is the hierarchical category of POI # "{sid}"?\n'
        prompt = instruction + task_instruction + user_input + '### Response:\n'
        history_key = sid
        self.prompt2history[prompt] = history_key
        self.history2target[history_key] = category + '\n'
        return {'prompt': prompt, 'completion': category + '\n'}

class RLUserCategory2SidDataset(POIBaseDataset):

    def __init__(self, poi_user_counts_csv, user_sid_csv, poi_sid_csv, poi_categories_csv, tokenizer=None, max_len=512, sample=-1, seed=0, test=False, category=''):
        super().__init__(train_file='', user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, poi_categories_csv=poi_categories_csv, poi_user_counts_csv=poi_user_counts_csv, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=test, category=category)
        self.prompt2history = {}
        self.history2target = {}
        self._build_samples()

    def _build_samples(self):
        if not hasattr(self, 'poi_user_counts'):
            return
        self.samples = []
        for poi_id_raw, data in self.poi_user_counts.items():
            poi_id = str(poi_id_raw).strip()
            if poi_id not in self.poi_id_to_sid or poi_id not in self.poi_id_to_category:
                continue
            user_ids_list = data['user_ids']
            if not user_ids_list:
                continue
            user_sids = [self.user_id_to_sid.get(uid, None) for uid in user_ids_list]
            user_sids = [sid for sid in user_sids if sid is not None]
            if not user_sids:
                continue
            user_sids_display = ','.join(user_sids[:6])
            self.samples.append({'category': self.poi_id_to_category[poi_id], 'user_sids': user_sids_display, 'sid': self.poi_id_to_sid[poi_id]})
        if self.sample > 0 and len(self.samples) > self.sample:
            self.samples = random.sample(self.samples, self.sample)
        print(f'[RLUserCategory2SidDataset] Built {len(self.samples)} samples')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.pre(idx)

    def pre(self, idx):
        sample = self.samples[idx]
        category = sample['category']
        user_sids = sample['user_sids']
        target_sid = sample['sid']
        instruction = 'Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n'
        task_instruction = '### Instruction:\nAnswer the question about POI identification.\n'
        user_input = f'### User Input:\nWhich POI has the hierarchical category: {category}, and has been visited by user: {user_sids}?\n'
        prompt = instruction + task_instruction + user_input + '### Response:\n'
        history_key = f'{category}::{user_sids}'
        self.prompt2history[prompt] = history_key
        self.history2target[history_key] = target_sid + '\n'
        return {'prompt': prompt, 'completion': target_sid + '\n'}

class POIEvalSeqDataset(POISeqSFTDataset):

    def __init__(self, train_file, user_sid_csv, poi_sid_csv, tokenizer=None, max_len=2048, sample=-1, seed=0, category=''):
        super().__init__(train_file=train_file, user_sid_csv=user_sid_csv, poi_sid_csv=poi_sid_csv, tokenizer=tokenizer, max_len=max_len, sample=sample, seed=seed, test=True, category=category, loo_k=0)
