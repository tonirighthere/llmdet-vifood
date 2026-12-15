# Copyright (c) OpenMMLab. All rights reserved.
import json
from typing import Optional

from mmcv.transforms import BaseTransform

from mmdet.registry import TRANSFORMS
from mmdet.structures.bbox import BaseBoxes

try:
    from transformers import AutoTokenizer
    from transformers import BertModel as HFBertModel
except ImportError:
    AutoTokenizer = None
    HFBertModel = None

import random
import re

import numpy as np
import copy
import torch

def clean_name(name):
    name = re.sub(r'\(.*\)', '', name)
    name = re.sub(r'_', ' ', name)
    name = re.sub(r'  ', ' ', name)
    name = name.lower()
    return name


def check_for_positive_overflow(gt_bboxes, gt_labels, text, tokenizer,
                                max_tokens):
    # Check if we have too many positive labels
    # generate a caption by appending the positive labels
    positive_label_list = np.unique(gt_labels).tolist()
    # random shuffule so we can sample different annotations
    # at different epochs
    random.shuffle(positive_label_list)

    kept_lables = []
    length = 0

    for index, label in enumerate(positive_label_list):

        label_text = clean_name(text[str(label)]) + '. '

        tokenized = tokenizer.tokenize(label_text)

        length += len(tokenized)

        if length > max_tokens:
            break
        else:
            kept_lables.append(label)

    keep_box_index = []
    keep_gt_labels = []
    for i in range(len(gt_labels)):
        if gt_labels[i] in kept_lables:
            keep_box_index.append(i)
            keep_gt_labels.append(gt_labels[i])

    return gt_bboxes[keep_box_index], np.array(
        keep_gt_labels, dtype=np.long), length


def generate_senetence_given_labels(positive_label_list, negative_label_list,
                                    text):
    label_to_positions = {}

    label_list = negative_label_list + positive_label_list

    random.shuffle(label_list)

    pheso_caption = ''

    label_remap_dict = {}
    for index, label in enumerate(label_list):

        start_index = len(pheso_caption)

        pheso_caption += clean_name(text[str(label)])

        end_index = len(pheso_caption)

        if label in positive_label_list:
            label_to_positions[index] = [[start_index, end_index]]
            label_remap_dict[int(label)] = index

        # if index != len(label_list) - 1:
        #     pheso_caption += '. '
        pheso_caption += '. '

    return label_to_positions, pheso_caption, label_remap_dict


@TRANSFORMS.register_module()
class RandomSamplingNegPos(BaseTransform):

    def __init__(self,
                 tokenizer_name,
                 num_sample_negative=85,
                 max_tokens=256,
                 full_sampling_prob=0.5,
                 label_map_file=None):
        if AutoTokenizer is None:
            raise RuntimeError(
                'transformers is not installed, please install it by: '
                'pip install transformers.')

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.num_sample_negative = num_sample_negative
        self.full_sampling_prob = full_sampling_prob
        self.max_tokens = max_tokens
        self.label_map = None
        if label_map_file:
            with open(label_map_file, 'r') as file:
                self.label_map = json.load(file)

    def transform(self, results: dict) -> dict:
        if 'phrases' in results:
            return self.vg_aug(results)
        else:
            return self.od_aug(results)

    def vg_aug(self, results):
        gt_bboxes = results['gt_bboxes']
        if isinstance(gt_bboxes, BaseBoxes):
            gt_bboxes = gt_bboxes.tensor
        gt_labels = results['gt_bboxes_labels']
        text = results['text'].lower().strip()
        if not text.endswith('.'):
            text = text + '. '

        phrases = results['phrases']
        # TODO: add neg
        positive_label_list = np.unique(gt_labels).tolist()
        label_to_positions = {}
        for label in positive_label_list:
            label_to_positions[label] = phrases[label]['tokens_positive']

        results['gt_bboxes'] = gt_bboxes
        results['gt_bboxes_labels'] = gt_labels

        results['text'] = text
        results['tokens_positive'] = label_to_positions
        return results

    def od_aug(self, results):
        gt_bboxes = results['gt_bboxes']
        if isinstance(gt_bboxes, BaseBoxes):
            gt_bboxes = gt_bboxes.tensor
        gt_labels = results['gt_bboxes_labels']

        if 'text' not in results:
            assert self.label_map is not None
            text = self.label_map
        else:
            text = results['text']

        original_box_num = len(gt_labels)
        # If the category name is in the format of 'a/b' (in object365),
        # we randomly select one of them.
        for key, value in text.items():
            if '/' in value:
                text[key] = random.choice(value.split('/')).strip()

        gt_bboxes, gt_labels, positive_caption_length = \
            check_for_positive_overflow(gt_bboxes, gt_labels,
                                        text, self.tokenizer, self.max_tokens)

        if len(gt_bboxes) < original_box_num:
            print('WARNING: removed {} boxes due to positive caption overflow'.
                  format(original_box_num - len(gt_bboxes)))

        valid_negative_indexes = list(text.keys())

        positive_label_list = np.unique(gt_labels).tolist()
        full_negative = self.num_sample_negative

        if full_negative > len(valid_negative_indexes):
            full_negative = len(valid_negative_indexes)

        outer_prob = random.random()

        if outer_prob < self.full_sampling_prob:
            # c. probability_full: add both all positive and all negatives
            num_negatives = full_negative
        else:
            if random.random() < 1.0:
                num_negatives = np.random.choice(max(1, full_negative)) + 1
            else:
                num_negatives = full_negative

        # Keep some negatives
        negative_label_list = set()
        if num_negatives != -1:
            if num_negatives > len(valid_negative_indexes):
                num_negatives = len(valid_negative_indexes)

            for i in np.random.choice(
                    valid_negative_indexes, size=num_negatives, replace=False):
                if int(i) not in positive_label_list:
                    negative_label_list.add(i)

        random.shuffle(positive_label_list)

        negative_label_list = list(negative_label_list)
        random.shuffle(negative_label_list)

        negative_max_length = self.max_tokens - positive_caption_length
        screened_negative_label_list = []

        for negative_label in negative_label_list:
            label_text = clean_name(text[str(negative_label)]) + '. '

            tokenized = self.tokenizer.tokenize(label_text)

            negative_max_length -= len(tokenized)

            if negative_max_length > 0:
                screened_negative_label_list.append(negative_label)
            else:
                break
        negative_label_list = screened_negative_label_list
        label_to_positions, pheso_caption, label_remap_dict = \
            generate_senetence_given_labels(positive_label_list,
                                            negative_label_list, text)

        # label remap
        if len(gt_labels) > 0:
            gt_labels = np.vectorize(lambda x: label_remap_dict[x])(gt_labels)

        results['gt_bboxes'] = gt_bboxes
        results['gt_bboxes_labels'] = gt_labels

        results['text'] = pheso_caption
        results['tokens_positive'] = label_to_positions

        return results


def clean_phrase(phrase: str):
    phrase = phrase.lower().strip('.')
    delete_words = ['a ', 'an ', 'the ', 'one ', 'two ', 'three ', 'four ', 'five ', 'six ', 'seven ', 'eigth ', 'nine ']
    for word in delete_words:
        if phrase.startswith(word):
            phrase = phrase[len(word):]
    return phrase.capitalize() + '.'


_LEFT_RIGHT = re.compile(r'\b(left|right)\b', re.IGNORECASE)


def swap_left_right(text: str) -> str:
    """Đổi left <-> right (giữ hoa/thường chữ đầu) cho caption ảnh khi ảnh đã lật ngang.

    Chỉ áp cho caption tiếng Anh: 'bright', 'leftover' không bị đụng vì so khớp nguyên từ.
    """
    def rep(m):
        word = m.group(0)
        other = 'right' if word.lower() == 'left' else 'left'
        return other.capitalize() if word[0].isupper() else other
    return _LEFT_RIGHT.sub(rep, text)


@TRANSFORMS.register_module()
class RandomSamplingNegPos2(BaseTransform):

    def __init__(self,
                 tokenizer_name,
                 tokenizer_name2,
                 num_sample_negative=85,
                 lmm_max_token_length=512,
                 max_tokens=256,
                 num_region_caption=0,
                 full_sampling_prob=0.5,
                 label_map_file=None,
                 class_drop_file=None,
                 vg_negative_file=None,
                 use_region_captions=True,
                 flip_lmm_caption=True):
        if AutoTokenizer is None:
            raise RuntimeError(
                'transformers is not installed, please install it by: '
                'pip install transformers.')

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.lmm_tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_name2,
                cache_dir=None, 
                model_max_length=lmm_max_token_length, 
                padding_side="right")
        self.num_sample_negative = num_sample_negative
        self.full_sampling_prob = full_sampling_prob
        self.max_tokens = max_tokens
        self.num_region_caption = num_region_caption
        # Sửa 12/11/2026 (B5/B5-EN train trước bản sửa, tương đương cả hai cờ = False):
        # - use_region_captions: đích loss LMM vùng là caption vùng của dữ liệu (`region_captions`, vd. 'plate of
        #   steamed rice cakes, thin white batter layer') thay vì chỉ tên món; không có caption thì vẫn dùng tên.
        # - flip_lmm_caption: ảnh đã lật ngang thì đổi left <-> right trong caption ảnh của LMM (caption VG cho BERT
        #   đã có bản lật riêng qua SampleCaptionVariant), tránh dạy LMM câu sai vị trí.
        self.use_region_captions = use_region_captions
        self.flip_lmm_caption = flip_lmm_caption
        self.label_map = None
        if label_map_file:
            with open(label_map_file, 'r') as file:
                self.label_map = json.load(file)
        # Class dropout cho lớp đầu (OD mode): {label_id: prob}. Lớp bị drop ở một mẫu thì
        # bỏ box của nó và không đưa tên vào prompt (kể cả làm negative) -> không sinh negative sai.
        self.class_drop_prob = {}
        if class_drop_file:
            with open(class_drop_file, 'r') as file:
                self.class_drop_prob = {int(k): float(v) for k, v in json.load(file).items()}
        # Negative cho VG mode (caption): taxonomy.json -> tên lớp + lớp dễ nhầm (confusable_with).
        # Không có file thì vg_aug giữ hành vi gốc (không negative).
        self.vg_names, self.vg_confusable = [], {}
        if vg_negative_file:
            with open(vg_negative_file, 'r', encoding='utf-8') as file:
                classes = json.load(file)['classes']
            self.vg_names = [c['name'] for c in classes]
            self.vg_confusable = {c['name'].lower(): [o['name'] for o in c.get('confusable_with', [])]
                                  for c in classes}
        from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
        self.IGNORE_INDEX = IGNORE_INDEX
        self.IMAGE_TOKEN_INDEX = IMAGE_TOKEN_INDEX
        # roles = {"human": "<|im_start|>user", "gpt": "<|im_start|>assistant"}
        self.roles = {"human": "user", "gpt": "assistant"}

        # Add image tokens to tokenizer as a special tokens
        # When there is actually an image, we add the image tokens as a special token
        self.lmm_tokenizer.add_tokens(["<image>"], special_tokens=True)

        self.image_token_index = self.lmm_tokenizer.convert_tokens_to_ids("<image>")
        im_start, im_end = self.lmm_tokenizer.additional_special_tokens_ids
        # unmask_tokens = ["<|im_start|>", "<|im_start|>", "\n"]
        self.unmask_tokens_idx =  [198, im_start, im_end]

        # Reset Qwen chat templates so that it won't include system message every time we apply
        chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        self.lmm_tokenizer.chat_template = chat_template

        self.image_level_input_id = None
        self.image_level_target = None
        self.region_level_input_id = None
        self.region_level_target = None


    def get_LMM_input(self, type, source):

        input_id, target = [], []
        if type == 'image':
            if self.image_level_input_id is not None:
                input_id = copy.deepcopy(self.image_level_input_id)
                target = copy.deepcopy(self.image_level_target)
            else:
                # Build system message for each sentence
                input_id += self.lmm_tokenizer.apply_chat_template([{"role" : "system", "content" : "You are a helpful assistant."}])
                target += [self.IGNORE_INDEX] * len(input_id)

                conv = source[0]
                role = conv["from"]
                content = conv["value"]

                role =  self.roles.get(role, role)
                
                conv = [{"role" : role, "content" : content}]
                encode_id = self.lmm_tokenizer.apply_chat_template(conv)
                input_id += encode_id
                target += [self.IGNORE_INDEX] * len(encode_id)

                for idx, encode_id in enumerate(input_id):
                    if encode_id in self.unmask_tokens_idx:
                        target[idx] = encode_id
                    if encode_id == self.image_token_index:
                        input_id[idx] = self.IMAGE_TOKEN_INDEX
                
                self.image_level_input_id = copy.deepcopy(input_id)
                self.image_level_target = copy.deepcopy(target)

        elif type == 'region':
            if self.region_level_input_id is not None:
                input_id = copy.deepcopy(self.region_level_input_id)
                target = copy.deepcopy(self.region_level_target)
            else:
                # Build system message for each sentence
                input_id += self.lmm_tokenizer.apply_chat_template([{"role" : "system", "content" : "You are a helpful assistant."}])
                target += [self.IGNORE_INDEX] * len(input_id)

                conv = source[0]
                role = conv["from"]
                content = conv["value"]

                role =  self.roles.get(role, role)
                
                conv = [{"role" : role, "content" : content}]
                encode_id = self.lmm_tokenizer.apply_chat_template(conv)
                input_id += encode_id
                target += [self.IGNORE_INDEX] * len(encode_id)

                for idx, encode_id in enumerate(input_id):
                    if encode_id in self.unmask_tokens_idx:
                        target[idx] = encode_id
                    if encode_id == self.image_token_index:
                        input_id[idx] = self.IMAGE_TOKEN_INDEX
                
                self.region_level_input_id = copy.deepcopy(input_id)
                self.region_level_target = copy.deepcopy(target)
        
        else:
            raise NotImplementedError
        
        conv = source[1]
        role = conv["from"]
        content = conv["value"]

        role =  self.roles.get(role, role)
        
        conv = [{"role" : role, "content" : content}]
        encode_ids = self.lmm_tokenizer.apply_chat_template(conv)
        sub_target = copy.deepcopy(encode_ids)

        for idx, encode_id in enumerate(encode_ids):
            if encode_id in self.unmask_tokens_idx:
                sub_target[idx] = encode_id
            if encode_id == self.image_token_index:
                encode_ids[idx] = self.IMAGE_TOKEN_INDEX
        
        input_id += encode_ids
        target += sub_target
        
        return dict(
            input_id=input_id,
            label=target,
        )
        

    def transform(self, results: dict) -> dict:
        ori_conv = copy.deepcopy(results['conversations'])
        conv = results['conversations']
        if (self.flip_lmm_caption and len(conv) > 1 and results.get('flip', False)
                and results.get('flip_direction') == 'horizontal'):
            conv = copy.deepcopy(conv)
            conv[1]['value'] = swap_left_right(conv[1]['value'])
        results['conversations'] = self.get_LMM_input('image', conv)
        results['ori_conv'] = ori_conv
        is_vg = 'phrases' in results
        # OD: label map (class id -> tên) phải lấy TRƯỚC od_aug vì od_aug ghi đè results['text'] bằng prompt
        name_map = None if is_vg else dict(results['text'] if 'text' in results else self.label_map)
        results = self.vg_aug(results) if is_vg else self.od_aug(results)
        if self.num_region_caption > 0:
            # Chọn region SAU aug: class dropout / tràn token đã bỏ box, box_index phải trỏ vào gt cuối cùng
            results['region_conversations'] = self._region_conversations(results, name_map)
        return results

    def _region_conversations(self, results: dict, name_map: Optional[dict]) -> dict:
        """Hội thoại vùng cho LMM: mỗi box được chọn -> caption vùng nếu có (use_region_captions),
        không thì tên món (OD) hoặc phrase của region (VG)."""
        # OD: gt_bboxes_labels đã remap theo prompt -> dùng class id gốc od_aug lưu lại
        class_ids = results.pop('gt_class_ids', results['gt_bboxes_labels'])
        box_index = torch.randperm(len(class_ids))[:self.num_region_caption]
        region_captions = (results.get('region_captions') or {}) if self.use_region_captions else {}
        conversations = []
        for i in box_index.tolist():
            label = int(class_ids[i])
            if name_map is None:
                region = results['phrases'][label]
                phrase = (region.get('region_caption') if self.use_region_captions else None) or region['phrase']
                phrase = random.choice(phrase) if isinstance(phrase, list) else phrase
            else:
                phrase = region_captions.get(str(label)) or random.choice(name_map[str(label)].split('/')).strip()
                # G4 p4i (R1): nhiều box cùng lớp có caption vùng khác nhau -> danh sách, chọn ngẫu nhiên
                phrase = random.choice(phrase) if isinstance(phrase, list) else phrase
            conversations.append(self.get_LMM_input('region', [
                {'from': 'human', 'value': '<image>\nDescribe the region in a phrase.'},
                {'from': 'gpt', 'value': clean_phrase(phrase)}]))
        return {'box_index': box_index, 'conversations': conversations}

    def vg_aug(self, results):
        gt_bboxes = results['gt_bboxes']
        if isinstance(gt_bboxes, BaseBoxes):
            gt_bboxes = gt_bboxes.tensor
        gt_labels = results['gt_bboxes_labels']
        text = results['text'].lower().strip()
        if not text.endswith('.'):
            text = text + '. '

        phrases = results['phrases']
        positive_label_list = np.unique(gt_labels).tolist()
        if self.vg_names:
            text = self._append_vg_negatives(text, {phrases[l]['phrase'] for l in positive_label_list},
                                             results.get('neg_pool'))
        label_to_positions = {}
        for label in positive_label_list:
            label_to_positions[label] = phrases[label]['tokens_positive']

        results['gt_bboxes'] = gt_bboxes
        results['gt_bboxes_labels'] = gt_labels

        results['text'] = text
        results['tokens_positive'] = label_to_positions
        return results

    def _append_vg_negatives(self, text, present, pool=None):
        """Nối tên lớp KHÔNG có trong ảnh sau caption ('<caption> tên a. tên b. ').

        Lớp dễ nhầm với lớp có mặt (taxonomy confusable_with) được ưu tiên và luôn giữ khi còn
        chỗ; lớp còn lại lấy hết (xác suất full_sampling_prob) hoặc một số ngẫu nhiên, giống od_aug.
        Span dương nằm trong caption phía trước nên không đổi vị trí.
        """
        present = {p.lower() for p in present}
        hard = []
        for p in present:
            for n in self.vg_confusable.get(p, ()):
                if n.lower() not in present and n not in hard:
                    hard.append(n)
        if pool is not None:
            # G4 p4i: ảnh web chỉ có nhãn món đích -> negative chỉ lấy trong pool của dòng dữ liệu
            # (lớp novel khác + lớp dễ nhầm), tránh gọi tên món base có thật trong ảnh là negative
            pool_l = {n.lower() for n in pool}
            hard = [n for n in hard if n.lower() in pool_l]
            names = list(pool)
        else:
            names = self.vg_names
        rest = [n for n in names if n.lower() not in present and n not in hard]
        random.shuffle(hard)
        random.shuffle(rest)
        if random.random() >= self.full_sampling_prob:
            rest = rest[:random.randint(0, len(rest))]
        budget = self.max_tokens - 2 - len(self.tokenizer.tokenize(text))  # [CLS], [SEP]
        chosen = []
        for n in hard + rest:
            k = len(self.tokenizer.tokenize(n + '. '))
            if k <= budget:
                chosen.append(n.lower())
                budget -= k
        random.shuffle(chosen)
        if not chosen:
            return text
        return text.rstrip() + ' ' + '. '.join(chosen) + '. '

    def od_aug(self, results):
        gt_bboxes = results['gt_bboxes']
        if isinstance(gt_bboxes, BaseBoxes):
            gt_bboxes = gt_bboxes.tensor
        gt_labels = results['gt_bboxes_labels']

        if 'text' not in results:
            assert self.label_map is not None
            text = self.label_map
        else:
            text = results['text']
        text = dict(text)  # không sửa label_map dùng chung khi chọn alias
        num_input_boxes = len(gt_labels)

        dropped_labels = set()
        if self.class_drop_prob and len(gt_labels) > 0:
            present = np.unique(gt_labels).tolist()
            dropped_labels = {l for l in present
                              if random.random() < self.class_drop_prob.get(int(l), 0.0)}
            if len(dropped_labels) == len(present):  # luôn giữ ít nhất một lớp dương
                dropped_labels.discard(random.choice(present))
            if dropped_labels:
                keep = ~np.isin(gt_labels, list(dropped_labels))
                gt_bboxes = gt_bboxes[torch.from_numpy(keep)] if isinstance(
                    gt_bboxes, torch.Tensor) else gt_bboxes[keep]
                gt_labels = gt_labels[keep]

        original_box_num = len(gt_labels)
        # If the category name is in the format of 'a/b' (in object365),
        # we randomly select one of them.
        for key, value in text.items():
            if '/' in value:
                text[key] = random.choice(value.split('/')).strip()

        gt_bboxes, gt_labels, positive_caption_length = \
            check_for_positive_overflow(gt_bboxes, gt_labels,
                                        text, self.tokenizer, self.max_tokens)

        if len(gt_bboxes) < original_box_num:
            print('WARNING: removed {} boxes due to positive caption overflow'.
                  format(original_box_num - len(gt_bboxes)))

        valid_negative_indexes = [k for k in text.keys() if int(k) not in dropped_labels]

        positive_label_list = np.unique(gt_labels).tolist()
        full_negative = self.num_sample_negative

        if full_negative > len(valid_negative_indexes):
            full_negative = len(valid_negative_indexes)

        outer_prob = random.random()

        if outer_prob < self.full_sampling_prob:
            # c. probability_full: add both all positive and all negatives
            num_negatives = full_negative
        else:
            if random.random() < 1.0:
                num_negatives = np.random.choice(max(1, full_negative)) + 1
            else:
                num_negatives = full_negative

        # Keep some negatives
        negative_label_list = set()
        if num_negatives != -1:
            if num_negatives > len(valid_negative_indexes):
                num_negatives = len(valid_negative_indexes)

            for i in np.random.choice(
                    valid_negative_indexes, size=num_negatives, replace=False):
                if int(i) not in positive_label_list:
                    negative_label_list.add(i)

        random.shuffle(positive_label_list)

        negative_label_list = list(negative_label_list)
        random.shuffle(negative_label_list)

        negative_max_length = self.max_tokens - positive_caption_length
        screened_negative_label_list = []

        for negative_label in negative_label_list:
            label_text = clean_name(text[str(negative_label)]) + '. '

            tokenized = self.tokenizer.tokenize(label_text)

            negative_max_length -= len(tokenized)

            if negative_max_length > 0:
                screened_negative_label_list.append(negative_label)
            else:
                break
        negative_label_list = screened_negative_label_list
        label_to_positions, pheso_caption, label_remap_dict = \
            generate_senetence_given_labels(positive_label_list,
                                            negative_label_list, text)

        results['gt_class_ids'] = np.asarray(gt_labels).copy()  # cho _region_conversations (trước remap)
        # label remap
        if len(gt_labels) > 0:
            gt_labels = np.vectorize(lambda x: label_remap_dict[x])(gt_labels)

        results['gt_bboxes'] = gt_bboxes
        results['gt_bboxes_labels'] = gt_labels

        results['text'] = pheso_caption
        results['tokens_positive'] = label_to_positions

        # box bị bỏ (class dropout / tràn token) -> cắt gt_ignore_flags cho cùng độ dài,
        # nếu không PackDetInputs sẽ lệch index. ODVG OD mode không có box ignore.
        if 'gt_ignore_flags' in results and len(results['gt_ignore_flags']) != len(gt_labels):
            assert len(results['gt_ignore_flags']) == num_input_boxes and \
                not results['gt_ignore_flags'].any()
            results['gt_ignore_flags'] = np.zeros(len(gt_labels), dtype=bool)

        return results






@TRANSFORMS.register_module()
class SampleCaptionVariant(BaseTransform):
    """Chọn ngẫu nhiên một biến thể caption (ODVGDataset `caption_variants`) cho mỗi lần load.

    Đặt SAU RandomFlip: nếu ảnh đã lật ngang thì dùng bản caption lật (trái <-> phải) để từ chỉ
    vị trí khớp ảnh. Box không đổi, chỉ thay `text` và tokens_positive của từng region.
    """

    def transform(self, results: dict) -> dict:
        variants = results.get('caption_variants')
        if not variants:
            return results
        v = random.choice(variants)
        flipped = results.get('flip', False) and results.get('flip_direction') == 'horizontal'
        results['text'] = v['flip_text'] if flipped else v['text']
        tokens = v['flip_tokens'] if flipped else v['tokens']
        results['phrases'] = {i: dict(p, tokens_positive=tokens[i]) for i, p in results['phrases'].items()}
        return results


@TRANSFORMS.register_module()
class LoadTextAnnotations(BaseTransform):

    def transform(self, results: dict) -> dict:
        if 'phrases' in results:
            tokens_positive = [
                phrase['tokens_positive']
                for phrase in results['phrases'].values()
            ]
            results['tokens_positive'] = tokens_positive
        else:
            text = results['text']
            results['text'] = list(text.values())
        return results
