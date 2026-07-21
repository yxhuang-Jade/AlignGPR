import pandas as pd
import fire
import torch
import json
import os
import time
from transformers import GenerationConfig, AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList
from data import POIEvalSeqDataset
from LogitProcessor import ConstrainedLogitsProcessor
import random
import numpy as np


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_hash(x):
    x = [str(_) for _ in x]
    return "-".join(x)


def main(
    base_model: str = "",
    test_data_path: str = "",
    user_sid_csv: str = "",
    poi_sid_csv: str = "",
    info_file: str = "",
    result_json_data: str = "",
    batch_size: int = 4,
    num_beams: int = 50,
    max_new_tokens: int = 256,
    length_penalty: float = 0.0,
    seed: int = 42,
    category: str = "POI",
    max_len: int = 2048,
):
    start_time = time.time()
    print(
        f"Inference started at: "
        f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}"
    )

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    df_sid = pd.read_csv(poi_sid_csv)
    sids = df_sid["sid"].tolist()
    candidate_texts = [f"### Response:\n{sid}\n" for sid in sids]

    if "llama" in base_model.lower() or "qwen" in base_model.lower():
        prefix_index = 3
    elif "gpt2" in base_model.lower():
        prefix_index = 4
    else:
        prefix_index = 3

    hash_dict = {}
    for text in candidate_texts:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        token_ids.append(tokenizer.eos_token_id)

        for i in range(prefix_index, len(token_ids)):
            if i == prefix_index:
                prefix_key = get_hash(token_ids[:i])
            else:
                prefix_key = get_hash(token_ids[prefix_index:i])

            if prefix_key not in hash_dict:
                hash_dict[prefix_key] = set()

            hash_dict[prefix_key].add(token_ids[i])

    for key in hash_dict:
        hash_dict[key] = list(hash_dict[key])

    def prefix_allowed_tokens_fn(batch_id, input_ids):
        hash_key = get_hash(input_ids)
        return hash_dict.get(hash_key, [])

    val_dataset = POIEvalSeqDataset(
        train_file=test_data_path,
        user_sid_csv=user_sid_csv,
        poi_sid_csv=poi_sid_csv,
        tokenizer=tokenizer,
        max_len=max_len,
        sample=-1,
        seed=seed,
        category=category,
    )

    encodings = [val_dataset[i] for i in range(len(val_dataset))]
    test_data = [
        {"output": sample["target_sid"].strip()}
        for sample in val_dataset.samples
    ]

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    def evaluate(encodings, num_beams, max_new_tokens, length_penalty):
        max_len_input = max(len(item["input_ids"]) for item in encodings)
        padded_input_ids = []
        attention_mask = []

        for item in encodings:
            ids = item["input_ids"]
            pad_len = max_len_input - len(ids)
            padded_input_ids.append(
                [tokenizer.pad_token_id] * pad_len + ids
            )
            attention_mask.append(
                [0] * pad_len + [1] * len(ids)
            )

        generation_config = GenerationConfig(
            num_beams=num_beams,
            length_penalty=length_penalty,
            num_return_sequences=num_beams,
            pad_token_id=model.config.pad_token_id,
            eos_token_id=model.config.eos_token_id,
            max_new_tokens=max_new_tokens,
            top_k=None,
            top_p=None,
            do_sample=False,
        )

        with torch.no_grad():
            constrained_logits_processor = ConstrainedLogitsProcessor(
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                num_beams=num_beams,
                base_model=base_model,
                eos_token_id=model.config.eos_token_id,
            )

            logits_processor = LogitsProcessorList(
                [constrained_logits_processor]
            )

            generation_output = model.generate(
                torch.tensor(padded_input_ids).to(device),
                attention_mask=torch.tensor(attention_mask).to(device),
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                logits_processor=logits_processor,
            )

        generated_sequences = generation_output.sequences[:, max_len_input:]
        decoded = tokenizer.batch_decode(
            generated_sequences,
            skip_special_tokens=True,
        )

        outputs = []
        for text in decoded:
            if "Response:" in text:
                text = text.split("Response:")[-1]

            text = (
                text.strip()
                .replace("\n", "")
                .replace("\r", "")
                .replace("\t", "")
            )
            outputs.append(text)

        batch_outputs = [
            outputs[i * num_beams:(i + 1) * num_beams]
            for i in range(len(outputs) // num_beams)
        ]
        return batch_outputs

    from tqdm import tqdm

    block_count = (len(encodings) + batch_size - 1) // batch_size
    chunks = [
        encodings[i * batch_size:(i + 1) * batch_size]
        for i in range(block_count)
    ]

    all_predictions = []
    for chunk in tqdm(chunks):
        predictions = evaluate(
            chunk,
            num_beams,
            max_new_tokens,
            length_penalty,
        )
        all_predictions.extend(predictions)

    for i, sample in enumerate(test_data):
        cleaned_predictions = [
            prediction.strip()
            .replace("\n", "")
            .replace("\r", "")
            .replace("\t", "")
            for prediction in all_predictions[i]
        ]
        sample["predict"] = cleaned_predictions

    with open(result_json_data, "w") as f:
        json.dump(test_data, f, indent=4)

    end_time = time.time()
    elapsed_seconds = end_time - start_time
    elapsed_minutes = elapsed_seconds / 60

    print(
        f"\nInference completed at: "
        f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}"
    )
    print(
        f"Total time: {elapsed_seconds:.2f} seconds "
        f"({elapsed_minutes:.2f} minutes)"
    )
    print(
        f"Total samples: {len(test_data)}; "
        f"generated candidates per sample: {num_beams}"
    )
    print(f"Results saved to: {result_json_data}")


if __name__ == "__main__":
    fire.Fire(main)