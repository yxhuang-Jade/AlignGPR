import fire
import math
import json
import pandas as pd
import numpy as np
from tqdm import tqdm

def calc(
    path: str,
    poi_sid_csv: str,
    topk_list = [1, 3, 5, 10, 20, 50]
):
    df = pd.read_csv(poi_sid_csv)
    all_sids = df['sid'].tolist()
    sid_set = set(all_sids)

    with open(path, 'r') as f:
        test_data = json.load(f)

    predictions = []
    for sample in test_data:
        preds = [p.strip().replace('\n', '').replace('\r', '').replace('\t', '') for p in sample["predict"]]
        predictions.append(preds)
    targets = [sample["output"].strip() for sample in test_data]

    n_beam = len(predictions[0])
    valid_topk = [k for k in topk_list if k <= n_beam]
    ALLNDCG = np.zeros(len(valid_topk))
    ALLHR = np.zeros(len(valid_topk))

    mrr_sum = 0.0

    for pred_list, true_item in tqdm(zip(predictions, targets), total=len(predictions)):
        rank = None
        for i, pred in enumerate(pred_list):
            if pred == true_item:
                rank = i
                break
        if rank is None:
            rank = n_beam
        else:
            mrr_sum += 1.0 / (rank + 1)

        for idx, k in enumerate(valid_topk):
            if rank < k:
                ALLNDCG[idx] += 1.0 / math.log2(rank + 2)
                ALLHR[idx] += 1

    mrr = mrr_sum / len(test_data)

    print(f"Number of beams: {n_beam}")
    print("Top-k:", valid_topk)
    print("NDCG:", ALLNDCG / len(test_data))
    print("HR:  ", ALLHR / len(test_data))
    print("MRR:  ", mrr)

if __name__ == "__main__":
    fire.Fire(calc)