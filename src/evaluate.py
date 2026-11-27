import re
import string
from collections import Counter
from src.base import Prediction

ABSTAIN_TOKEN = "UNANSWERABLE"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    cleaned_chars = []
    for ch in text:
        if ch not in string.punctuation:
            cleaned_chars.append(ch)
    text = "".join(cleaned_chars)
    return " ".join(text.split())


def compute_em(prediction: str, ground_truth: str) -> float:
    # Exact Match (EM): evaluación estricta para respuestas factuales cerradas (1.0 o 0.0).
    # Sustituye a BLEU-4, que colapsa a 0.0 en respuestas cortas (1-3 palabras) al no haber 3-gramas ni 4-gramas.
    norm_pred = normalize_text(prediction)
    norm_gold = normalize_text(ground_truth)
    if norm_pred == norm_gold:
        return 1.0
    return 0.0


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    # Token F1 (equivalente a ROUGE-1 F1): mide el solapamiento parcial de unigramas (palabras).
    pred_tokens = normalize_text(prediction).split()
    gold_tokens = normalize_text(ground_truth).split()

    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    # Coincidencias de unigramas limitadas a su frecuencia real en la referencia
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = 0
    for count in common.values():
        num_same += count

    if num_same == 0:
        return 0.0

    # Precisión = base de BLEU-1 (coincidencias / tokens generados). Penaliza meter palabras de relleno.
    precision = num_same / len(pred_tokens)
    # Recall = idéntico a ROUGE-1 (coincidencias / tokens de referencia). Mide cuánta información clave se recupera.
    recall = num_same / len(gold_tokens)
    # Media armónica (ROUGE-1 F1): obliga a ser conciso (BLEU) y completo (ROUGE) al mismo tiempo.
    return (2 * precision * recall) / (precision + recall)


def evaluate_pipeline(predictions: list[Prediction], dataset: list[dict]) -> dict:
    total_em = 0.0
    total_f1 = 0.0
    ans_em = 0.0
    ans_f1 = 0.0
    ans_count = 0

    tp_abstain = 0
    fp_abstain = 0
    fn_abstain = 0

    recall_1_hits = 0
    recall_3_hits = 0
    mrr_sum = 0.0
    ret_count = 0

    total_latency = 0.0
    total_in_tokens = 0
    total_out_tokens = 0
    total_web_calls = 0

    for pred_obj, gold_item in zip(predictions, dataset):
        pred = pred_obj.prediction.strip()
        gold_ans = gold_item["answer"]
        gold_ctx = gold_item["context"]

        total_latency += pred_obj.latency_s
        total_in_tokens += pred_obj.input_tokens
        total_out_tokens += pred_obj.output_tokens
        total_web_calls += pred_obj.web_calls

        if gold_ctx is not None and len(pred_obj.retrieved_ids) > 0:
            ret_count += 1
            if gold_ctx == pred_obj.retrieved_ids[0]:
                recall_1_hits += 1
            if gold_ctx in pred_obj.retrieved_ids[:3]:
                recall_3_hits += 1
            if gold_ctx in pred_obj.retrieved_ids:
                rank = pred_obj.retrieved_ids.index(gold_ctx) + 1
                mrr_sum += 1.0 / rank

        is_pred_abstain = normalize_text(pred) == normalize_text(ABSTAIN_TOKEN)

        if gold_ans is None:
            if is_pred_abstain:
                tp_abstain += 1
                total_em += 1.0
                total_f1 += 1.0
            else:
                fn_abstain += 1
        else:
            ans_count += 1
            if is_pred_abstain:
                fp_abstain += 1
            else:
                em = compute_em(pred, gold_ans)
                f1 = compute_token_f1(pred, gold_ans)
                ans_em += em
                ans_f1 += f1
                total_em += em
                total_f1 += f1

    n = len(dataset)

    if (tp_abstain + fp_abstain) > 0:
        abstain_prec = tp_abstain / (tp_abstain + fp_abstain)
    else:
        abstain_prec = 0.0

    if (tp_abstain + fn_abstain) > 0:
        abstain_rec = tp_abstain / (tp_abstain + fn_abstain)
    else:
        abstain_rec = 0.0

    if (abstain_prec + abstain_rec) > 0:
        abstain_f1 = (2 * abstain_prec * abstain_rec) / (abstain_prec + abstain_rec)
    else:
        abstain_f1 = 0.0

    return {
        "recall@1": round(recall_1_hits / ret_count * 100, 2) if ret_count > 0 else 0.0,
        "recall@3": round(recall_3_hits / ret_count * 100, 2) if ret_count > 0 else 0.0,
        "mrr": round(mrr_sum / ret_count, 4) if ret_count > 0 else 0.0,
        "global_em": round(total_em / n * 100, 2),
        "global_f1": round(total_f1 / n * 100, 2),
        "answerable_em": round(ans_em / ans_count * 100, 2) if ans_count > 0 else 0.0,
        "answerable_f1": round(ans_f1 / ans_count * 100, 2) if ans_count > 0 else 0.0,
        "abstain_precision": round(abstain_prec * 100, 2),
        "abstain_recall": round(abstain_rec * 100, 2),
        "abstain_f1": round(abstain_f1 * 100, 2),
        "avg_latency_s": round(total_latency / n, 3),
        "avg_in_tokens": round(total_in_tokens / n, 1),
        "avg_out_tokens": round(total_out_tokens / n, 1),
        "web_call_rate": round(total_web_calls / n * 100, 2),
    }