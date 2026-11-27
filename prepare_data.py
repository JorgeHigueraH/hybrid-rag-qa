import json
from collections import Counter
from sklearn.model_selection import train_test_split


def main():
    with open("data/contexts.json", "r", encoding="utf-8") as f:
        contexts = json.load(f)

    with open("data/questions_train.json", "r", encoding="utf-8") as f:
        questions = json.load(f)

    valid_context_ids = set()
    for ctx in contexts:
        valid_context_ids.add(ctx["id"])

    broken_refs = []
    question_types = []
    answer_lengths = []

    for q in questions:
        has_context = q["context"] is not None
        has_answer = q["answer"] is not None

        if has_context and q["context"] not in valid_context_ids:
            broken_refs.append(q["context"])

        if has_context and has_answer:
            question_types.append("corpus_con_respuesta")
        elif not has_context and has_answer:
            question_types.append("web_con_respuesta")
        elif has_context and not has_answer:
            question_types.append("corpus_sin_respuesta")
        else:
            question_types.append("sin_contexto_ni_respuesta")

        if has_answer:
            words = q["answer"].split()
            answer_lengths.append(len(words))

    paragraph_lengths = []
    for ctx in contexts:
        words = ctx["text"].split()
        paragraph_lengths.append(len(words))

    avg_paragraph = sum(paragraph_lengths) / len(paragraph_lengths)
    avg_answer = sum(answer_lengths) / len(answer_lengths)

    print(f"Total contextos: {len(contexts)}")
    print(f"Total preguntas: {len(questions)}")
    print(f"Referencias rotas: {len(broken_refs)}")
    print("Distribución de casos:", dict(Counter(question_types)))
    print(f"Palabras/párrafo (min/media/max): {min(paragraph_lengths)} / {avg_paragraph:.1f} / {max(paragraph_lengths)}")
    print(f"Palabras/respuesta (min/media/max): {min(answer_lengths)} / {avg_answer:.1f} / {max(answer_lengths)}")

    dev_data, test_data = train_test_split(
        questions,
        test_size=0.25,
        random_state=42,
        stratify=question_types, #Mantener las proporciones de los tipos de preguntas en ambas particiones
    )

    with open("data/dev.json", "w", encoding="utf-8") as f:
        json.dump(dev_data, f, indent=2, ensure_ascii=False)

    with open("data/test.json", "w", encoding="utf-8") as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)

    print(f"Particiones guardadas -> dev: {len(dev_data)} | test: {len(test_data)}")


if __name__ == "__main__":
    main()