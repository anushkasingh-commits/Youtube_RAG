import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, faithfulness
from chain import answer
from config import CHAT_MODEL, EMBEDDING_MODEL
from ingest import extract_video_id, load_or_build_index

VIDEO_URL = "https://youtu.be/Gfr50f6ZBvo"

TEST_SET = [
    {
        "question": "Who is Demis?",
        "reference": "Replace with the answer you heard in the video.",
    },
]

def main():
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    index = load_or_build_index(extract_video_id(VIDEO_URL), embeddings)

    samples = []
    for item in TEST_SET:
        out = answer(item["question"], [], llm, index)
        samples.append({
            "user_input": item["question"],
            "response": out["answer"],
            "retrieved_contexts": out["contexts"],
            "reference": item["reference"],
        })

    dataset = EvaluationDataset.from_list(samples)
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )

    print(result)
    df = result.to_pandas()
    df.to_csv("data/eval_results.csv", index=False)
    print("Saved data/eval_results.csv")

if __name__ == "__main__":
    main()