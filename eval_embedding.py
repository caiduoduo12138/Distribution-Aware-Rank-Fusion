import subprocess
import torch
import json

from core.datatset import MedicalDataset
from core.chorma_store import ChromaStore
from core.bm25 import BM25Retriever
from core.metric import RetrieveMetric, MultiRetrieveMetric
from core.fusion_model import FusionModel, MeanFusionModel, ConcatFusionModel
from core.model import DualFusionModel
from core.embedding_model import Embeddings
from core.softmax_rrf import RRF, SoftmaxRRF


import random
import numpy as np
import torch


def get_embedding_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load("/home/cai/project/bm25_embedding/checkpoint/final_en_epoch6.pt", map_location='cpu')

    embedding_model = FusionModel()
    # embedding_model = MeanFusionModel()
    # embedding_model = ConcatFusionModel()
    embedding_model.load_state_dict(state_dict)
    embedding_model.to(device)
    embedding_model.eval()
    return embedding_model


def get_bge(model_path: str = "/home/cai/project/bm25_embedding/models/gte-large"):
    embedding_model = Embeddings(model_path).get_embedding_model()
    return embedding_model


def get_retrieve_metric():
    subprocess.run(["rm", "-rf", "./chroma_db"], check=True)
    embedding_model = get_embedding_model()
    # embedding_model = get_bge("/home/cai/project/bm25_embedding/checkpoint/bge-large-zh-finetuned/checkpoint-4686")
    cs = ChromaStore(persist_dir="./chroma_db", embedding_model=embedding_model)
    dataset = MedicalDataset("/home/cai/project/bm25_embedding/data/dataset/data/pubmedqa.jsonl")
    retrieve_metric = RetrieveMetric()
    data = []
    docs = []
    ranked_docs = []
    for q, ans in dataset:
        data.append((q, ans))
        docs.append(ans)

    source_data = ["" for i in docs]
    cs.store(texts=docs, source=source_data)

    for q, _ in dataset:
        top_k_results = cs.similar_search(q, top_k=10)
        ranked_docs.append(top_k_results["documents"][0])

    metric = retrieve_metric.evaluate(data, ranked_docs)
    print(metric)


if __name__ == '__main__':
    get_retrieve_metric()
