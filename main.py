from llmrankers.setwise import SetwiseLlmRanker
from llmrankers.rankers import SearchResult

# 模拟文档
docs = [SearchResult(docid=i, text=f'this is passage {i}', score=None) for i in range(100)]
query = 'Give me passage 34'

# 使用本地模型路径
model_path = '/mnt/f/Ubuntu/models/flan-t5-large'

ranker = SetwiseLlmRanker(
    model_name_or_path=model_path,
    tokenizer_name_or_path=model_path,
    device='cuda',
    num_child=10,
    scoring='generation',
    method='heapsort',
    k=10
)

# 输出重排后的 top1 文档
print(ranker.rerank(query, docs)[0])