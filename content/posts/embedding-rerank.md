{"title": "이미지 임베딩 검색 후보 추출과 Reranker 적용", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision", "series": "이미지 검색 개발기", "order": 1}
## 0. Intro

노을을 검색했는데 자동차 불빛이 나왔다.

노을 사진과 자동차 불빛이 있는 사진을 보고 있으면 둘 다 어두운 배경에 빨간색 부분이 있기는 하다. 그럼 모델이 정말 그 부분을 보고 비슷하다고 한 걸까?

이미지 검색을 구현하면서 Embedding으로 검색한 결과와 Reranker를 거친 결과를 나눠서 보고, 마지막에는 Attention도 이미지 위에 그려봤다. 그런데 같은 이미지를 시각화하는데도 검색어로 글자를 넣었을 때와 이미지를 넣었을 때 가져와야 할 위치가 달랐다.

## 1. 일단 검색 결과에 있는지부터 확인하기

검색에는 Qwen3-VL Embedding과 Reranker를 사용했다. 이미지들을 미리 Embedding해서 Index를 만들고, 검색할 때는 입력받은 Query와 가까운 이미지들을 먼저 가져온다. 그 다음 Query와 후보 이미지를 쌍으로 만들어 Reranker에 넣었다. 이미지에 대한 설명이 있으면 후보를 만들 때 같이 넣을 수 있도록 했다.

~~~mermaid
flowchart LR
    accTitle: 검색 후보를 가져온 다음 후보별 관련도를 계산하고 원래 이미지와 연결하기
    A[텍스트 또는 이미지] --> B[Embedding]
    B --> C[Index에서 후보 검색]
    C --> D[Query와 각 후보를 한 쌍으로 구성]
    A --> D
    D --> E[Reranker]
    E --> F[점수순 정렬]
    F --> G[후보 Index로 경로와 설명 조회]
~~~

여기에서 확인하고 싶은 값이 세 개 있다.

- 처음에 몇 장을 검색했는지
- 한 번에 몇 장씩 Reranker에 넣었는지
- 최종적으로 몇 장을 보여줄 것인지

예를 들어 아래와 같이 검색됐다고 하자. 점수는 설명을 위해 임의로 넣었다.

~~~python
candidates = [
    ('tail-light.jpg', .91),
    ('street.jpg', .85),
    ('sunset.jpg', .80),
]
scores = [.12, .35, .94]

order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
for i in order[:2]:
    name, similarity = candidates[i]
    print(i, name, similarity, scores[i])
~~~

~~~text
2 sunset.jpg 0.8 0.94
1 street.jpg 0.85 0.35
~~~

화면에 두 장만 보여준다고 처음부터 두 장만 검색하면 sunset.jpg는 Reranker에 들어가지도 않는다. 반면 세 장을 가져와서 두 장, 한 장씩 나눠 계산하면 세 장에 대한 점수가 전부 남는다. 마지막에 전체 점수를 정렬하고 두 장을 가져온다.

실제로 구현할 때도 후보 수와 Batch Size를 따로 설정했다. 최종 순서는 Reranker의 점수로 결정하고 처음 검색했을 때의 점수도 별도로 가지고 있다. 두 값을 더하지 않았다. Reranker를 사용하지 않는 경우에는 처음 검색한 순서를 그대로 사용한다.

또 하나, 위 결과에서 첫 번째로 출력한 값이 0이 아니라 2이다. 정렬된 순서대로 원래 이미지의 경로를 가져오면 sunset.jpg의 점수를 tail-light.jpg에 붙이게 된다. 그래서 재정렬하기 전의 Index를 같이 반환하도록 했다.


## 2. 후보를 몇 장 가져올까?

정답이 sunset.jpg 한 장일 때 위 예제에서 처음 두 장만 가져오면 검색 결과는 틀렸다. 그럼 후보를 세 장까지 늘리면 될까?

이번에는 검색어를 하나 더 추가해보자. 아래에서 각 Tuple의 첫 번째 숫자는 이미지 ID이고 두 번째 숫자는 미리 구했다고 가정한 Reranker의 점수이다. GPU를 사용하지 않고 후보 수만 변경해보기 위해 점수를 고정했다.

~~~python
queries = [
    ({3}, [(1, .12), (2, .35), (3, .94)]),
    ({4}, [(4, .80), (5, .11), (6, .93)]),
]

for k in (1, 2, 3):
    found = hit = 0
    for truth, ranked in queries:
        candidates = ranked[:k]
        found += bool(truth.intersection(i for i, _ in candidates))
        top, score = max(candidates, key=lambda row: row[1])
        hit += top in truth
    print(k, found, hit)
~~~

~~~text
1 1 1
2 1 1
3 2 1
~~~

왼쪽부터 후보 수, 후보 안에 정답이 있는 검색어 수, 마지막에 1등을 맞힌 검색어 수이다.

후보를 세 장까지 늘리니 두 검색어 모두 정답이 들어왔다. 정작 사용자에게 보여주는 첫 번째 이미지를 맞힌 건 여전히 한 건이다. 첫 번째 검색어에서는 3번이 1등으로 올라왔는데 두 번째 검색어에서는 원래 맞혔던 4번이 6번에게 밀렸다.

그래서 검색 결과가 달라지면 Query별로 처음 순위와 마지막 순위를 같이 열어봐야 한다. 위의 경우 평균만 보면 후보를 늘려도 달라진 게 없다고 생각할 수도 있다.

[다음 글에서는 검색한 사진과 검색 결과 중 어느 쪽의 Attention을 가져왔는지 확인해보자.](/posts/image-search-attention/)
