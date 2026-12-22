{"title": "이미지 임베딩 검색 결과 재정렬과 Attention 시각화", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision"}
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

## 2. Attention이 None이다

검색은 잘 된다. 그런데 Attention을 그리려고 모델의 출력값을 확인해보니 None이 나왔다.

사용하던 모델에서는 Flash Attention이나 SDPA를 사용하는 설정으로 실행했을 때 Attention Weight를 얻을 수 없었다. 그래서 시각화하는 부분에서만 eager로 변경하고 처리가 끝나면 원래 설정으로 되돌렸다. 시각화 중간에 오류가 나더라도 설정이 돌아와야 해서 이 부분은 Context Manager로 작성했다.

그 다음에는 GPU 메모리가 부족해지거나 reshape에서 오류가 났다. 검색 점수 하나를 가져올 때와는 달리 각 Layer에서 가져온 Attention의 크기가 아래와 같다.

~~~text
(Batch, Head, Sequence Length, Sequence Length)
~~~

예를 들어 나머지 조건이 동일하면 Token 개수가 두 배가 될 때 위 행렬의 원소 수는 네 배가 된다. 뒤에서 한 줄만 잘라서 사용할 예정이더라도 이미 전체 행렬을 반환받았다면 그 메모리는 사용한 셈이다.

## 3. 어느 이미지의 Attention을 그린 걸까?

텍스트로 이미지를 검색하면 이미지가 하나 들어간다. 이미지로 이미지를 검색하면?

~~~text
텍스트 검색    [노을]          [후보 이미지]
이미지 검색    [검색 이미지]    [후보 이미지]
~~~

두 번째 경우에 이미지 Token을 전부 가져오면 두 장이 같이 나온다. 내가 그리고 싶었던 건 검색 결과에 있는 두 번째 이미지이다.

모델 입력에서 이미지 Token에 해당하는 위치를 먼저 뽑았다. 그 다음 이미지별로 전처리한 Grid의 크기와 모델에서 공간 방향으로 합치는 크기를 이용했다. 아래 예제에서 두 이미지는 각각 한 Frame이고 가로, 세로로 두 개씩 합친다.

~~~python
grids = [(1, 4, 6), (1, 6, 8)]
merge = 2

def shape(grid):
    t, h, w = grid
    return t, h // merge, w // merge

def size(grid):
    t, h, w = shape(grid)
    return t * h * w

positions = list(range(2, 8)) + list(range(11, 23))
offset = size(grids[0])
target = positions[offset:offset + size(grids[1])]
print(offset, shape(grids[1]), target[0], target[-1])
~~~

~~~text
6 (1, 3, 4) 11 22
~~~

앞의 이미지에서 사용한 Token은 6개이다. 그런데 두 번째 이미지가 시작하는 위치는 6이 아니고 11이다. 이미지 사이에 다른 Token이 들어가 있기 때문이다. 여기서 6은 **이미지 Token만 추려 놓은 List에서의 위치**이다.

이제 Reranker에서 점수를 가져오는 마지막 Token에 대해 위에서 구한 위치의 Attention을 가져온다. 사용한 입력은 왼쪽에 Padding을 넣기 때문에 마지막 위치를 사용했다. 아래는 한 장에 대해 계산하는 부분만 간단하게 작성한 것이다.

~~~python
# attentions의 각 원소는 한 Layer의 Tensor이다.
rows = [layer[0].float().mean(dim=0)[-1, target]
        for layer in attentions]
heatmap = torch.stack(rows).mean(dim=0).reshape(3, 4)
~~~

Head별 평균을 구하고, 선택한 Layer들의 값을 평균 내서 가로 4칸, 세로 3칸으로 배치했다. 두 이미지의 전처리 크기가 마침 같으면 첫 번째 이미지를 잘못 가져와도 reshape은 성공한다. 일부러 크기가 다른 두 장을 입력해 보는 게 좋다.

결국 노을을 검색했을 때 왜 자동차 불빛이 나왔는지 확인하려면, 일단 처음 검색한 후보에 노을 사진이 있었는지부터 봐야 한다. 거기에서 이미 빠졌다면 Reranker의 Attention을 아무리 열심히 그려도 노을 사진의 점수는 볼 수 없다. 또 불빛 쪽의 값이 크다고 해서 색상 때문에 검색됐다고 단정하기는 어렵다. 그 부분을 가리거나 색만 제거한 입력으로 다시 검색해서 어느 단계에서 순위가 바뀌는지 비교해보고 싶다.
