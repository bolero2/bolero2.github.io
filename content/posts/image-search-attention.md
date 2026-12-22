{"title": "Qwen3-VL Reranker의 이미지별 Attention 추출과 시각화", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision", "series": "이미지 검색 개발기", "order": 2}
[이미지 검색 결과](/posts/embedding-rerank/)에서 자동차 불빛이 있는 사진을 선택했다. Reranker가 사진의 어느 부분에 높은 값을 주는지 확인하려고 했다.

## 1. Attention이 None이다

검색은 잘 된다. 그런데 Attention을 그리려고 모델의 출력값을 확인해보니 None이 나왔다.

사용하던 모델에서는 Flash Attention이나 SDPA를 사용하는 설정으로 실행했을 때 Attention Weight를 얻을 수 없었다. 그래서 시각화하는 부분에서만 eager로 변경하고 처리가 끝나면 원래 설정으로 되돌렸다. 시각화 중간에 오류가 나더라도 설정이 돌아와야 해서 이 부분은 Context Manager로 작성했다.

그 다음에는 GPU 메모리가 부족해지거나 reshape에서 오류가 났다. 검색 점수 하나를 가져올 때와는 달리 각 Layer에서 가져온 Attention의 크기가 아래와 같다.

~~~text
(Batch, Head, Sequence Length, Sequence Length)
~~~

예를 들어 나머지 조건이 동일하면 Token 개수가 두 배가 될 때 위 행렬의 원소 수는 네 배가 된다. 뒤에서 한 줄만 잘라서 사용할 예정이더라도 이미 전체 행렬을 반환받았다면 그 메모리는 사용한 셈이다.

## 2. 어느 이미지의 Attention을 그린 걸까?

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

첫 번째 이미지에서 사용한 Token은 6개이다. 그런데 두 번째 이미지가 시작하는 위치는 6이 아니고 11이다. 이미지 사이에 다른 Token이 들어가 있기 때문이다. 여기서 6은 **이미지 Token만 추려 놓은 List에서의 위치**이다.

이제 Reranker에서 점수를 가져오는 마지막 Token에 대해 위에서 구한 위치의 Attention을 가져온다. 사용한 입력은 왼쪽에 Padding을 넣기 때문에 마지막 위치를 사용했다. 아래는 한 장에 대해 계산하는 부분만 간단하게 작성한 것이다.


아래 코드는 앞에서 구한 위치를 사용한다. PyTorch만 설치하고 Layer가 두 개인 경우를 만들어봤다. 첫 번째 이미지에는 1, 두 번째 이미지에는 2부터 13까지의 값을 넣고 합이 1이 되도록 나눴다. 실제 모델의 출력과 구분하기 위해 일부러 위치마다 다른 값을 넣었다.

~~~python
import torch

positions = list(range(2, 8)) + list(range(11, 23))
target = positions[6:]
v = torch.zeros(24)
v[positions[:6]] = 1
v[target] = torch.arange(2, 14).float()
v /= v.sum()
attentions = [v.expand(1, 2, 24, 24) for _ in range(2)]

def extract(indices):
    rows = [layer[0].float().mean(dim=0)[-1, indices]
            for layer in attentions]
    return torch.stack(rows).mean(dim=0).reshape(3, 4)

for indices in [range(6, 18), target]:
    heatmap = extract(indices)
    print(heatmap.shape, (heatmap[0] * 96).round().int().tolist())
~~~

~~~text
torch.Size([3, 4]) [1, 1, 0, 0]
torch.Size([3, 4]) [2, 3, 4, 5]
~~~

나눈 값은 6 + (2 + 3 + … + 13) = 96이다. 원래 넣었던 숫자를 확인하려고 다시 96을 곱했다. 첫 줄의 1 두 개는 첫 번째 이미지의 마지막 두 칸이고 0 두 개는 이미지 사이의 Token이다. 두 경우 모두 가로 4칸, 세로 3칸으로 잘 그려진다.


Head별 평균을 구하고, 선택한 Layer들의 값을 평균 내서 가로 4칸, 세로 3칸으로 배치했다. 두 이미지의 전처리 크기가 마침 같으면 첫 번째 이미지를 잘못 가져와도 reshape은 성공한다. 일부러 크기가 다른 두 장을 입력해 보는 게 좋다.

결국 노을을 검색했을 때 왜 자동차 불빛이 나왔는지 확인하려면, 일단 처음 검색한 후보에 노을 사진이 있었는지부터 봐야 한다. 거기에서 이미 빠졌다면 Reranker의 Attention을 아무리 열심히 그려도 노을 사진의 점수는 볼 수 없다. 또 불빛 쪽의 값이 크다고 해서 색상 때문에 검색됐다고 단정하기는 어렵다. 그 부분을 가리거나 색만 제거한 입력으로 다시 검색해서 어느 단계에서 순위가 바뀌는지 비교해보고 싶다.
