{"title": "Model Atlas의 PCA 평면에서 분류 경계와 Logit 차이 계산", "date": "2026-12-22", "category": "ML", "topic": "모델 분석", "series": "Model Atlas 개발기", "order": 2}
## 1. 지도 위에서 분류기의 결과도 계산해보기

한 가지 더 해보고 싶었다. 이미지들을 점으로 찍었으니 그 뒤에 모델이 어떤 영역을 어느 Class로 분류하는지도 같이 그려보면 어떨까?

Model Atlas에서 Feature를 2차원에 표시할 때는 입력한 이미지들의 평균을 뺀 다음 SVD로 두 개의 축을 구했다. 새 이미지는 이 평균과 축을 그대로 사용한다. 그리고 이웃을 찾을 때는 지도 위의 좌표가 아니라 원래 Feature 사이의 Cosine Distance를 사용한다. [앞에서](/posts/model-atlas-errors/) 마지막 축을 버리고 거리를 구한 건 차원 축소 과정에서 없어지는 값을 보기 위한 예제이다.

마지막 분류기가 Linear Layer인 경우를 생각해보자. Feature를 x, 평균을 m, 두 개의 축을 열로 가지는 행렬을 B라고 하겠다.

~~~text
2차원 좌표              q = Bᵀ(x - m)
평면 위에서 복원한 값    x' = m + Bq

분류기에 x'를 넣으면
W x' + b = W(m + Bq) + b
         = (WB)q + (Wm + b)
~~~

처음에 WB와 Wm + b를 계산해두면 마우스를 움직일 때마다 2차원 좌표만 가지고 해당 위치에서의 Logit을 구할 수 있다. 평균을 더하는 부분을 빼먹으면 경계가 엉뚱한 곳에 그려진다.

여기서 원래 x와 x'는 다를 수 있다. 예를 들어 세 번째 축을 버렸는데 분류기가 세 번째 값만 보는 경우이다.

~~~python
x = [2, 1, -3]
projected = [2, 1, 0]

for v in [x, projected]:
    logits = [v[2] + 1, 0]
    print(logits, logits.index(max(logits)))
~~~

~~~text
[-2, 0] 1
[1, 0] 0
~~~

같은 위치에 점을 찍는데 원래 이미지를 넣었을 때는 1번, 그 위치에서 복원한 값을 넣었을 때는 0번으로 분류한다. 그래서 테스트를 작성할 때도 평면 위에서 복원한 Feature를 직접 분류기에 넣은 결과와 위 식으로 계산한 결과를 비교했다. 원본의 분류 결과와 무조건 같아야 한다고 테스트하면 안 된다.

## 2. 왜 두 번째 Class보다 첫 번째 Class의 점수가 높았을까?

이번에는 차원을 줄이기 전의 Feature를 사용한다. 1등과 2등 Class의 Weight를 각각 w1, w2라고 하면 두 Logit의 차이를 아래와 같이 구할 수 있다.

~~~text
z1 - z2 = (w1 - w2)ᵀx + (b1 - b2)
~~~

~~~python
x = [2, 3, 1]
w1, w2 = [3, 1, 0], [1, 2, 1]
bias = 2
terms = [(a-b)*v for a, b, v in zip(w1, w2, x)]
print(terms, sum(terms) + bias)
~~~

~~~text
[4, -3, -1] 2
~~~

첫 번째 Feature만 보면 4만큼 차이가 나는데 나머지 두 개를 더하니 0이 됐다. 결국 이 예제에서 두 점수의 차이는 Bias의 차이만큼 남는다.

모든 값을 화면에 출력하기 어려워서 절댓값이 큰 항목을 먼저 보여주고, 나머지 합과 Bias를 따로 표시했다. 이 세 부분을 다시 더하면 두 Logit의 차이와 일치해야 한다. 또 Softmax를 적용한 두 확률의 비율에 로그를 취하면 분모가 약분돼 같은 값이 나온다. 테스트에서는 이것도 같이 비교했다.

그럼 첫 번째 Feature가 뭘 의미할까? 여기까지 계산한 값만 가지고 첫 번째 Feature가 고양이의 귀인지 배경인지 알 수는 없다. 내가 구현한 부분에서 확인할 수 있는 건 마지막 Linear Layer에서 어느 차원의 값이 두 Class의 점수 차이에 얼마나 기여했는지까지이다.

[Model Atlas 저장소](https://github.com/bolero2/model-atlas)에서 위 두 가지 계산을 확인하는 테스트는 다음과 같이 실행했다.

~~~bash
python -m pytest api/tests/test_distribution.py -k 'fixed_projection or explanation_reconstructs'
~~~

## 3. 평균을 빼고 다시 더하는 부분

위 식에서 평균을 더하지 않으면 어떤 차이가 생길까? 두 축을 좌표축과 나란히 놓고 평균의 첫 번째 값만 5로 변경해보자.

~~~python
import numpy as np

B = np.eye(3)[:, :2]
m = np.array([5., 0., 0.])
W = np.array([[1., 0., 1.], [0., 1., 0.]])
b = np.array([0., 1.])
q = np.array([0., 1.])

direct = W @ (m + B @ q) + b
mapped = (W @ B) @ q + (W @ m + b)
wrong = (W @ B) @ q + b
np.testing.assert_allclose(mapped, direct)
for z in [direct, mapped, wrong]:
    print(z.tolist(), int(z.argmax()))
~~~

~~~text
[5.0, 2.0] 0
[5.0, 2.0] 0
[0.0, 2.0] 1
~~~

세 번째 계산에서도 점의 위치는 (0, 1)이다. 첫 번째 Class의 점수만 5만큼 작아졌다. 평균이 0인 예제로만 테스트하면 세 줄 모두 같은 값이 나오게 된다. 앞에서 세 번째 축을 버릴 때와는 달리 이 경우는 원래 평면에서 계산한 결과와도 일치하지 않는다.
