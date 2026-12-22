{"title": "자동 라벨링 결과의 IoU 매칭과 F1 계산", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision", "series": "VLM 자동 라벨링 개발기", "order": 2}
## 0. Intro

자동으로 Label을 생성하는 실험을 하면서 이전에 실행한 결과들을 다시 평가했다. 학습을 다시 한 것도 아니고, 저장해 놓은 Bounding Box를 수정한 것도 아니었다.

그런데 제일 잘 나왔던 실험이 1등에서 한참 밀려났다.

처음에는 검출해야 할 물체 중에 위치와 Class까지 맞힌 물체가 몇 개인지 확인했다. 이 방법으로 평가하면 물체가 없는 곳에 Bounding Box를 잔뜩 그린 경우는 어떻게 될까?

## 1. 정답 한 개에 예측이 두 개라면?

[앞에서](/posts/vlm-labels/) 잘라낸 영역을 다시 검출했다. 아래는 같은 이미지에 대한 정답과 예측을 원본 좌표로 변환하고 나서 비교하는 예제이다. 두 좌표의 차이를 폭과 높이로 사용했다.

~~~python
def area(box):
    x, y, r, b = box
    return max(0, r-x) * max(0, b-y)

def iou(a, b):
    overlap = area((max(a[0], b[0]), max(a[1], b[1]),
                    min(a[2], b[2]), min(a[3], b[3])))
    return overlap / (area(a) + area(b) - overlap)

gt = [((0, 0, 10, 10), "bike")]
pred = [((0, 0, 10, 10), "car"), ((0, 0, 9, 10), "bike")]
pairs = [(iou(a, b), i, j) for i, (a, _) in enumerate(gt)
         for j, (b, _) in enumerate(pred)]
used_gt, used_pred = set(), set()
for score, i, j in sorted(pairs, reverse=True):
    if score < .5:
        break
    if i in used_gt or j in used_pred:
        continue
    used_gt.add(i)
    used_pred.add(j)
    print(score, i, j, gt[i][1] == pred[j][1])
print("unmatched", sorted(set(range(len(pred))) - used_pred))
~~~

~~~text
1.0 0 0 False
unmatched [1]
~~~

두 번째 예측은 IoU가 0.9이고 자전거라고 맞혔다. 그런데 위 코드에서는 첫 번째 예측과 정답을 연결한 순간 정답 한 개를 다 사용했다. Class가 같은 것끼리만 연결하면 두 번째 예측이 선택된다. 같은 파일로 평가를 해도 이 순서에 따라 결과가 달라진다. 예제에서는 면적이 양수이고 IoU가 서로 다른 Box를 사용했다.

## 2. 평가 코드 확인하기

우선 정답과 예측 Box의 IoU를 계산했다. 남은 쌍 중 IoU가 가장 큰 쌍을 선택하고, 선택한 두 Box를 제외한 뒤 반복한다. 기준에 못 미치면 중단한다. 이렇게 위치를 먼저 연결한 후 Class를 비교했다. 여기서는 같은 정답을 여러 번 맞힐 수 없다.

아래 숫자는 순위가 왜 바뀌는지 확인하기 위해 임의로 만들었다. 정답은 10개이다.

| 실험 | 예측 Box | 위치가 맞은 Box | Class까지 맞은 Box |
|---|---:|---:|---:|
| A | 20 | 10 | 9 |
| B | 9 | 9 | 8 |

~~~python
def evaluate(gt, pred, matched, correct):
    recall = matched / gt
    precision = matched / pred
    accuracy = correct / matched if matched else 0
    f1 = 2 * precision * recall / (precision + recall) if matched else 0
    return correct / gt, f1 * accuracy

for case in [(10, 20, 10, 9), (10, 9, 9, 8)]:
    print('%.3f, %.3f' % evaluate(*case))
~~~

~~~text
0.900, 0.600
0.800, 0.842
~~~

첫 번째는 Class까지 맞힌 개수를 정답 개수로 나눴다. A가 이긴다. 두 번째는 검출 F1에 위치가 맞은 것 중 Class까지 맞힌 비율을 곱했다. 이번에는 B가 이긴다.

식을 풀어보면 훨씬 간단하다. 정답 개수를 G, 예측 개수를 P, 위치가 맞은 개수를 M, Class까지 맞은 개수를 C라고 하면 M이 0보다 클 때

~~~text
기존 점수 = M / G × C / M = C / G
변경 점수 = 2M / (G + P) × C / M = 2C / (G + P)
~~~

첫 번째 식에는 아예 P가 없다. A의 예측 Box가 20개에서 200개로 늘어나도 C가 9라면 여전히 90%가 나온다.

실제로도 이전의 결과들을 같은 평가기로 다시 계산했을 때 순위가 달라졌다. 위에서 계산한 값은 이 프로젝트에서 실험을 비교하려고 사용한 값이다. Class별 F1을 평균 내는 Macro F1이나 Object Detection의 mAP와는 계산 방법이 다르다.

## 3. 그럼 어느 부분에서 Box가 늘어났을까?

불필요하게 검출한 영역을 제거하는 부분과 앞에서 하나의 영역을 여러 개로 나눈 부분을 나눠서 확인했다. 잘못 검출한 물체를 나중에 걸러내는 과정에 신경을 많이 썼는데, 실제로는 **영역을 나누는 과정을 껐을 때** 잘못 추가된 Box가 많이 줄었다.

일부 이미지만 가지고 비교했을 때와 전체로 확인했을 때의 순서도 뒤집혔다. 그래서 다음 실험을 비교할 때는 모델 이름과 Prompt 외에 검출 Threshold, 영역 분리 여부, 평가에 사용한 이미지 목록과 평가 코드도 같이 확인해야 했다.

정답 Box가 하나 있고 그 안에 예측 Box가 두 개 있는 이미지를 열어보면 왜 문제인지 금방 보인다. 그런데 처음에 계산했던 숫자만 가지고 보면 그 이미지에서 다시 확인해 볼 이유가 없었다.
