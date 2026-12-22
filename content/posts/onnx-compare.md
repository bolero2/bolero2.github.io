{"title": "객체 검출 모델 경량화와 ONNX 변환 결과 검증", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision/평가"}
ONNX로 변환해서 결과를 그렸더니 Bounding Box 개수가 달라졌다. 이 경우 NMS까지 다 실행한 최종 결과를 비교하면 어디서 달라졌는지 찾기가 힘들다.

~~~python
scores = [0.49999, 0.50001]
print([s >= .5 for s in scores])
~~~

차이는 0.00002인데 검출 개수는 0개와 1개가 된다. 실제 모델 출력 대신 경계에 걸린 값만 넣어봤다.

## 어디부터 비교할까?

원래 모델에 넣었던 입력 Tensor를 저장해두고 ONNX에도 같은 값을 넣는다. RGB 순서, 정규화, Padding을 양쪽에서 따로 구현하면 입력부터 달라질 수 있다. 그 다음에는 NMS 전 좌표와 점수를 비교한다. Pruning과 변환을 같이 했다면 원본, Pruning한 모델, 변환한 모델의 세 결과가 필요하다. 두 번째 결과가 빠지면 어느 과정에서 바뀌었는지 알 수가 없다.

## 비교할 값

~~~python
before = [0.49999, 0.9]
after = [0.50001, 0.899]
for i, (a, b) in enumerate(zip(before, after)):
    print(i, round(abs(a-b), 6), (a >= .5) != (b >= .5))
~~~

~~~text
0 2e-05 True
1 0.001 False
~~~

오차가 큰 건 두 번째인데 검출 결과가 달라진 건 첫 번째다. 좌표와 Class가 동일하다고 가정한 예제이다. 원래 모델과 변환한 모델의 출력 순서가 다르면 같은 Index끼리 빼기 전에 대응하는 Box부터 찾아야 한다.
