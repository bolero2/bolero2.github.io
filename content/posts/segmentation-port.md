{"title": "TensorFlow와 PyTorch 세그멘테이션 모델의 입력·출력 검증", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision"}
왼쪽에 물체가 있는 이미지를 좌우 반전하면 물체는 오른쪽으로 이동한다. 그럼 학습할 때 같이 넣어준 Label Image도 오른쪽으로 바뀌었을까? 픽셀 몇 개만 가지고 확인해보자.

~~~python
image = [255, 0, 0]
mask = [1, 0, 0]
print(image[::-1], mask[::-1])
~~~

변환 후에는 둘 다 마지막 값이 물체에 해당해야 한다. 입력과 Mask를 각각 Random Flip 함수에 넣으면 같은 함수를 호출했더라도 두 번의 난수 결과가 달라질 수 있다.

## 모델을 옮길 때

[PIDNet](https://github.com/bolero2/PIDNet-tf2)과 [DeepLab](https://github.com/bolero2/deeplab-v3-torch)은 구조가 달라 두 모델의 출력을 직접 대조할 수는 없다. 같은 모델을 다른 Framework로 이식한다면 고정된 입력 하나를 사용해서 채널 순서부터 맞춘다. Class ID가 들어 있는 Mask의 크기를 바꿀 때는 보간 도중에 엉뚱한 Class가 생기지 않도록 확인한다.

## Channel 순서

예를 들어 한 장의 256 × 512 이미지에 대해 19개 Class의 점수가 나온다고 하자. PyTorch 쪽의 출력이 NCHW이고 TensorFlow에서 만든 모델의 출력은 NHWC인 경우이다.

~~~python
import numpy as np

x = np.zeros((1, 19, 256, 512), dtype=np.float32)
x[0, 7, 20, 30] = 1
y = x.transpose(0, 2, 3, 1)
print(x.argmax(axis=1)[0, 20, 30])
print(y.argmax(axis=-1)[0, 20, 30])
~~~

둘 다 7이다. 이 상태에서 y에도 axis=1을 넣어보면 Class 중 가장 큰 점수가 있는 위치가 아니라 세로 방향에서 가장 큰 점수가 있는 위치를 찾게 된다. 우선 이런 작은 예제로 변환 과정부터 확인하고 실제 모델 출력을 비교한다.
