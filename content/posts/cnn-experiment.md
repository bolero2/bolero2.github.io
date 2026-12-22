{"title": "CNN 구현 시 모델 구조와 실험 설정 관리", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision"}
Convolution의 Channel 수를 두 배로 늘리면 Parameter도 두 배가 될까? 아래 예제에서 입력과 출력 중 어느 쪽을 바꿨는지 확인해보자.

~~~python
def params(cin, cout, k=3):
    return cin * cout * k * k

for c in (32, 64):
    print(params(c, c), params(c, c * 2))
~~~

Bias가 없는 일반적인 Convolution을 예로 들었다. 입력과 출력이 모두 32일 때는 9,216개, 둘 다 64일 때는 36,864개다. 둘 다 바꾸면 네 배가 된다.

## Depthwise Convolution

입력 Channel마다 3 × 3 필터 하나씩을 사용한 뒤 1 × 1 Convolution으로 섞으면 개수가 달라진다. 32에서 32로 변환할 때는 32 × 9 + 32 × 32 = 1,312개다. 실험 설정을 파일에 저장할 때 Channel 수만 남겨두면 이 차이를 복원할 수 없다. 그룹 수와 사용한 Block까지 같이 남겨두자.

## 연산 순서를 바꿔보면?

~~~python
def separable(cin, cout):
    return 3 * 3 * cin + cin * cout

print(separable(32, 64), separable(64, 32))
~~~

앞은 2,336개이고 뒤는 2,624개이다. 위에서 계산했던 일반 Convolution은 입력과 출력 Channel 수를 뒤집어도 Parameter 수가 같았다. 여기서는 Depthwise 부분의 필터 개수가 입력 Channel에 따라 달라진다.

참고로 Parameter가 몇 배 줄었다고 추론 시간도 그만큼 줄어드는 것은 아니다. 실제 사용할 장비에서 [변환한 모델의 출력](/posts/onnx-compare/)을 먼저 확인하고 같은 입력 크기로 시간을 측정해야 한다.
