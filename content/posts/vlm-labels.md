{"title": "VLM 기반 이미지·영상 자동 라벨링 파이프라인 구현", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision/평가"}
이미지 한 장과 10초짜리 영상 하나를 VLM에 입력한다고 하자. 결과를 파일명과 Caption으로만 저장하면 영상의 몇 초에서 나온 설명인지 알 수 없다.

~~~python
frames = [(0, 'empty'), (30, 'car'), (60, 'empty')]
result = {('clip.mp4', frame): label for frame, label in frames}
print(result['clip.mp4', 30])
~~~

모델을 매번 실행하는 대신 응답을 이렇게 만들어두고, 프레임 30의 결과를 선택했을 때 car가 표시되는지 먼저 확인할 수 있다. 같은 파일명으로 세 번 저장했으면 마지막 empty만 남았을 것이다.

## Crop한 이미지를 썼을 때

원본의 (100, 50)부터 잘라낸 이미지에서 객체의 좌측 상단이 (10, 20)이라면 원본에서는 (110, 70)이다. 중간에 Resize까지 했다면 크기를 원래대로 돌려놓고 시작점을 더한다. 라벨링 결과를 원본 위에 그려보면 이 과정을 한 번 더 적용한 경우도 금방 확인할 수 있다.

## 원본으로 다시 그려보기

~~~python
origin = (100, 50)
crop = (200, 100)
model_input = (400, 200)
point = (20, 40)
print(tuple(offset + v * w / size
            for offset, v, w, size in zip(origin, point, crop, model_input)))
~~~

출력은 (110.0, 70.0)이다. 위의 예제에서는 가로 세로를 각각 두 배로 늘렸다. 비율을 유지하면서 Padding을 넣은 경우라면 좌표에서 Padding부터 빼야 한다. 이 부분은 모델을 호출하지 않아도 확인할 수 있다.
