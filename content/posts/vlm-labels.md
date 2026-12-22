{"title": "Grounding DINO와 VLM을 이용한 이미지 영역 분리 및 분류", "date": "2026-12-22", "category": "ML", "topic": "Computer Vision", "series": "VLM 자동 라벨링 개발기", "order": 1}
## 0. Intro

사진에 자전거가 두 대 있는데 Grounding DINO에서 Bounding Box를 한 개만 가져왔다. Qwen3-VL에 이 이미지를 넣었더니 자전거라고 한다. 그럼 나머지 한 대의 좌표는 어디서 가져와야 할까?

## 1. 검출한 이미지를 VLM에 입력하기

이미지에 있는 물체의 위치를 검출 모델로 가져오고, 각각의 영역을 VLM으로 분류하는 방식으로 진행했다. 어떤 영역을 모델에 보여줄 것인가에 따라 입력을 만드는 부분도 달라졌다.

예를 들어 자전거 바퀴 부분만 검출했다고 하자. 잘라낸 이미지만 보면 바퀴가 꽉 차 있고, 주변을 같이 보여주면 자전거 한 대가 보인다. 반대로 자전거 여러 대가 붙어 있는 사진을 통째로 보여주면 지금 어느 자전거에 대해서 물어본 건지 애매해진다.

그래서 한 영역에 대해서도 아래와 같은 경우를 나눠서 구현했다.

- 검출한 Box만 잘라서 분류한다.
- 같은 Box에 대해 딱 맞게 자른 이미지와 주변이 포함된 이미지를 같이 입력한다.
- 원본 이미지를 사용해서 판정한다.

두 장을 넣는 경우에도 결과는 원래 검출한 Box 하나에 대응한다. 동시에 여러 영역을 분류할 때는 먼저 응답이 온 순서가 검출한 순서와 같다는 보장이 없다. 그래서 분류 결과와 함께 원래의 검출 Index를 돌려줬다.

## 2. 한 Box 안에 물체가 여러 개라면?

~~~mermaid
flowchart TD
    accTitle: 검출한 영역을 분리하는 실험과 분류 후 중복 제거
    A[물체 검출] --> B[후보 영역]
    B --> C{영역 분리 실험 대상인가}
    C -->|아니오| E[기존 영역]
    C -->|예| D{물체가 여러 개인가}
    D -->|아니오| E
    D -->|예| F[영역을 나눠 후보 생성]
    F --> G[후보별 분류]
    E --> G
    G --> H[포함 관계와 중복 확인]
    H --> I[원본 좌표로 결과 비교]
~~~

검출한 Box 하나에 물체가 여러 개 들어가 있으면 아무리 Class를 잘 맞혀도 나머지 물체에는 Label이 없다. 그러면 여러 개가 들어 있다고 판단되는 경우에 Box를 나눠 보면 어떨까?

처음에는 검출 점수가 낮은 것만 확인하는 경우를 두었다. 그런데 물체가 두 개 들어 있어도 굉장히 높은 점수로 검출할 수 있다. 그래서 높은 쪽을 확인하는 경우, 전체를 확인하는 경우도 나눠봤다. 전체를 확인하면 VLM을 호출해야 하는 횟수도 늘어난다.

문제는 하나였던 물체를 두 개로 나눠 버렸을 때이다. 그중 하나가 정답과 잘 겹치고 Class도 맞혔다면 처음에 사용한 평가 방법으로는 여전히 정답이다. 나머지 Box는?


### 2.1. VLM에는 뭐라고 물어볼까?

자전거가 2대인지 3대인지 정확한 숫자를 알아야 할까? 여기서 필요한 건 검출 모델을 한 번 더 실행할지 여부이다. 그래서 잘라낸 이미지 한 장과 검출한 물체의 이름을 같이 보내고 두 가지 중 하나로 답하도록 했다. 아래는 자전거 예제에 맞춰 다시 작성한 프롬프트이다.

~~~text
Look at the cropped image. Does it contain one bicycle or multiple bicycles?
Count the bicycles, not their individual parts.
Reply with exactly one word: one or multiple.
~~~

그럼 응답에서 multiple이라는 단어를 찾으면 되지 않을까? 실제로 응답을 소문자로 변경하고 이 단어가 포함되어 있으면 다시 검출하도록 했다. 응답이 없거나 호출에 실패하면 원래 Box를 유지했다.

~~~python
for answer in [" MULTIPLE ", "one", "one, not multiple", ""]:
    word = answer.strip().lower()
    original = "multiple" in word
    strict = word == "multiple" if word in {"one", "multiple"} else None
    print(repr(answer), original, strict)
~~~

~~~text
' MULTIPLE ' True True
'one' False False
'one, not multiple' True None
'' False None
~~~

세 번째는 한 대라는 의미로 작성한 문장인데도 다시 검출한다. 마지막 응답은 한 대라고 답한 적이 없는데 한 대라고 답했을 때와 같은 처리를 한다.

오른쪽은 허용한 단어만 비교하도록 바꿔본 결과이다. None이면 일단 기존 Box를 그대로 사용하더라도 나중에 평가할 때는 정상적으로 한 대라고 응답한 경우와 구분할 수 있다. 위 네 가지 응답은 파싱하는 부분을 확인하기 위해 직접 만든 값이다.

## 3. 다시 검출한 좌표를 원본에 표시하기

재검출할 때는 원래 Box보다 조금 넓게 잘라서 입력했다. 그런데 왼쪽 끝에 있는 물체라면 왼쪽으로 더 잘라낼 영역이 없을 수도 있다. 원본 이미지의 크기를 320 × 200이라고 하고 Box를 하나 그려보자.

~~~python
width, height = 320, 200
x1, y1, x2, y2 = 6, 50, 106, 130
pad = int(.2 * max(x2 - x1, y2 - y1))
crop = (max(0, x1-pad), max(0, y1-pad),
        min(width, x2+pad), min(height, y2+pad))
print(crop)

def restore(box, origin):
    x, y = origin
    a, b, c, d = box
    return a+x, b+y, c+x, d+y

for box in [(6, 20, 46, 99), (51, 21, 106, 100)]:
    print(restore(box, (x1-pad, y1-pad)), restore(box, crop[:2]))
~~~

~~~text
(0, 30, 126, 150)
(-8, 50, 32, 129) (6, 50, 46, 129)
(37, 51, 92, 130) (51, 51, 106, 130)
~~~

왼쪽으로 20 pixel을 더 가져오고 싶었는데 실제로 추가된 건 6 pixel이다. 첫 번째 계산대로라면 두 번째 자전거도 왼쪽으로 14 pixel 밀린다. 음수인 좌표만 0으로 변경해도 두 번째 자전거는 여전히 틀린 위치에 그려진다.

실제 구현에서는 잘라낸 이미지의 시작 좌표를 더하고, 재검출 결과가 한 개 이하라면 원래 검출 결과를 유지했다. 위에서는 여백 비율과 Box 좌표를 임의로 지정했다.

## 4. 영상을 입력할 때

영상은 [전체 Frame 중 어느 시각을 선택했는지](/posts/fps-sampling/)도 필요하다. 같은 파일명에 결과를 계속 저장하면 마지막에 본 장면만 남는다.

~~~python
frames = [(0, 'empty'), (30, 'car'), (60, 'empty')]
result = {('clip.mp4', frame): label for frame, label in frames}
print(result['clip.mp4', 30])
~~~

위 예제는 한 Frame의 대표 판정만 저장했다. 출력은 car이다. 물체별로 결과를 저장한다면 같은 Frame에서도 여러 Box가 나오므로 Frame마다 목록을 두거나 검출 Index까지 필요하다.

### 원본 위치에 다시 그리기

잘라낸 영역의 좌측 상단이 (100, 50)이고 크기가 200 × 100이다. 모델에 입력하기 위해 400 × 200으로 바꾼 후에 좌표 (20, 40)을 얻었다.

~~~python
origin = (100, 50)
crop = (200, 100)
model_input = (400, 200)
point = (20, 40)
print(tuple(offset + v * w / size
            for offset, v, w, size in zip(origin, point, crop, model_input)))
~~~

출력은 (110.0, 70.0)이다. Padding을 넣었다면 그 부분을 먼저 빼야 한다. 평가하기 전에 원본 Frame에 정답과 예측 Box를 다른 색으로 그려보자. 모든 Box가 똑같은 방향으로 밀려 있다면 Prompt를 바꾸기 전에 좌표부터 확인해보는 게 좋다.

[다음 글에서는 한 물체에서 Box가 두 개 나왔을 때 점수가 어떻게 달라지는지 계산해보자.](/posts/vlm-evaluation/)
