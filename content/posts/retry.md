{"title": "API 타임아웃 후 재시도 시 멱등성 키로 중복 저장 방지", "date": "2026-12-21", "category": "Dev", "topic": "백엔드", "series": "파일 업로드 개발기", "order": 1}
## 0. Intro

requests로 cat.jpg 한 장을 업로드하는 코드이다. 서버에서 5초 동안 응답이 없으면 아래 코드는 어떻게 될까?

~~~python
with open('cat.jpg', 'rb') as f:
    requests.post(url, files={'file': f}, timeout=5)
~~~

ReadTimeout이 발생했다. 그럼 cat.jpg는 서버에 올라갔을까?

이게 좀 애매하다. 서버에서 이미지 저장까지 다 해놓고, Response를 늦게 줬을 수도 있다. 이 상태에서 위의 코드를 한 번 더 실행하면 어떻게 될까?

## 1. 간단하게 구현해보기

실제로 이미지를 업로드하는 부분은 생략하고, 파일명을 list에 추가하는 것으로 대체하도록 하자. 첫 번째 요청에서만 저장 후에 Timeout이 발생한다고 가정하였다.

~~~python
files = []

def upload(filename):
    files.append(filename)
    if len(files) == 1:
        raise TimeoutError
    return len(files)

try:
    upload('cat.jpg')
except TimeoutError:
    upload('cat.jpg')

print(files)
~~~

~~~text
['cat.jpg', 'cat.jpg']
~~~

cat.jpg가 2개 들어갔다. 그럼, if filename in files 를 추가하면 되지 않을까?

이렇게 해버리면 오늘 찍은 고양이 사진도 cat.jpg이고, 어제 찍은 고양이 사진도 cat.jpg인 경우에는 둘 중 하나만 저장된다.

## 2. Idempotency Key

여기서 구별하고 싶은 것은 **같은 파일명인지**가 아니고, **아까 보낸 요청을 다시 보낸 것인지**이다.

~~~python
from uuid import uuid4

files = []
result = {}

def upload(filename, key):
    if key in result:
        return result[key]

    files.append(filename)
    result[key] = len(files)
    if len(files) == 1:
        raise TimeoutError
    return result[key]

key = uuid4()
try:
    upload('cat.jpg', key)
except TimeoutError:
    print(upload('cat.jpg', key))

print(files)
print(upload('cat.jpg', uuid4()))
print(files)
~~~

~~~text
1
['cat.jpg']
2
['cat.jpg', 'cat.jpg']
~~~

한 가지 주의할 점은 uuid4()의 위치이다. try, except 안에서 각각 uuid4()를 호출해버리면 매번 다른 값이 들어간다. 그럼 열심히 result에 저장해놓은 의미가 없다…

## 3. 만약에 동시에 요청이 들어오면?

위의 코드는 순서대로 실행했을 때의 예제이다. 두 요청이 동시에 if key in result 부분을 통과하면 둘 다 append할 수 있다.

실제로 DB에 저장한다면 사용자와 요청 Key의 조합에 Unique 제약 조건을 걸고, 해당 Key를 등록하는 것과 결과를 저장하는 것을 하나의 Transaction으로 처리할 수 있다. 별도의 Storage에 파일까지 올려야 한다면, 파일 업로드 도중에 중단된 경우도 따로 생각해봐야 한다.

참고로 같은 Key에 다른 파일을 보내는 경우까지 위의 코드로 확인해보면, 먼저 업로드한 파일의 번호가 그대로 나온다. 이 경우에는 이전 요청의 내용과 비교하여 잘못된 요청으로 처리하는 게 좋겠다.


## 4. 같은 Key로 다른 파일을 보내보자

위에서 마지막으로 사용한 Key를 그대로 두고 파일 내용만 바꿔보자. 이번에는 DB에 어떤 값을 남겨야 하는지 확인하기 위해 파일 내용 대신 짧은 문자열을 사용했다. 아래 SQL은 PGlite에서 임시 테이블로 실행했다. 각 출력은 SELECT 결과를 순서대로 표시했다.
~~~sql
CREATE TEMP TABLE receipts (
  owner_id int, request_id text, payload text, file_id int,
  PRIMARY KEY (owner_id, request_id)
);
INSERT INTO receipts VALUES (1,'a','cat',7);
INSERT INTO receipts VALUES (1,'a','dog',8) ON CONFLICT DO NOTHING;
INSERT INTO receipts VALUES (2,'a','dog',9) ON CONFLICT DO NOTHING;
WITH retries(owner_id, request_id, body) AS (
  VALUES (1,'a','cat'), (1,'a','dog'), (2,'a','dog')
)
SELECT owner_id, body,
       CASE WHEN body=payload THEN file_id::text ELSE 'conflict' END AS result
FROM retries JOIN receipts USING (owner_id, request_id)
ORDER BY owner_id, body;
~~~

~~~text
1 | cat | 7
1 | dog | conflict
2 | dog | 9
~~~

두 번째 요청에서 파일 번호 7이 반환되면 사용자는 dog를 등록하고 cat을 돌려받는다. 반대로 세 번째 요청은 다른 사용자가 우연히 같은 Key를 만든 경우이다. 여기서는 9를 돌려줘야 한다.

ON CONFLICT DO NOTHING은 새 행을 추가하지 않을 뿐이다. 기존 요청과 동일한지, 따라서 어느 값을 돌려줄지까지 결정해주지는 않는다. 실제 파일은 이름만 같아도 내용이 다를 수 있으므로 요청을 비교할 때 파일 내용과 처리 옵션도 고려해야 한다.
