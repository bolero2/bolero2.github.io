{"title": "RustFS AMQP 알림의 S3 Event 직렬화와 큐 저장 테스트", "date": "2026-12-22", "category": "Systems", "topic": "스토리지", "series": "RustFS 개발기", "order": 3}
## 1. AMQP 메시지에서 Bucket 이름 가져오기


S3 Event에서 Bucket 이름을 가져오려고 한다.

~~~python
record = message['Records'][0]
print(record['s3']['bucket']['name'])
~~~

수정 전 코드에서 Records[0]을 보면 한 단계가 더 있었다. 필요한 부분만 남겨보면 이런 형태이다.

~~~json
{"Records": [{"data": {"s3": {"bucket": {"name": "sample"}}}}]}
~~~

받는 쪽에서 data를 한 번 더 들어가면 간단하게 해결은 된다. 그럼 기존에 S3 Event를 처리하던 코드를 RustFS 때문에 바꿔야 한다.

AMQP 메시지를 만들 때 내부에서 사용하는 구조체 전체를 넣고 있었다. 그래서 그 안에 있는 Event를 Records에 바로 넣도록 수정했다. 테스트에서도 단순히 메시지가 왔다는 것까지 확인하면 어느 쪽이든 통과한다. Records의 첫 번째 값과 원래 Event가 같은지 비교하도록 했다.

[PR #8066에서 수정한 코드와 테스트](https://github.com/rustfs/rustfs/pull/8066/files)

참고로 [FTPS 수정](/posts/rustfs-ftps-amqp/)과 AMQP 수정은 각각 다른 PR로 병합됐다. [S3 API를 확인한 글](/posts/rustfs-s3/)에 사용한 버전에 이 수정 사항이 모두 포함되어 있다는 의미는 아니다.

## 2. 메시지를 저장했다가 다시 읽어보자

그럼 다시 전송하기 위해 큐에 저장한 메시지도 같은 모양일까? 저장할 때 필요한 정보까지 Consumer에게 전달되면 처음과 같은 문제가 발생한다. Python에서 두 경우를 만들어봤다.

~~~python
import json

event = {"s3": {"bucket": {"name": "sample"}}}
queued = {"data": event, "queued_at": 101}
for item in (queued, queued["data"]):
    body = json.dumps({"Records": [item]})
    row = json.loads(body)["Records"][0]
    print(row == event, row.get("s3", {}).get("bucket", {}).get("name"))
~~~

~~~text
False None
True sample
~~~

두 메시지 모두 JSON으로 읽을 수 있고 Records의 길이도 1이다. 두 번째 경우에만 처음에 작성했던 코드로 Bucket 이름을 가져올 수 있다.

## 3. 테스트를 두 번 실행했을 때 결과가 달라지는 경우

[큐에 저장하는 테스트를 수정한 부분](https://github.com/rustfs/rustfs/pull/8066/files)을 보면 시각을 비교하는 부분이 있다. 저장된 Object와 예상하는 Object를 별도로 생성하면서 각각 현재 시각을 밀리초 단위로 구했다면 똑같이 나올까?

~~~python
before, after = 100, 102
expected = 100
for saved in [99, 100, 101, 102, 103]:
    print(saved, saved == expected, before <= saved <= after)
~~~

~~~text
99 False False
100 True True
101 False True
102 False True
103 False False
~~~

101에 저장했으면 정상인데도 100과 비교하면 실패한다. 그렇다고 시각을 비교하는 부분을 빼버리면 99에 저장한 예전 값이 남아 있어도 알 수 없다. 실제 테스트에서는 저장 전후 시각을 구하고 그 사이에 들어오는지 확인했다. Bucket, Object 이름, Payload 길이 등은 각각 같은 값인지 비교했다. 위 숫자는 경계에 걸리는 경우를 확인하기 위해 직접 넣은 값이다.
