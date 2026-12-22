{"title": "MinIO에서 RustFS로 전환할 때 S3 API 동작 확인하기", "date": "2026-12-22", "category": "Systems", "topic": "스토리지", "series": "RustFS 개발기", "order": 1}
## 0. Intro

MinIO를 사용하던 코드를 RustFS에 붙여보려고 한다. 둘 다 S3 API를 지원한다. 그럼 기존에 사용하던 boto3 코드에서 endpoint만 바꿔주면 될까?

간단하게 파일 하나 올리고, 다시 다운로드 해보면 되겠지?

~~~python
keys = ['folder/a b.txt', 'folder/a+b.txt', 'folder/사진.txt']
~~~

첫 번째와 두 번째 파일명이 다르다. 굳이 이렇게 정해놓은 이유는 뒤에서 설명하겠다.

## 1. PUT, GET

사내에서 사용한 파일은 제외하고, 로컬에 RustFS 1.0.7을 띄워서 확인했다. 아래는 미리 테스트용 Bucket을 만들어 놓은 경우이다. 접속 정보는 환경 변수로 받는다.

~~~python
import os
import boto3
from botocore.config import Config

s3 = boto3.client(
    's3', endpoint_url=os.environ['S3_ENDPOINT'],
    region_name='us-east-1',
    config=Config(s3={'addressing_style': 'path'})
)
bucket = 'sample-bucket'
keys = ['folder/a b.txt', 'folder/a+b.txt', 'folder/사진.txt']

for key in keys:
    obj = dict(Bucket=bucket, Key=key)
    data = key.encode()
    s3.put_object(**obj, Body=data)
    result = s3.get_object(**obj)['Body'].read()
    assert result == data
    print(key, len(result))
~~~

~~~text
folder/a b.txt 14
folder/a+b.txt 14
folder/사진.txt 17
~~~

파일 안에는 그냥 파일명을 적어놨다. 모든 파일에 똑같이 hello world를 넣어놓으면 잘못된 파일을 다운로드 해도 테스트가 통과해버린다…

## 2. 파일 목록

테스트한다고 파일을 1,000개씩 만들 필요는 없다. 한 번에 2개씩 가져오도록 설정해보자. 비어 있던 Bucket의 folder/ 아래에 위의 파일만 넣었다.

~~~python
pages = s3.get_paginator('list_objects_v2').paginate(
    Bucket=bucket, Prefix='folder/', PaginationConfig={'PageSize': 2}
)
print([len(p['Contents']) for p in pages])
~~~

실행 결과는 [2, 1]이다. 첫 번째 Response의 Contents만 사용하면 1개가 누락된다.

## 3. 파일명이 왜 저렇게 생겼나?

~~~python
from urllib.parse import unquote_plus

print(unquote_plus('a+b.txt'))
print(unquote_plus('a%2Bb.txt'))
~~~

~~~text
a b.txt
a+b.txt
~~~

이벤트에서 인코딩된 Key를 받는 경우와 SDK에 원래 Key를 넘겨주는 경우를 구분해야 한다. 두 번째 결과에 unquote_plus를 한 번 더 적용해보면 첫 번째 파일을 읽게 된다.

위에서 확인한 건 RustFS의 PUT, GET, 목록 조회까지이다. 기존 MinIO와의 처리 속도 비교는 하지 않았다. 이벤트를 보내는 쪽은 [RustFS의 AMQP 관련 코드](/posts/rustfs-amqp/)를 수정하면서 따로 확인했다.

참고 자료 · [S3 이벤트 메시지 구조](https://docs.aws.amazon.com/AmazonS3/latest/userguide/notification-content-structure.html)

## 4. 같은 Key를 두 번 변환할 때

등록한 파일이 두 개이고 둘 다 읽을 수 있다면 어떤 파일을 잘못 가져와도 오류가 발생하지 않는다. 이번에는 요청이 성공했는지만 확인하지 말고 내용까지 출력해보자.

~~~python
from urllib.parse import unquote_plus
objects = {"a b.txt": "space", "a+b.txt": "plus"}
key = "a%2Bb.txt"
for _ in range(2):
    key = unquote_plus(key)
    print(repr(key), objects[key])
~~~

~~~text
'a+b.txt' plus
'a b.txt' space
~~~

두 번째 호출에서 KeyError가 발생하기를 기대했다면 파일을 하나만 만들어놓고 확인했을 가능성이 있다. 이벤트에 들어 있는 문자열과 SDK에서 사용하는 Key가 다를 때는 어느 지점에서 디코딩했는지 확인해야 한다. 위 코드는 인코딩된 이벤트를 가정한 예제이다.
