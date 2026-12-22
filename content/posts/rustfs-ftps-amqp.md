{"title": "RustFS의 FTPS 대용량 업로드와 AMQP 이벤트 처리 개선", "date": "2026-12-22", "category": "Systems", "topic": "스토리지", "series": "RustFS 개발기", "order": 2}
## 0. Intro

RustFS에 PR을 2개 올렸다. 한 쪽에서는 FTPS로 파일을 전송할 때 메모리를 얼마나 사용하는지 확인했고, 다른 쪽에서는 전송이 끝난 후 AMQP로 전달받은 메시지를 열어봤다.

## 1. FTPS

파일 하나를 전부 읽고, 읽은 내용을 Object Storage에 저장한다고 해보자.

~~~rust
let mut data = Vec::new();
reader.read_to_end(&mut data).await?;
~~~

파일 사이즈가 10GB라면? 파일 하나 올리겠다고 메모리에 10GB를 들고 있어야 한다. 이걸 여러 명이 동시에 업로드한다면…?

그래서 일정 크기만큼 읽어서 Multipart Upload를 하도록 수정했다. 여기까지는 별 문제가 없는데, 16MB씩 읽기로 했을 때 딱 16MB짜리 파일을 업로드하면 어떻게 될까?

## 2. read_part

구현한 코드에서 읽는 부분만 간단하게 적어보면 아래와 같다.

~~~rust
const PART_SIZE: usize = 16 * 1024 * 1024;

let mut part = Vec::with_capacity(PART_SIZE);
reader.take(PART_SIZE as u64).read_to_end(&mut part).await?;
~~~

Tokio의 AsyncReadExt를 사용했다. read()를 한 번 호출했을 때 16MiB보다 적게 읽혔다고 해서 파일의 끝이라고 볼 수는 없다. 위에서는 읽을 수 있는 길이를 제한한 뒤, 그 범위 안에서 끝까지 읽는다.

| 파일 크기 | 처음 읽은 크기 | 처리 |
| --- | --- | --- |
| 16MiB - 1 byte | 16MiB - 1 byte | 단일 업로드 |
| 16MiB | 16MiB | Part 1개를 올리고 다음 읽기에서 EOF 확인 |
| 16MiB + 1 byte | 16MiB | 마지막 1 byte까지 Part 2개 업로드 |

~~~mermaid
sequenceDiagram
    accTitle: 16 MiB보다 한 바이트 큰 파일의 멀티파트 업로드
    participant C as FTPS Client
    participant R as RustFS
    participant S as Storage
    C->>R: 첫 16 MiB
    R->>S: Multipart 시작
    R->>S: Part 1 전송
    S-->>R: ETag 1
    C->>R: 나머지 1 byte
    R->>S: Part 2 전송
    S-->>R: ETag 2
    R->>S: Complete
    S-->>R: 저장 완료
~~~

중간에 에러가 발생하면 아직 완료하지 않은 Multipart Upload를 Abort해야 한다. 단, 프로세스 자체가 죽어버리면 정리하는 코드가 실행되지 않을 수 있다. 저장소의 미완료 업로드 정리 설정도 같이 확인하는 게 좋다.

[PR #8064에서 수정한 코드와 테스트](https://github.com/rustfs/rustfs/pull/8064/files)

## 3. AMQP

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

참고로 위 두 가지는 각각 다른 PR로 병합됐다. [S3 API를 확인한 글](/posts/rustfs-s3/)에 사용한 버전에 이 수정 사항이 모두 포함되어 있다는 의미는 아니다.
