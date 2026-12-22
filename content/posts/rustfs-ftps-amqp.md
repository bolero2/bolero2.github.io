{"title": "RustFS FTPS 대용량 업로드의 Multipart 처리", "date": "2026-12-22", "category": "Systems", "topic": "스토리지", "series": "RustFS 개발기", "order": 2}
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


## 3. 4 byte씩 읽으면 항상 4 byte가 들어올까?

네트워크에서 한 번에 읽히는 크기를 임의로 바꿔보기 위해 Python으로 2 byte씩만 읽히는 파일을 만들었다. Part 크기는 4 byte로 줄였다.

~~~python
from io import BytesIO

class Reader(BytesIO):
    def read(self, n):
        return super().read(min(n, 2))

def read_part(reader):
    data = bytearray()
    while len(data) < 4:
        chunk = reader.read(4 - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)

for raw in (b"abc", b"abcd", b"abcde"):
    reader = Reader(raw)
    print(Reader(raw).read(4), list(iter(lambda: read_part(reader), b"")))
~~~

~~~text
b'ab' [b'abc']
b'ab' [b'abcd']
b'ab' [b'abcd', b'e']
~~~

세 파일 모두 처음 read한 내용은 ab이다. 방금 읽은 길이가 4보다 작다고 바로 종료했으면 c부터는 저장되지 않는다. 정확히 4 byte인 경우에는 다음 호출에서 빈 값을 받아야 끝인지 알 수 있다. 빈 값을 마지막 Part로 한 번 더 전송하지 않는 것도 같이 확인할 수 있다.

[업로드 후 AMQP로 전달되는 Event 형식도 확인해보자.](/posts/rustfs-amqp/)
