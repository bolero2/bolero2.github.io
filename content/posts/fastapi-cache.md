{"title": "FastAPI 크롤링 서비스의 비동기 I/O와 캐시 적용", "date": "2026-12-22", "category": "Dev", "topic": "백엔드/API 설계"}
Crawling 코드를 API로 감쌀 때 일단 함수 앞에 async부터 붙여봤다고 하자. 그 안에서 requests.get()을 그대로 호출했다면 응답을 기다리는 동안 같은 Event Loop에서 다른 일을 할 수 있을까?

~~~python
import asyncio
from time import sleep, perf_counter

async def fetch():
    await asyncio.to_thread(sleep, 0.1)

async def main():
    t = perf_counter()
    await asyncio.gather(fetch(), fetch(), fetch())
    print(round(perf_counter() - t, 2))

asyncio.run(main())
~~~

사이트에 여러 번 요청하는 대신 sleep으로 대신했다. fetch 안의 한 줄을 sleep(0.1)로 바꿔보자. 기다리는 작업 세 개가 순서대로 실행된다. 기존 동기 함수를 유지해야 한다면 위와 같이 별도 Thread로 보낼 수 있다.

## 같은 URL을 세 번 요청하면?

응답을 받은 다음에 Cache에 넣는다고 해도 세 요청이 동시에 빈 Cache를 읽을 수 있다. 같은 URL, 같은 조회 조건이면 진행 중인 작업을 공유하는 방법도 있다. 로그인 여부에 따라 결과가 달라지는 페이지까지 주소 하나만 가지고 공유하면 다른 사용자의 결과가 나올 수 있으니 예제는 공개 페이지로 한정한다.

## FastAPI에서 확인하기

~~~python
import asyncio
from time import sleep
from fastapi import FastAPI

app = FastAPI()

@app.get('/wait')
async def wait():
    await asyncio.to_thread(sleep, 1)
    return {'ok': True}

@app.get('/ping')
async def ping():
    return 'pong'
~~~

위 코드를 main.py에 저장하고 uvicorn main:app --workers 1로 실행한다. /wait에 요청을 보낸 직후 다른 터미널에서 /ping을 호출해보자. 그 다음에는 wait 함수 안에서 직접 sleep(1)을 호출하도록 바꾸고 서버를 재시작한다. 이때 확인하고 싶은 값은 오히려 아무 일도 하지 않는 /ping의 응답 시간이다.
