{"title": "Agentic QA에서 테스트 환경과 실행 조건 분리하기", "date": "2026-12-22", "category": "Agents", "topic": "개발 도구", "series": "Agentic QA 개발기", "order": 1}
## 0. Intro

Claude Code에 Test Case가 작성된 Excel 파일을 주고 Playwright MCP로 QA를 진행했다. QA가 끝난 뒤에는 각 항목별로 PASS, FAIL 등을 작성하고, 왜 그렇게 판단했는지 확인할 수 있도록 스크린샷과 API 호출 결과도 같이 남기도록 했다.

QA가 끝났다. 보고서에는 정상적으로 조회됐다고 적혀 있다. 스크린샷을 열어보니 실제로 해당 화면이 보이고, 저장해 놓은 API의 Response도 정상이다.

그럼 이번에는 내가 QA한 결과를 다시 확인해보자.

목록에서 하나를 선택하고 상세 화면에 들어가는 Test Case였다. 그런데 저장된 Request를 열어보니 목록을 조회하는 API만 있었다. **상세 화면에 들어갔는데 상세 조회 API는 어디 갔지?**

Playwright가 남긴 Network 기록을 열어봤다. 호출했다. Agent가 별도로 정리해 놓은 파일에만 없었다.

이 글은 사내에서 개발한 제품에 대해 Agentic QA를 진행하면서 작성한 실행 도구와 QA 결과를 다시 검토한 기록이다. 제품과 관련된 내용은 예제로 바꿨다.

## 1. Agent가 테스트한 결과를 다시 테스트하기

처음에 궁금했던 건 Agent가 정말 해당 기능을 실행해보고 PASS라고 했는지였다. 그래서 Playwright의 원본 기록을 가지고 Agent가 보고서에 작성한 내용을 따라가 봤다.

그런데 두 가지가 달랐다.

- Agent가 정상이라고 한 내용을 원본에서 확인할 수 있는가?
- 원본에서 확인할 수 있는 내용이 Agent가 제출한 자료에 모두 있는가?

위 예제에서 목록 조회가 정상이라는 건 확인할 수 있다. 하지만 상세 화면에 들어갔을 때 어떤 ID로 조회했는지, 화면을 이동하는 도중 같은 API를 몇 번 호출했는지는 보고서에 첨부한 파일만 가지고 알 수 없었다.

스크린샷도 마찬가지였다. 다른 Test Case에 들어 있는 두 이미지의 파일 내용을 비교해봤더니 완전히 동일한 경우가 있었다. 한 화면에서 두 가지를 동시에 확인할 수도 있으니 이미지가 같다고 테스트를 안 했다고 할 수는 없다. 그런데 두 번째 Test Case를 처음부터 다시 수행한 것인지, 앞에서 사용한 이미지를 가지고 설명한 건지 구분할 방법도 없었다.

### 1.1. 호출한 API 목록 비교하기

아래는 실제로 대조했던 방법을 간단하게 작성한 것이다. 정적 파일은 제외하고 비교할 API의 범위를 먼저 정했다. 설명을 위해 요청의 순서와 URL은 임의로 만들었다.

~~~python
from collections import Counter

trace = [
    ('GET', '/photos'),
    ('GET', '/photos/7'),
    ('GET', '/photos/7/labels'),
    ('GET', '/photos'),
]
saved = [
    ('GET', '/photos'),
    ('GET', '/photos/7'),
    ('GET', '/photos/7/labels'),
]

print(set(trace) - set(saved))
print(Counter(trace) - Counter(saved))
~~~

~~~text
set()
Counter({('GET', '/photos'): 1})
~~~

처음 목록에 진입했을 때 한 번, 상세 화면에서 다시 목록으로 돌아왔을 때 한 번 호출했다. set으로 비교하면 두 번째 호출이 빠져 있어도 전부 저장한 것으로 나온다.

그렇다고 Counter로 비교하면 될까? 이번에는 첫 번째 요청의 결과를 두 번 저장해보자. 개수까지 일치한다.

그래서 호출 한 건을 기준으로 기록을 남기고, 어느 동작에서 발생한 요청인지 연결해서 확인하도록 했다. 화면도 클릭 전인지 후인지, 어떤 주소에서 언제 어느 크기로 캡처했는지 같이 남기도록 했다. 이미지 파일의 Hash는 두 이미지가 동일한지 확인할 때는 쓸 수 있지만 클릭한 시각까지 알려주지는 않는다.

### 1.2. 그런데 원본에 요청이 하나도 없다?

이 글을 작성하면서 위의 요청 네 개를 로컬에서 직접 발생시켜 봤다. 당시의 QA 환경과는 별개로 Python Playwright 1.66.1과 Chrome을 사용했다.

처음에 tracing.start()를 실행하고, 요청을 보내고, tracing.stop()으로 저장한 파일을 열었다. trace.network 파일은 있다. 그런데 크기가 **0 byte**이다.

그래서 요청은 그대로 두고 snapshots 옵션만 바꿔서 다시 실행해봤다.

~~~python
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit
from zipfile import ZipFile
from playwright.sync_api import sync_playwright

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(b'OK')

urls = ['/photos', '/photos/7', '/photos/7/labels', '/photos']

with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server, TemporaryDirectory() as tmp:
    Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome')
        for snapshots in (False, True):
            ctx = browser.new_context()
            page = ctx.new_page()
            page.goto(f'http://127.0.0.1:{server.server_port}/demo')
            ctx.tracing.start(snapshots=snapshots)
            for url in urls:
                assert page.evaluate('async u => (await fetch(u)).text()', url) == 'OK'
            path = Path(tmp) / 'demo.zip'
            ctx.tracing.stop(path=path)
            ctx.close()

            with ZipFile(path) as z:
                log = z.read('trace.network')
            calls = []
            for line in log.splitlines():
                req = json.loads(line)['snapshot']['request']
                route = urlsplit(req['url']).path
                if route.startswith('/photos'):
                    calls.append(route)
            print(snapshots, calls)
        browser.close()
    server.shutdown()
~~~

~~~text
False []
True ['/photos', '/photos/7', '/photos/7/labels', '/photos']
~~~

두 경우에 모두 서버에는 요청이 들어왔고 브라우저에서도 OK를 받았다. Trace를 시작했다는 것과 나중에 내가 확인하려는 내용이 그 안에 기록됐다는 건 달랐다.

위 코드는 내가 사용한 버전의 Trace 내부 파일을 직접 열어본 것이다. 처음에 사내에서 확인한 누락은 이 예제와도 다르다. 그때는 원본에는 호출이 있었고, Agent가 정리한 자료에서 빠졌다. 그래서 다시 실행한다면 일단 작은 테스트 하나를 끝낸 뒤 원본에 요청이 남는지 확인하고, 그 다음에 원본과 별도로 저장한 요청을 비교하는 편이 좋겠다.

## 2. 실행하기 전에 정해 놓아야 할 것들

QA할 때마다 Agent가 테스트 목록을 다시 만들고, 결과를 저장할 폴더를 정하고, 결과 JSON의 형식까지 만들면 문제가 생긴다.

예를 들어 Excel에 있는 항목 중 실행하기 어려운 항목을 빼고 테스트 목록을 작성했다고 하자. 그 목록을 기준으로 테스트를 전부 수행하면 수행률이 100%가 된다. 위에서 Request를 빠뜨렸던 것과 똑같다. 비교할 대상도 QA를 수행한 쪽에서 만들었다.

그래서 실행 단위를 Run으로 정하고, 실행할 때 사용할 Test Case와 결과물의 형식을 미리 준비했다.

~~~mermaid
flowchart TD
    accTitle: QA 실행 전 준비 과정과 실행 후 검증에 사용하는 자료
    A[테스트 시트와 실행 조건] --> B{사전 점검}
    B -->|준비됨| C[Run 생성]
    B -->|미충족| D[실행 모드에 따라 보류 또는 종료]
    C --> E[입력 자료와 검증 도구 사본 보관]
    C --> F[Run 전용 Playwright MCP 설정]
    F --> G[새 세션에서 QA 실행]
    E --> G
    G --> H[항목별 결과와 원본 기록]
    E --> I[예정 목록과 결과 대조]
    H --> I
~~~

Run을 생성할 때 사용한 지시문, 테스트 목록, 보고서 양식, JSON Schema, 결과를 기록하는 프로그램도 같이 보관한다. 나중에 검증 프로그램을 수정한 뒤 이전 Run을 다시 열었을 때, 당시에는 어떤 기준으로 통과했는지 확인하기 위해서이다.

처음에는 실행 환경과 관련해서도 몇 가지 문제가 있었다.

### 2.1. 설정 파일을 만들었는데 적용이 안 됐다

Playwright MCP는 Agent가 세션을 시작할 때 같이 실행된다. 이미 실행 중인 세션에서 이번 QA에 사용할 설정 파일을 만들어 놓으면, 지금 실행 중인 Playwright는 어디에 파일을 저장할까?

실제로 Run별로 설정하려던 값 대신 전역 설정을 사용해서 사전 확인을 통과하지 못한 경우가 있었다. 그래서 실행 순서를 바꿨다.

1. 테스트 대상과 필요한 입력 파일이 준비돼 있는지 먼저 확인한다.
2. 이번 Run의 작업 경로를 정하고, 그 경로를 사용하는 MCP 설정과 실행 지시문을 만든다.
3. 생성한 설정으로 새 세션을 시작한다.
4. 세션 안에서 실제로 사용할 수 있는 도구와 산출물이 저장되는 위치를 다시 확인한다.

사전 점검을 실행 프로그램에서 분리한 이유도 있다. 실행을 시작한 뒤에 준비가 안 됐다는 걸 알면 이미 해당 Run의 폴더와 임시 설정이 만들어져 있었다. 준비됐는지만 궁금한데 실행 이력이 하나씩 생긴다. 그래서 파일을 생성하거나 지우지 않고 확인만 하는 단계가 먼저 있다.

### 2.2. 어제는 되던 테스트가 왜 안 되지?

이미지를 등록하고 영상도 등록해보라는 내용이 지시문에 있었다. 내가 사용하던 작업 폴더에는 이미지와 영상, 등록에 사용하는 프로그램이 전부 있었다. 저장소만 새로 받은 사람에게는 없었다.

이 부분은 지시문을 더 자세히 작성해도 해결되지 않는다. 테스트용 이미지와 짧은 영상, 등록 예제를 저장소에 포함시켰다. 화면에서 어떤 파일을 선택했는지 구분할 수 있도록 테스트 자료의 색상이나 모양도 서로 다르게 했다.

### 2.3. 새벽에 질문을 하면 누가 답을 해주나?

옆에서 QA하는 걸 보고 있을 때는 필요한 값이 없으면 나한테 물어보면 된다. 자기 전에 실행해 놓고 다음 날 결과를 보려고 했는데 첫 번째 질문에서 멈춰 있으면?

그래서 사용자가 있는 경우와 무인 실행을 구분했다. 전자는 해당 단계에서 보류하고 후자는 무슨 준비가 안 됐는지 남기고 종료한다. 실행 방식을 지정하지 않은 경우에도 임의로 선택하지 않는다.

여기서 조금 애매했던 게 실행 기록이다. 아직 Run의 상태 파일을 생성하는 단계까지 가지도 못했는데 종료하면서 그 파일을 만들어야 할까? 이때는 어디에서 시작하지 못했는지만 별도로 기록한다. 실행하지 않은 과정의 값을 나중에 만들어서 채워 넣을 필요가 없다.

## 3. 하나의 시트를 여러 번에 나눠 실행하기

하나의 Excel 파일에 들어 있는 Test Case를 기능별로 나눠서 실행했다. 한 세션에서 계속 진행하면 앞에서 어떤 파일을 만들었는지, 어느 부분까지 확인했는지 대화 기록을 다시 읽어야 한다. 도중에 끊겼을 때도 처음부터 다시 실행하기 곤란하다. 이미 등록해 놓은 데이터가 있기 때문이다.

그래서 Run별로 결과를 보관하고, Run 안에서도 일정 개수씩 실행하면서 중간에 Backend가 정상인지 확인했다. 이때 같은 테스트를 다시 실행했는데 이전과 다른 판정이 나온 경우도 있었다. 화면에서 한 번 저장한 것으로 최종 상태까지 변경됐다고 판단할 수 있느냐에 관한 테스트였다.

같은 지시문으로 다시 실행하면 같은 화면을 같은 순서로 클릭할 거라고 기대하기 어렵다. 일단 두 번의 실행에서 각각 어느 상태를 확인하고 판정했는지 비교할 수 있어야 했다.

그럼 이번에는 실제로 버튼을 하나 클릭한 뒤 **브라우저에서 보이지 않는 곳에서는 무슨 일이 일어났는지** 확인해보자.

[다음 글에서 계속](/posts/agentic-qa-evidence/)
