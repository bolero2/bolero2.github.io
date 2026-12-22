{"title": "Agentic QA 테스트 결과와 실행 증거 검증하기", "date": "2026-12-22", "category": "Agents", "topic": "개발 도구", "series": "Agentic QA 개발기", "order": 2}
[앞의 예제](/posts/agentic-qa-run/)에서 a.png 한 장을 등록했다. 브라우저에서도 파일이 보이고, API를 호출했을 때도 동일한 ID가 나왔다. 그런데 파일을 다운로드하려고 하니 열리지 않는다.

내가 확인하고 싶은 게 목록에 파일명이 나오는지, 아니면 올린 파일을 다시 받아서 사용할 수 있는지에 따라 테스트 결과가 달라진다.

## 1. 어디까지 확인했나?

QA를 진행할 때 브라우저에서 확인한 내용 외에 DB와 Storage에서 확인한 결과도 같이 남기도록 했다. 모든 테스트에서 DB를 열어보는 건 아니다. 예를 들어 버튼 이름이 바뀌었는지 확인하는 데 DB를 볼 필요가 있을까?

아래는 원본 파일을 그대로 내려받는 기능을 예로 들었다.

~~~mermaid
sequenceDiagram
    accTitle: 파일을 올린 후 같은 파일을 다시 받는 과정
    participant B as Browser
    participant A as API
    participant S as Storage
    B->>A: a.png 등록
    A->>S: 원본 저장
    S-->>A: 저장 완료
    A-->>B: 파일 ID
    B->>A: 해당 ID로 다운로드
    A->>S: 원본 읽기
    S-->>A: 파일 내용
    A-->>B: 다운로드 응답
~~~

목록 조회까지만 테스트하면 아래쪽 절반은 실행하지 않아도 된다. 다운로드까지 확인하려면 처음 올린 파일과 다시 받아 온 파일의 내용도 비교해보자.

## 2. 결과 보고서 만들기

테스트가 여러 개일 때 결과를 모아서 PDF로 만들었다. 이때 한 번 더 확인할 게 있다. 결과가 있는 것만 읽어서 보고서를 만들면 실행 도중 중단된 테스트는 어디에 표시될까?

~~~python
cases = ['upload', 'download', 'duplicate', 'cancel']
results = {
    'upload': ('PASS', ['request', 'response']),
    'download': ('FAIL', ['response']),
    'duplicate': ('PASS', []),
}

for case in cases:
    if case not in results:
        print(case, '미실행')
        continue
    status, files = results[case]
    print(case, status if files else '기록 확인 필요')
~~~

~~~text
upload PASS
download FAIL
duplicate 기록 확인 필요
cancel 미실행
~~~

results를 가지고 for문을 돌렸다면 cancel은 보이지도 않는다. 또 duplicate는 PASS라고 적혀 있지만 어떤 응답이 왔는지 확인할 자료가 없다.

예제에서는 List가 비어 있는지만 확인했다. 실제로는 해당 실행에서 생성된 자료인지, 경로에 파일이 있는지, 테스트에서 요구한 내용이 들어 있는지도 확인해야 한다. 이전 실행에서 만들어 놓은 스크린샷이 같은 이름으로 남아 있을 수도 있다.

그래서 최종 결과까지 기록하고 나서 처음에 실행하기로 한 테스트 목록과 비교했다. PDF를 만드는 과정에서 빠진 결과를 새로 추측해서 채우면 나중에 보고서만 가지고는 무슨 일이 있었는지 알 수가 없다.
