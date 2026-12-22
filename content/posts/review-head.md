{"title": "PR 리뷰 자동화와 에이전트 대기 상태 처리", "date": "2026-12-22", "category": "Agents", "topic": "개발 도구", "series": "Agent Project Kit", "order": 3}
PR을 올리고 리뷰에 맞게 코드를 수정했다. 그런데 수정한 부분을 또 수정하라는 코멘트가 달렸다. 코멘트가 달린 시각과 리뷰한 Commit을 같이 확인해보자.

~~~python
head = 'b'
reviews = [('a', 'changes requested'), ('a', 'approved')]
print([state for commit, state in reviews if commit == head])
~~~

결과는 빈 List다. 마지막 리뷰는 Approved이지만 이번에 올린 코드를 보고 승인한 건 아니다.

## 에이전트가 기다릴 때

[Agent Project Kit](https://github.com/bolero2/agent-project-kit)에서는 리뷰하는 역할과 리뷰를 반영하는 역할을 나눴다. 두 작업이 동시에 진행되는 경우를 생각해보면 PR 번호 하나만으로는 부족하다. 다시 조회할 때 HEAD가 바뀌었으면 기존 리뷰가 어느 코드에 달렸는지 먼저 확인한다. 지난 리뷰의 지적 사항을 무시해도 된다는 뜻은 아니다. 반영됐는지와 새 코드의 검토가 끝났는지는 별개로 확인해야 한다.

~~~mermaid
sequenceDiagram
    accTitle: 이전 커밋에 대한 리뷰가 뒤늦게 도착했을 때의 처리
    participant W as 개발 Agent
    participant G as GitHub
    participant R as 리뷰 Agent
    W->>G: a 등록
    R->>G: a 조회
    W->>G: b 등록
    R->>G: a 리뷰 완료
    W->>G: 현재 HEAD와 리뷰 조회
    G-->>W: HEAD는 b, 리뷰 대상은 a
~~~

여기서 기다리는 쪽이 현재 Commit을 조회하지 않고 가장 최근에 도착한 이벤트만 보면 b까지 검토했다고 판단하게 된다. 테스트할 때는 일부러 a의 응답을 늦게 보내보면 된다.
