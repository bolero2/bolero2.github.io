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

## 리뷰를 기다리는 Agent를 늦게 실행했다면?

Agent Project Kit에서 리뷰를 작성하는 쪽과 리뷰에 대응하는 쪽을 나누고 나서, 언제부터 기다려야 하는지도 문제가 됐다.

~~~text
10:00  PR 생성
10:01  리뷰 등록
10:02  리뷰에 대응하는 Agent 실행
~~~

10시 2분에 현재까지 등록된 리뷰의 개수를 저장하고 그 값이 증가할 때까지 기다리면 어떻게 될까? 리뷰는 이미 끝났다. 다음 리뷰가 올라올 이유도 없다.

그래서 처음 실행했을 때 이전에 처리하지 않은 리뷰가 있는지부터 확인한다. 이후에는 새로 올라온 항목이 있는지 확인하는 과정과 그중 어떤 것을 이번 라운드에서 처리할지 구분한다.

예를 들어 코드의 특정 줄에 달린 의견과 PR 전체에 달린 의견은 조회하는 곳이 다르다. 한 종류만 확인하면 리뷰어가 답을 달았는데 계속 대기할 수도 있다. 또한 사람이 의견을 하나 달았다고 자동 리뷰가 끝났다고 판단하면 안 된다.

## 리뷰어가 두 명인 경우

~~~python
head = 'b'
expected = {'reviewer-1', 'reviewer-2'}
reviews = [
    ('reviewer-1', 'a', 'approved'),
    ('reviewer-2', 'b', 'approved'),
    ('author', 'b', 'commented'),
]
seen = {who for who, commit, state in reviews
        if commit == head and who in expected}
print(sorted(expected - seen))
~~~

reviewer-1의 승인은 a에 해당한다. b에 새로운 리뷰가 달리거나 기다리기로 한 시간이 지날 때까지는 reviewer-1이 b에 대해 어떻게 생각하는지 모른다.

실제로는 먼저 도착한 리뷰에 바로 대응해서 새 Commit을 올리면 두 번째 리뷰어는 아직 이전 Commit을 보고 있을 수 있다. 그래서 동일한 Commit에 대해 지정한 리뷰어의 의견을 모아서 한 번에 대응하도록 했다. 대기 시간이 지났을 때는 도착하지 않은 리뷰어를 기록하고 먼저 받은 내용부터 처리한다.

그런데 PR에 충돌이 생겨서 리뷰 자체가 실행되지 않는 경우도 있다. 이 경우에는 아무리 기다려도 답이 오지 않는다. 충돌이나 CI 실패, 리뷰를 실행하는 Workflow의 실패 여부도 같이 확인하도록 했다.

## 수정할 내용이 없는 것과 승인된 것은 다르다

사용하는 리뷰 도구에 따라서는 처음부터 Approve를 해주지 않는 경우가 있다. 이때 Agent에게 승인될 때까지 반복하라고 해두면 끝나지 않는다.

그래서 외부 리뷰 도구를 사용하는 경우에는 어떤 근거로 반복을 종료했는지를 남기도록 했다. 이미 답변한 동일한 지적이 반복되어 작업을 멈춘 것, 리뷰어가 승인한 것, GitHub에서 충돌 없이 Merge할 수 있는 것은 각각 다른 상태이다.

이 부분은 프로그램에서 강제로 Merge를 차단하는 코드를 작성한 게 아니다. [리뷰하는 Agent](https://github.com/bolero2/agent-project-kit/blob/4772dcc3c106ccaf6911b947b1cfdd0088447f9c/payload/agents/reviewer/AGENT.md)와 [리뷰에 대응하는 Agent](https://github.com/bolero2/agent-project-kit/blob/4772dcc3c106ccaf6911b947b1cfdd0088447f9c/payload/agents/review-killer/AGENT.md)의 작업 지침을 나눠서 관리하고 있다.


## 에이전트가 대기하는 조건을 프롬프트에 작성하기

만약 “리뷰가 끝날 때까지 기다려”라고만 작성했다면 앞의 예제에서 어느 시점에 대기를 끝내야 할까? [Agent Project Kit](https://github.com/bolero2/agent-project-kit)의 리뷰 대응 지침에서 확인하는 내용을 두 명이 리뷰하는 예제로 줄여봤다.

~~~text
현재 PR의 HEAD와 이번에 기다릴 리뷰어 목록을 먼저 기록해라.
리뷰 본문, 코드에 달린 댓글, PR 대화를 구분해서 읽어라.
이전 커밋의 지적은 현재 코드에 반영됐는지 확인하되
이번 커밋에 대한 새 리뷰로 집계하지 마라.
대기 도중 HEAD가 변경되면 어느 커밋에 대한 결과인지 다시 확인해라.
리뷰가 도착한 사람, 아직 기다리는 사람, 수정할 내용을 각각 출력해라.
답변을 마친 지적이 반복돼서 종료했다면 승인으로 기록하지 마라.
~~~

그런데 코드에 달린 댓글에는 Commit이 있고 PR 대화에는 Commit이 없는 경우도 있다. 조회한 시각이 늦다는 이유로 현재 Commit을 넣어버리면 어떻게 될까? 아래에서는 작성자, 대상 Commit, 리뷰 상태 순서로 저장했다.

~~~python
events = [
    ("A", "old", "APPROVED"),
    ("B", "new", "CHANGES_REQUESTED"),
    ("A", None, "COMMENTED"),
    ("A", "new", "APPROVED"),
]
for n in [3, 4]:
    current = {name: state for name, sha, state in events[:n]
               if sha == "new" and state in {"APPROVED", "CHANGES_REQUESTED"}}
    waiting = {"A", "B"} - current.keys()
    changes = [k for k, v in current.items() if v == "CHANGES_REQUESTED"]
    print(sorted(waiting), changes)
~~~

~~~text
['A'] ['B']
[] ['B']
~~~

처음 세 건까지만 읽으면 A가 대화창에 글을 남겼는데도 여전히 A를 기다리고 있다. 네 번째 결과가 도착하니 기다리는 사람은 없다. 그런데 B가 수정해달라고 한 부분은 그대로 남아 있다.

위 코드는 시간순으로 정렬한 가상의 응답에서 정식 리뷰 두 종류만 계산했다. 실제로는 PR 대화에만 결과를 남기는 도구도 있어 어떤 이벤트를 완료 신호로 사용할지 먼저 정해야 한다. 이 코드의 출력만으로 GitHub의 Merge 가능 여부를 판단할 수는 없다.
