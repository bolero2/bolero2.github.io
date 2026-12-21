{"title": "HANDOFF.md를 활용한 Claude Code와 Codex 간 작업 인계", "date": "2026-12-21", "category": "Agents", "series": "Agent Project Kit", "order": 1, "topic": "개발 도구/세션 인수인계"}
## 0. Intro

Claude Code로 개발하다가 중간에 Codex로 넘어가서 작업을 해야할 경우가 있다.

같은 Directory에서 실행했으니, 수정한 코드는 당연히 그대로 남아있을 것이다.

그럼, 아래와 같이 입력하면 되지 않을까?

~~~text
이어서 작업해 줘.
~~~

뭘 이어서 하라는 걸까…?

예를 들어, A라는 함수를 수정하고 Test Code까지 작성했다고 하자. 이 때, 아래 2개의 경우를 생각해보자.

1. Test Code를 실행해 봤는데 실패했다.
2. Test Code를 작성만 하고 실행은 안 해봤다.

두 경우 모두 git diff를 해보면 똑같다. 심지어 Test Code가 정상적으로 동작해도 마찬가지이다.

## 1. HANDOFF.md

그래서 Claude Code와 Codex에서 공통으로 볼 수 있는 파일을 하나 두었다.

~~~text
.agent-project-kit/
└── HANDOFF.md
~~~

그럼 이 파일에 뭘 적어두면 될까?

위에서 예로 든 Test 부분만 간단하게 적어보도록 하자.

~~~text
작업한 내용
- A에서 빈 list를 입력받은 경우에 대한 처리
- 빈 list를 입력받는 Test Case 추가

실행한 명령어
- pytest tests/test_a.py -k empty  → PASS
- pytest tests/test_a.py           → UNRUN
~~~

첫 번째는 empty에 해당하는 Test Case만 실행한 것이고, 두 번째는 test_a.py에 있는 모든 Test Case를 실행하는 것이다.

여기서 굳이 실행하지도 않은 명령어를 왜 적어놓았을까?

만약 첫 번째 줄만 있고 그 옆에 PASS라고 적혀있다면, 다음에 작업할 때 test_a.py까지 다 돌려봤는지 다시 확인해야 한다. 그냥 UNRUN이라고 적어놓으면 다음에 저것부터 실행해보면 된다.

## 2. 실제 사용하기

[agent-project-kit](https://github.com/bolero2/agent-project-kit)을 설치한 프로젝트에서, 작업을 마치기 전에 아래와 같이 입력한다.

~~~text
agent-kit-handoff 스킬로 지금 상태 정리해 줘.
~~~

그 다음 같은 프로젝트에서 Codex를 열고,

~~~text
HANDOFF 확인하고 이어서 해 줘.
~~~

여기서 한 가지 더 확인해야 할 게 있다. 어제 HANDOFF.md를 작성하고, 오늘 내가 직접 코드를 수정했다면?

~~~bash
git status --short
git diff
git diff --cached
~~~

git diff를 했을 때 아무것도 안 나온다고 해서 수정한 파일이 없다고 생각하면 안 된다. git add를 해놓은 것은 세 번째 명령어로 확인할 수 있다. 새로 생성하고 git add를 하지 않은 파일은 첫 번째 명령어에서 ??로 표시된다.

결국 위의 예제에서 다음에 실행할 명령어는 pytest 한 줄이다. 이 한 줄을 알아내려고 이전 대화 내용을 처음부터 다 읽어야 한다면… 상당히 귀찮을 것이다.
