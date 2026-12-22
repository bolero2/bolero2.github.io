{"title": "ClaudeDeck의 원격 세션 조회와 재개 가능 여부 확인", "date": "2026-12-22", "category": "Dev", "topic": "개발 도구/개인 프로젝트"}
macOS 메뉴 막대에서 Claude Code 세션을 확인하는 [ClaudeDeck](https://github.com/bolero2/ClaudeDeck)을 만들었다. 여기에 원격 세션까지 표시할 때 한 가지 애매한 경우가 생긴다. SSH 연결이 끊겼다. 세션도 종료됐을까?

~~~python
def status(reachable, found):
    if not reachable:
        return 'unknown'
    return 'running' if found else 'not found'

print(status(False, False), status(True, False))
~~~

프로젝트의 Swift 코드에서 상태 이름을 가져온 건 아니고, 두 경우를 구분하기 위해 간단히 적어봤다. 조회 실패를 빈 목록으로 바꿔버리면 둘 다 같은 결과가 된다.

## 다시 연결했을 때

마지막으로 확인한 시각과 이번에 조회한 시각을 따로 표시하면 이전에 본 상태인지 알 수 있다. 세션을 재개할 때도 현재 실행 중인 프로세스에 연결하는 경우와 저장된 대화부터 다시 시작하는 경우를 나눠서 확인해야 한다. 프로세스가 보이지 않아도 대화 이력은 남아 있을 수 있다.

## 새로 만든 세션은 어떻게 찾을까?

ClaudeDeck에서는 원격 호스트의 세션 목록을 읽어온다. 그런데 방금 실행해서 아직 첫 메시지도 입력하지 않은 세션은 대화 기록 파일이 없을 수 있다. 파일 목록만 가져오면 지금 눈앞에 떠 있는 세션이 안 보인다.

이때는 실행 중인 프로세스와 작업 디렉터리를 이용해서 목록에 먼저 표시하고, 대화 기록이 생겼을 때 실제 세션 ID로 교체한다. ID를 모르는 상태에서 무작정 resume 명령을 실행할 수는 없으니 목록에 표시하는 것과 재개할 수 있는 상태를 구분했다.
